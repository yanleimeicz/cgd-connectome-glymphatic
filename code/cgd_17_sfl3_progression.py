# -*- coding: utf-8 -*-
r"""
CGD 第17步：用 SFL3 详表重算 基线->SFL3 运动/认知变化，由基线梯度去分化预测
============================================================================
随访临床来自 F:\CGD\人口统计学资料SFL3.xlsx (Sub001-086, SFL3 单次, UPDRS3/H-Y/MoCA+日期)。
ID 链：SFL3 Sub0xx -> longitudinal_imaging(Sub->name, 基线日期 d1) -> id_map(name->bids)
        -> 基线临床/梯度特征(master)。
变化率 = (SFL3 - 基线)/年。预测：变化率 ~ 基线梯度去分化 + (基线评分/age/sex/edu/跨度)。
H-Y 为主(抗药物可逆)，UPDRS3 为辅(基线未服药/SFL3 服药, 药物混杂 caveat)。
用法：python cgd_17_sfl3_progression.py
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import load_merged, MAST, PVS
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

FEATS = ["seg_mean", "seg_Vis_Cont", "seg_SomMot_Cont", "seg_Vis_Default", "G3_std", "G3_range", "ecc_mean"]
SFL3X = r"F:\CGD\人口统计学资料SFL3.xlsx"

def z(s): return (s - s.mean()) / s.std()

def main():
    s3 = pd.read_excel(SFL3X)
    s3 = s3.rename(columns={s3.columns[0]: "Sub", s3.columns[2]: "date_sfl3", "UPDRS3": "UPDRS3_s3",
                            "H-Y": "HY_s3", "MoCA": "MoCA_s3"})[["Sub", "date_sfl3", "UPDRS3_s3", "HY_s3", "MoCA_s3"]]
    s3["date_sfl3"] = pd.to_datetime(s3["date_sfl3"], errors="coerce")
    # Sub -> name, 基线日期
    longi = pd.read_csv(os.path.join(PVS, "master", "longitudinal_imaging.csv"))
    longi["d1"] = pd.to_datetime(longi["d1"], errors="coerce")
    s3 = s3.merge(longi[["Sub", "name", "d1"]], on="Sub", how="left")
    idm = pd.read_csv(os.path.join(PVS, "master", "id_map.csv"), encoding="utf-8-sig")
    idm.columns = ["name", "grp", "bids_id"]; idm["name"] = idm["name"].astype(str).str.strip()
    s3["name"] = s3["name"].astype(str).str.strip()
    s3 = s3.merge(idm[["name", "bids_id"]], on="name", how="left")
    s3["subject"] = "sub-" + s3["bids_id"].astype(str)
    s3["yrs"] = (s3["date_sfl3"] - s3["d1"]).dt.days / 365.25
    # 基线临床 + 梯度
    base = load_merged()[["subject", "UPDRS3", "HY", "MoCA", "age", "sex_n", "edu", "mean_fd"]]
    base = base.rename(columns={"UPDRS3": "UPDRS3_bl", "HY": "HY_bl", "MoCA": "MoCA_bl"})
    feats = pd.read_csv(os.path.join(MAST, "gradient_features_unaligned.csv"))
    df = s3.merge(base, on="subject", how="inner").merge(feats[["subject"] + FEATS], on="subject", how="inner")
    df = df[df["yrs"] > 0.3]
    # 变化率
    for v in ["UPDRS3", "HY", "MoCA"]:
        df[f"{v}_rate"] = (df[f"{v}_s3"] - df[f"{v}_bl"]) / df["yrs"]
    print(f"可分析 n={len(df)}  跨度中位 {df['yrs'].median():.1f}y")
    print(f"UPDRS3变化率 均值 {df['UPDRS3_rate'].mean():.2f}/y  HY变化率 {df['HY_rate'].mean():.3f}/y  MoCA {df['MoCA_rate'].mean():.2f}/y")

    out = []
    for ep, bl in [("HY_rate", "HY_bl"), ("UPDRS3_rate", "UPDRS3_bl"), ("MoCA_rate", "MoCA_bl")]:
        for f in FEATS:
            d = df.dropna(subset=[ep, f, bl, "age", "sex_n", "edu", "yrs"])
            if len(d) < 25: continue
            d = d.assign(y=z(d[ep]), x=z(d[f]), b=z(d[bl]), sp=z(d["yrs"]))
            r = smf.ols("y ~ x + age + sex_n + edu + b + sp", data=d).fit()
            out.append(dict(endpoint=ep, feature=f, beta=round(r.params["x"], 3), p=round(r.pvalues["x"], 4), n=len(d)))
    res = pd.DataFrame(out)
    for ep in res.endpoint.unique():
        idx = res.endpoint == ep
        res.loc[idx, "p_fdr"] = multipletests(res.loc[idx, "p"], method="fdr_bh")[1].round(4)
    res = res.sort_values(["endpoint", "p"])
    res.to_csv(os.path.join(MAST, "sfl3_progression.csv"), index=False)
    df.to_csv(os.path.join(MAST, "sfl3_progression_data.csv"), index=False)
    print("\n=== 基线梯度去分化 -> 基线→SFL3 变化率 (校正基线评分/age/sex/edu/跨度) ===")
    print(res.to_string())
    for ep in ["HY_rate", "UPDRS3_rate", "MoCA_rate"]:
        sub = res[res.endpoint == ep]
        print(f"{ep}: 最小p={sub.p.min():.4f}, FDR显著={int((sub.p_fdr<.05).sum())}/{len(sub)}")

if __name__ == "__main__":
    main()
