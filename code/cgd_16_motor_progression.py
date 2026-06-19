# -*- coding: utf-8 -*-
r"""
CGD 第16步：基线梯度去分化 预测 运动进展(UPDRS3/H-Y 斜率)  —— 冲 MD 的关键检验
==============================================================================
随访临床来自 '20250723初诊PD队列' xlsx 的'随访结果'sheet(长表, EVENT=BL/SFL2/SFL3)。
每人按 (距基线年, 评分) OLS 拟合年化斜率(≥2 时间点)。
H-Y 斜率为主(分期, 较抗药物可逆)；UPDRS3 斜率为辅(基线未服药/随访服药, 有药物混杂, 加 caveat)。
回归：进展斜率 ~ 基线梯度去分化 + (基线 age/sex/edu/基线评分/随访跨度/mean_fd)。
用法：python cgd_16_motor_progression.py
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import load_merged, MAST, PVS
import statsmodels.formula.api as smf
from scipy import stats
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

FEATS = ["seg_mean", "seg_Vis_Cont", "seg_SomMot_Cont", "seg_Vis_Default", "G3_std", "G3_range", "ecc_mean"]
XLSX = os.path.join(PVS, "20250723初诊PD队列 的副本.xlsx")

def z(s): return (s - s.mean()) / s.std()

def load_followup():
    d = pd.read_excel(XLSX, sheet_name=1)
    d.columns = ["EventID", "SubjID", "name", "EVENT", "date", "MR", "MMSE", "MoCA", "HAMD",
                 "HAMA", "PDSS", "PDNMS", "UPDRS2", "UPDRS3", "HY"] + list(d.columns[15:])
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d["name"] = d["name"].astype(str).str.strip()
    d = d.dropna(subset=["name", "date"])
    return d[["name", "EVENT", "date", "UPDRS3", "HY", "MoCA"]]

def slopes(d):
    """每人对 UPDRS3/HY/MoCA 拟合 ~距基线年 的 OLS 斜率(年化进展); 需≥2点。"""
    rows = []
    for nm, g in d.groupby("name"):
        g = g.sort_values("date"); t0 = g["date"].min()
        g = g.assign(yr=(g["date"] - t0).dt.days / 365.25)
        span = g["yr"].max()
        if span < 0.5: continue
        rec = {"name": nm, "span_y": round(span, 2), "n_visit": g["date"].nunique()}
        for v in ["UPDRS3", "HY", "MoCA"]:
            sub = g.dropna(subset=[v])
            if sub[v].nunique() >= 2 and sub["yr"].nunique() >= 2:
                b = np.polyfit(sub["yr"], sub[v], 1)[0]
                rec[f"{v}_slope"] = b
                rec[f"{v}_bl"] = sub.iloc[0][v]
        rows.append(rec)
    return pd.DataFrame(rows)

def main():
    fu = load_followup(); sl = slopes(fu)
    idm = pd.read_csv(os.path.join(PVS, "master", "id_map.csv"), encoding="utf-8-sig")
    idm.columns = ["name", "grp", "bids_id"]; idm["name"] = idm["name"].astype(str).str.strip()
    sl = sl.merge(idm[["name", "bids_id"]], on="name", how="left")
    sl["subject"] = "sub-" + sl["bids_id"].astype(str)
    feats = pd.read_csv(os.path.join(MAST, "gradient_features_unaligned.csv"))
    base = load_merged()[["subject", "age", "sex_n", "edu", "mean_fd"]]
    df = sl.merge(feats[["subject"] + FEATS], on="subject", how="inner").merge(base, on="subject", how="left")
    print(f"可分析(基线梯度+随访斜率): UPDRS3 n={df['UPDRS3_slope'].notna().sum()}, HY n={df['HY_slope'].notna().sum()}")
    print(f"随访跨度 中位 {df['span_y'].median():.1f}y; 平均访视 {df['n_visit'].mean():.1f}")
    print(f"UPDRS3 斜率 均值 {df['UPDRS3_slope'].mean():.2f}/y; HY 斜率 均值 {df['HY_slope'].mean():.3f}/y")

    out = []
    for ep, blcol in [("HY_slope", "HY_bl"), ("UPDRS3_slope", "UPDRS3_bl")]:
        for f in FEATS:
            d = df.dropna(subset=[ep, f, blcol, "age", "sex_n", "edu", "span_y"])
            if len(d) < 30: continue
            d = d.assign(y=z(d[ep]), x=z(d[f]), bl=z(d[blcol]), sp=z(d["span_y"]))
            r = smf.ols("y ~ x + age + sex_n + edu + bl + sp", data=d).fit()
            out.append(dict(endpoint=ep, feature=f, beta=round(r.params["x"], 3),
                            p=round(r.pvalues["x"], 4), n=len(d)))
    res = pd.DataFrame(out)
    from statsmodels.stats.multitest import multipletests
    for ep in res.endpoint.unique():
        idx = res.endpoint == ep
        res.loc[idx, "p_fdr"] = multipletests(res.loc[idx, "p"], method="fdr_bh")[1].round(4)
    res = res.sort_values(["endpoint", "p"])
    res.to_csv(os.path.join(MAST, "motor_progression.csv"), index=False)
    df.to_csv(os.path.join(MAST, "motor_progression_data.csv"), index=False)
    print("\n=== 基线梯度去分化 -> 运动进展斜率 (校正基线评分/age/sex/edu/跨度) ===")
    print(res.to_string())
    print("\nHY 显著(p_fdr<.05):", int((res[res.endpoint=='HY_slope'].p_fdr<.05).sum()),
          "| UPDRS3 显著:", int((res[res.endpoint=='UPDRS3_slope'].p_fdr<.05).sum()))

if __name__ == "__main__":
    main()
