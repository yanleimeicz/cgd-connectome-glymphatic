# -*- coding: utf-8 -*-
r"""
CGD 第11步(纵向)：随访梯度特征 + 基线梯度去分化预测进展(WP5)
=============================================================
features: 对 sfl3(随访)例计算未对齐梯度特征(复用 cgd_06)，读 derivatives_sfl3。
assoc:    映射 Sub->baseline bids；(a) 基线梯度去分化预测 MoCA 下降速率；
          (b) 被试内梯度变化(随访-基线) 及其与 MoCA 变化的关系。
用法：python cgd_11_longitudinal.py features ; 然后 ... assoc
"""
import os, sys, glob, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import cgd_02_gradient as G2
import cgd_06_remine as R
from cgd_lib import MAST, PVS

SF_DERIV = r"F:\CGD\derivatives_sfl3"
OUT = os.path.join(MAST, "gradient_features_sfl3.csv")

def stage_features(workers=10):
    # 让 cgd_02 的加载指向随访 derivatives
    G2.DERIV = SF_DERIV; R.DERIV = SF_DERIV
    R.build_atlas_nodes()
    subs = sorted([d for d in os.listdir(SF_DERIV)
                   if os.path.isfile(os.path.join(SF_DERIV, d, "func", "func_mni3mm_clean.nii.gz"))])
    print(f"[sfl3 features] {len(subs)} 例", flush=True)
    rows = []
    for i, s in enumerate(subs, 1):
        r = R.features_one(s)
        if r and "error" not in r: rows.append(r)
        if i % 10 == 0: print(f"  {i}/{len(subs)} ok={len(rows)}", flush=True)
    if not rows: print("无随访特征(可能 func 预处理未完成)"); return
    keys = ["subject"] + [k for k in rows[0] if k != "subject"]
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"[sfl3 features] {len(rows)} 例 -> {OUT}")

def stage_assoc():
    import statsmodels.formula.api as smf
    from scipy import stats
    # 映射 Sub -> name -> baseline bids
    longi = pd.read_csv(os.path.join(PVS, "master", "longitudinal_imaging.csv"))
    idm = pd.read_csv(os.path.join(PVS, "master", "id_map.csv"), encoding="utf-8-sig")
    idm.columns = ["name", "grp", "bids_id"]
    longi["name"] = longi["name"].astype(str).str.strip()
    idm["name"] = idm["name"].astype(str).str.strip()
    longi = longi.merge(idm[["name", "bids_id"]], on="name", how="left")
    longi["bl_subject"] = "sub-" + longi["bids_id"].astype(str)
    longi["fu_subject"] = "sub-" + longi["Sub"].astype(str)

    bl = pd.read_csv(os.path.join(MAST, "gradient_features_unaligned.csv"))  # 基线特征
    FEAT = ["seg_mean", "seg_Vis_Cont", "seg_SomMot_Cont", "G3_std", "G3_range", "ecc_mean"]
    base = bl.rename(columns={c: "bl_" + c for c in FEAT})[["subject"] + ["bl_" + c for c in FEAT]]
    base = base.rename(columns={"subject": "bl_subject"})
    d = longi.merge(base, on="bl_subject", how="left")
    # 协变量(基线 age/sex/edu)
    from cgd_lib import load_clinical
    clin = load_clinical()[["subject", "age", "sex_n", "edu"]].rename(columns={"subject": "bl_subject"})
    d = d.merge(clin, on="bl_subject", how="left")

    # (a) 基线去分化预测 decline_rate
    print("=== (a) 基线梯度去分化 -> MoCA 下降速率 ===")
    rows = []
    for f in FEAT:
        sub = d.dropna(subset=["bl_" + f, "decline_rate", "age", "sex_n", "edu"])
        if len(sub) < 30: continue
        sub = sub.assign(y=(sub["decline_rate"]-sub["decline_rate"].mean())/sub["decline_rate"].std(),
                         x=(sub["bl_"+f]-sub["bl_"+f].mean())/sub["bl_"+f].std())
        r = smf.ols("y ~ x + age + sex_n + edu", data=sub).fit()
        rows.append(dict(feature="bl_"+f, beta=round(r.params["x"], 3), p=round(r.pvalues["x"], 4), n=len(sub)))
    A = pd.DataFrame(rows); print(A.to_string() if len(A) else "无足够样本")
    if len(A): A.to_csv(os.path.join(MAST, "longi_baseline_predict.csv"), index=False)

    # (b) 被试内梯度变化(随访-基线)
    fu = pd.read_csv(OUT) if os.path.exists(OUT) else None
    if fu is not None:
        fu = fu.rename(columns={c: "fu_" + c for c in FEAT})[["subject"] + ["fu_" + c for c in FEAT]]
        fu = fu.rename(columns={"subject": "fu_subject"})
        d2 = d.merge(fu, on="fu_subject", how="inner")
        print(f"\n=== (b) 被试内梯度变化 (n={len(d2)}) ===")
        rows = []
        for f in FEAT:
            both = d2.dropna(subset=["bl_"+f, "fu_"+f])
            if len(both) < 20: continue
            dchg = both["fu_"+f] - both["bl_"+f]
            t, p = stats.ttest_rel(both["fu_"+f], both["bl_"+f])
            # 与 MoCA 变化相关
            rmoca = np.nan
            mm = both.dropna(subset=["dMoCA"]) if "dMoCA" in both else both.iloc[0:0]
            if len(mm) > 20:
                rmoca = stats.pearsonr((mm["fu_"+f]-mm["bl_"+f]), mm["dMoCA"])[0]
            rows.append(dict(feature=f, mean_change=round(float(dchg.mean()),3), t=round(float(t),2),
                             p=round(float(p),4), r_with_dMoCA=round(float(rmoca),3) if rmoca==rmoca else np.nan, n=len(both)))
        B = pd.DataFrame(rows); print(B.to_string() if len(B) else "无配对")
        if len(B): B.to_csv(os.path.join(MAST, "longi_within_change.csv"), index=False)

if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "assoc"
    if st == "features": stage_features()
    else: stage_assoc()
