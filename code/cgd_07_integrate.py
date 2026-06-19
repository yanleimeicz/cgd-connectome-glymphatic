# -*- coding: utf-8 -*-
r"""
CGD 第7步：整合三角 — 梯度去分化(未对齐特征) × 运动严重度 × glymphatic
======================================================================
用校正后的未对齐特征(seg_mean, seg_*, G3_std, G3_range, ecc_mean, disp_*)：
 A. 梯度收缩/去分化 × glymphatic(ALPS, bold_csf_coupling, PVS形态) 偏相关(校正协变量)
 B. 三角：运动严重度(UPDRS3) — 梯度去分化 — glymphatic 的关系；
    中介：glymph(X) -> 梯度去分化(M) -> UPDRS3(Y)，bootstrap
 C. 梯度去分化对 UPDRS3 的增量(在 glymph/PVS 之上)
用法：python cgd_07_integrate.py
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import load_merged, MAST
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

GRAD = ["seg_mean", "seg_Vis_Cont", "seg_SomMot_Cont", "seg_Vis_Default",
        "G3_std", "G3_range", "ecc_mean"]
GLYMPH = ["ALPS", "bold_csf_coupling", "pvs_volfrac", "orient_entropy", "orient_dispersion", "len_max"]
COV = ["age", "sex_n", "edu", "mean_fd"]

def z(s): return (s - s.mean()) / s.std()

def build():
    feats = pd.read_csv(os.path.join(MAST, "gradient_features_unaligned.csv"))
    base = load_merged(require_qc=True)
    keep = ["subject", "group", "MoCA", "UPDRS3", "HY", "dur_mo", "ALPS", "bold_csf_coupling",
            "pvs_volfrac", "orient_entropy", "orient_dispersion", "len_max"] + COV
    keep = [k for k in keep if k in base.columns]
    df = feats.merge(base[keep], on="subject", how="inner")
    return df[df.group == "PD"].copy()

def partial_corr(df, x, y, covs):
    d = df.dropna(subset=[x, y] + covs)
    if len(d) < 40: return np.nan, np.nan, len(d)
    rx = smf.ols(f"{x} ~ " + " + ".join(covs), data=d).fit().resid
    ry = smf.ols(f"{y} ~ " + " + ".join(covs), data=d).fit().resid
    r, p = stats.pearsonr(rx, ry)
    return r, p, len(d)

def mediation(df, X, M, Y, covs, nboot=5000):
    d = df.dropna(subset=[X, M, Y] + covs).copy()
    if len(d) < 40: return None
    for c in [X, M, Y]: d[c] = z(d[c])
    cv = " + ".join(covs)
    a = smf.ols(f"{M} ~ {X} + {cv}", data=d).fit().params[X]
    mf = smf.ols(f"{Y} ~ {X} + {M} + {cv}", data=d).fit()
    b, cp = mf.params[M], mf.params[X]
    ctot = smf.ols(f"{Y} ~ {X} + {cv}", data=d).fit().params[X]
    rng = np.random.RandomState(0); idx = np.arange(len(d)); boot = []
    for _ in range(nboot):
        bi = rng.choice(idx, len(d), replace=True); db = d.iloc[bi]
        try:
            aa = smf.ols(f"{M} ~ {X} + {cv}", data=db).fit().params[X]
            bb = smf.ols(f"{Y} ~ {X} + {M} + {cv}", data=db).fit().params[M]
            boot.append(aa*bb)
        except Exception: pass
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(X=X, M=M, Y=Y, a=round(a,3), b=round(b,3), indirect=round(a*b,3),
                ci_lo=round(lo,3), ci_hi=round(hi,3), total=round(ctot,3),
                direct=round(cp,3), sig=int(lo>0 or hi<0), n=len(d))

if __name__ == "__main__":
    df = build()
    print(f"PD n={len(df)}")
    # A 偏相关
    rows = []
    for g in GRAD:
        for m in GLYMPH:
            if m not in df.columns: continue
            r, p, n = partial_corr(df, g, m, COV)
            rows.append(dict(grad=g, glymph=m, r=round(r,3), p=round(p,4), n=n))
    A = pd.DataFrame(rows); ok = A.p.notna()
    A.loc[ok, "p_fdr"] = multipletests(A.loc[ok, "p"], method="fdr_bh")[1].round(4)
    A.sort_values("p").to_csv(os.path.join(MAST, "integrate_grad_glymph_corr.csv"), index=False)
    print("\n=== A. 梯度去分化 × glymphatic 偏相关(top12) ===")
    print(A.sort_values("p").head(12).to_string())
    print("A 显著 p_fdr<.05:", int((A.p_fdr<.05).sum()), "/", len(A))

    # B 中介: glymph -> 梯度 -> UPDRS3 (主), 取 A 中最强 glymph
    rows = []
    for X in ["ALPS", "bold_csf_coupling", "orient_entropy", "pvs_volfrac"]:
        for M in ["seg_mean", "G3_std", "seg_Vis_Cont"]:
            r = mediation(df, X, M, "UPDRS3", COV)
            if r: r["model"] = "glymph->grad->UPDRS3"; rows.append(r)
    B = pd.DataFrame(rows)
    B.to_csv(os.path.join(MAST, "integrate_mediation.csv"), index=False)
    print("\n=== B. 中介 glymph->梯度去分化->UPDRS3 ==="); print(B.to_string())

    # C 增量预测 UPDRS3
    d = df.dropna(subset=["UPDRS3"] + COV + ["seg_mean", "G3_std"]).copy()
    gly = [g for g in ["ALPS","bold_csf_coupling","pvs_volfrac","orient_entropy"] if g in d.columns]
    d2 = d.dropna(subset=gly)
    for c in ["seg_mean","G3_std","UPDRS3"]+gly: d2[c]=z(d2[c])
    cv = " + ".join(COV)
    r_cov = smf.ols(f"UPDRS3 ~ {cv}", data=d2).fit().rsquared
    r_gr  = smf.ols(f"UPDRS3 ~ {cv} + seg_mean + G3_std", data=d2).fit().rsquared
    r_gl  = smf.ols(f"UPDRS3 ~ {cv} + " + " + ".join(gly), data=d2).fit().rsquared
    r_all = smf.ols(f"UPDRS3 ~ {cv} + seg_mean + G3_std + " + " + ".join(gly), data=d2).fit().rsquared
    C = pd.DataFrame([dict(model="cov",R2=round(r_cov,3)),
                      dict(model="cov+grad",R2=round(r_gr,3),dR2=round(r_gr-r_cov,3)),
                      dict(model="cov+glymph",R2=round(r_gl,3),dR2=round(r_gl-r_cov,3)),
                      dict(model="cov+grad+glymph",R2=round(r_all,3),
                           dR2_vs_glymph=round(r_all-r_gl,3))])
    C.to_csv(os.path.join(MAST, "integrate_incremental_updrs.csv"), index=False)
    print(f"\n=== C. 增量预测 UPDRS3 (n={len(d2)}) ==="); print(C.to_string())
