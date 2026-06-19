# -*- coding: utf-8 -*-
r"""
CGD 第4步：梯度 × glymphatic 融合（课题差异化核心）
==================================================
在 PD 内检验：
 A. 梯度收缩指标 (ecc_mean, G1_range, expl3_sum, G1_explvar) 与 glymphatic
    代理 (ALPS, bold_csf_coupling, pvs_volfrac/len_max/orient_entropy) 的偏相关
    (校正 age/sex/edu/mean_fd)。
 B. 中介模型：glymph(X) -> 梯度收缩(M) -> MoCA(Y)，product-of-coefficients +
    bootstrap 间接效应 95%CI；并测反向(梯度->glymph->认知)做稳健性。
 C. 联合预测 MoCA：仅梯度 vs 仅glymph vs 梯度+glymph 的增量 R²。
用法：python cgd_04_glymph_coupling.py
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import load_merged, MAST
import statsmodels.formula.api as smf
from scipy import stats

GRAD = ["ecc_mean", "G1_range", "expl3_sum", "G1_explvar", "G1_std"]
GLYMPH = ["ALPS", "bold_csf_coupling", "pvs_volfrac", "len_max", "orient_entropy"]
COV = ["age", "sex_n", "edu", "mean_fd"]

def z(s): return (s - s.mean()) / s.std()

def partial_corr(df, x, y, covs):
    d = df.dropna(subset=[x, y] + covs)
    if len(d) < 30: return np.nan, np.nan, len(d)
    rx = smf.ols(f"{x} ~ " + " + ".join(covs), data=d).fit().resid
    ry = smf.ols(f"{y} ~ " + " + ".join(covs), data=d).fit().resid
    r, p = stats.pearsonr(rx, ry)
    return r, p, len(d)

def stage_corr(df):
    rows = []
    for g in GRAD:
        for m in GLYMPH:
            if m not in df.columns: continue
            r, p, n = partial_corr(df, g, m, COV)
            rows.append(dict(grad=g, glymph=m, r=round(r, 3) if r==r else np.nan,
                             p=round(p, 4) if p==p else np.nan, n=n))
    res = pd.DataFrame(rows)
    from statsmodels.stats.multitest import multipletests
    ok = res["p"].notna()
    res.loc[ok, "p_fdr"] = multipletests(res.loc[ok, "p"], method="fdr_bh")[1].round(4)
    res.to_csv(os.path.join(MAST, "glymph_gradient_partialcorr.csv"), index=False)
    print("=== A. 梯度×glymphatic 偏相关 ==="); print(res.to_string())

def mediation(df, X, M, Y, covs, nboot=5000):
    d = df.dropna(subset=[X, M, Y] + covs).copy()
    if len(d) < 40: return None
    for c in [X, M, Y]: d[c] = z(d[c])
    cv = " + ".join(covs)
    a = smf.ols(f"{M} ~ {X} + {cv}", data=d).fit().params[X]
    mfit = smf.ols(f"{Y} ~ {X} + {M} + {cv}", data=d).fit()
    b = mfit.params[M]; cprime = mfit.params[X]
    ctot = smf.ols(f"{Y} ~ {X} + {cv}", data=d).fit().params[X]
    ind = a*b
    rng = np.random.RandomState(0); boots = []
    idx = np.arange(len(d))
    for _ in range(nboot):
        bi = rng.choice(idx, len(d), replace=True); db = d.iloc[bi]
        try:
            aa = smf.ols(f"{M} ~ {X} + {cv}", data=db).fit().params[X]
            bb = smf.ols(f"{Y} ~ {X} + {M} + {cv}", data=db).fit().params[M]
            boots.append(aa*bb)
        except Exception: pass
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(X=X, M=M, Y=Y, a=round(a,3), b=round(b,3), indirect=round(ind,3),
                ci_lo=round(lo,3), ci_hi=round(hi,3), total=round(ctot,3),
                direct=round(cprime,3), sig=int(lo>0 or hi<0), n=len(d))

def stage_mediation(df):
    rows = []
    # 主方向: glymph(X) -> 梯度收缩(M) -> MoCA(Y)
    for X in ["ALPS", "bold_csf_coupling"]:
        for M in ["ecc_mean", "expl3_sum", "G1_range"]:
            r = mediation(df, X, M, "MoCA", COV)
            if r: r["model"] = "glymph->grad->MoCA"; rows.append(r)
    # 反向稳健性: 梯度(X) -> glymph(M) -> MoCA(Y)
    for X in ["ecc_mean", "expl3_sum"]:
        for M in ["ALPS", "bold_csf_coupling"]:
            r = mediation(df, X, M, "MoCA", COV)
            if r: r["model"] = "grad->glymph->MoCA"; rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(MAST, "glymph_gradient_mediation.csv"), index=False)
    print("\n=== B. 中介分析(bootstrap 5000) ==="); print(res.to_string())

def stage_incremental(df):
    d = df.dropna(subset=["MoCA"] + COV).copy()
    grad_ok = [g for g in GRAD if g in d.columns]
    gly_ok = [g for g in GLYMPH if g in d.columns]
    d2 = d.dropna(subset=grad_ok + gly_ok)
    if len(d2) < 40: print("增量样本不足"); return
    for c in grad_ok + gly_ok + ["MoCA"]: d2[c] = z(d2[c])
    cv = " + ".join(COV)
    r_cov = smf.ols(f"MoCA ~ {cv}", data=d2).fit().rsquared
    r_g  = smf.ols(f"MoCA ~ {cv} + " + " + ".join(grad_ok), data=d2).fit().rsquared
    r_y  = smf.ols(f"MoCA ~ {cv} + " + " + ".join(gly_ok), data=d2).fit().rsquared
    r_gy = smf.ols(f"MoCA ~ {cv} + " + " + ".join(grad_ok+gly_ok), data=d2).fit().rsquared
    out = pd.DataFrame([dict(model="cov", R2=round(r_cov,3)),
                        dict(model="cov+grad", R2=round(r_g,3), dR2_vs_cov=round(r_g-r_cov,3)),
                        dict(model="cov+glymph", R2=round(r_y,3), dR2_vs_cov=round(r_y-r_cov,3)),
                        dict(model="cov+grad+glymph", R2=round(r_gy,3),
                             dR2_vs_grad=round(r_gy-r_g,3), dR2_vs_glymph=round(r_gy-r_y,3))])
    out.to_csv(os.path.join(MAST, "glymph_gradient_incremental.csv"), index=False)
    print(f"\n=== C. 增量预测 MoCA (n={len(d2)}) ==="); print(out.to_string())

if __name__ == "__main__":
    df = load_merged()
    df = df[df["group"] == "PD"].copy()
    print(f"PD QC-pass n={len(df)}")
    stage_corr(df); stage_mediation(df); stage_incremental(df)
