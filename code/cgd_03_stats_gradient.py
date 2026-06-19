# -*- coding: utf-8 -*-
r"""
CGD 第3步：梯度组/谱统计
========================
A. 全局指标"降级(downgraded)+收缩(contracted)"：
   - PD 谱内(NC<MCI<msCI)序数趋势(Jonckheere) + 线性回归 ~MoCA(校正 age/sex/edu/meanFD)
   - HC vs PD(校正 age/sex/meanFD；协议混杂作局限)
   指标：G1/G2/G3 explvar、range、std；ecc_mean；expl3_sum
B. 体素级：堆叠每例 G1/G2/G3 节点值，GLM(~MoCA 或 group, 校正协变量)，
   输出 t-map nifti(GM4 空间) + FDR 显著节点；供 Neurosynth/AHBA。
用法：python cgd_03_stats_gradient.py [all|global|voxel]
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import load_merged, node_vector_to_nifti, stack_gradient, DERIV, MAST
import statsmodels.formula.api as smf
from scipy import stats

GLOBAL_METRICS = ["G1_explvar", "G2_explvar", "G3_explvar", "G1_range", "G2_range", "G3_range",
                  "G1_std", "G2_std", "G3_std", "ecc_mean", "expl3_sum"]

def jonckheere(groups):
    """简化 Jonckheere-Terpstra 趋势检验(正态近似)。groups: 有序 list of arrays。"""
    k = len(groups); U = 0
    for i in range(k):
        for j in range(i+1, k):
            a, b = groups[i], groups[j]
            U += sum((a[:, None] < b[None, :]).sum() + 0.5*(a[:, None] == b[None, :]).sum()
                     for a, b in [(a, b)])
    ns = [len(g) for g in groups]; N = sum(ns)
    mu = (N**2 - sum(n**2 for n in ns)) / 4.0
    var = (N**2*(2*N+3) - sum(n**2*(2*n+3) for n in ns)) / 72.0
    z = (U - mu) / np.sqrt(var)
    p = 2*(1 - stats.norm.cdf(abs(z)))
    return z, p

def stage_global():
    df = load_merged()
    pd_df = df[df["group"] == "PD"].copy()
    out = []
    # A1 PD 谱序数趋势
    for m in GLOBAL_METRICS:
        sub = pd_df.dropna(subset=[m, "spec"])
        groups = [sub[sub["spec"] == s][m].values for s in (0, 1, 2)]
        if all(len(g) >= 5 for g in groups):
            z, p = jonckheere(groups)
            means = [round(float(np.mean(g)), 4) for g in groups]
            out.append(dict(metric=m, test="PDspec_trend", z=round(z, 3), p=round(p, 4),
                            NC=means[0], MCI=means[1], msCI=means[2]))
    # A2 PD 内 ~MoCA 线性回归(校正)
    for m in GLOBAL_METRICS:
        sub = pd_df.dropna(subset=[m, "MoCA", "age", "sex_n", "edu", "mean_fd"])
        if len(sub) < 30: continue
        sub = sub.assign(y=(sub[m]-sub[m].mean())/sub[m].std())
        r = smf.ols("y ~ MoCA + age + sex_n + edu + mean_fd", data=sub).fit()
        out.append(dict(metric=m, test="PD_MoCA_beta", beta=round(r.params["MoCA"], 4),
                        p=round(r.pvalues["MoCA"], 4), n=len(sub)))
    # A3 HC vs PD(校正, 协议混杂作局限)
    for m in GLOBAL_METRICS:
        sub = df.dropna(subset=[m, "age", "sex_n", "mean_fd"])
        sub = sub[sub["group"].isin(["HC", "PD"])]
        sub = sub.assign(y=(sub[m]-sub[m].mean())/sub[m].std(), is_pd=(sub["group"] == "PD").astype(int))
        if sub["is_pd"].nunique() < 2: continue
        r = smf.ols("y ~ is_pd + age + sex_n + mean_fd", data=sub).fit()
        out.append(dict(metric=m, test="HCvsPD_beta", beta=round(r.params["is_pd"], 4),
                        p=round(r.pvalues["is_pd"], 4), n=len(sub)))
    res = pd.DataFrame(out)
    # FDR within each test family
    res["p_fdr"] = np.nan
    for t in res["test"].unique():
        idx = res["test"] == t
        ps = res.loc[idx, "p"].values
        from statsmodels.stats.multitest import multipletests
        res.loc[idx, "p_fdr"] = multipletests(ps, method="fdr_bh")[1].round(4)
    res.to_csv(os.path.join(MAST, "gradient_global_stats.csv"), index=False)
    print(res.to_string()); print("-> master/gradient_global_stats.csv")

def stage_voxel():
    df = load_merged()
    pd_df = df[df["group"] == "PD"].dropna(subset=["MoCA", "age", "sex_n", "edu", "mean_fd"]).copy()
    subs = pd_df["subject"].tolist()
    cov = pd_df[["MoCA", "age", "sex_n", "edu", "mean_fd"]].values.astype(float)
    cov = (cov - cov.mean(0)) / cov.std(0)
    X = np.column_stack([np.ones(len(subs)), cov])  # intercept + MoCA + covs
    os.makedirs(os.path.join(MAST, "voxel"), exist_ok=True)
    from statsmodels.stats.multitest import multipletests
    summ = []
    for comp, name in [(0, "G1"), (1, "G2"), (2, "G3")]:
        Y = stack_gradient(subs, comp=comp)          # (n, Nc)
        # 逐节点 OLS, 取 MoCA(列1) t 值
        beta, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
        resid = Y - X @ beta
        dof = X.shape[0] - X.shape[1]
        sigma2 = (resid**2).sum(0) / dof
        XtX_inv = np.linalg.inv(X.T @ X)
        se = np.sqrt(sigma2 * XtX_inv[1, 1])
        t = beta[1] / (se + 1e-12)
        p = 2*(1 - stats.t.cdf(np.abs(t), dof))
        sig = multipletests(p, method="fdr_bh")[1] < 0.05
        node_vector_to_nifti(t, os.path.join(MAST, "voxel", f"tmap_{name}_MoCA.nii.gz"))
        node_vector_to_nifti(t*sig, os.path.join(MAST, "voxel", f"tmap_{name}_MoCA_fdr.nii.gz"))
        summ.append(dict(grad=name, n=len(subs), n_sig_fdr=int(sig.sum()),
                         t_min=round(float(t.min()), 2), t_max=round(float(t.max()), 2)))
        print(f"[{name}] n={len(subs)} sig_fdr节点={int(sig.sum())} t∈[{t.min():.2f},{t.max():.2f}]")
    pd.DataFrame(summ).to_csv(os.path.join(MAST, "voxel", "voxel_summary.csv"), index=False)
    print("-> master/voxel/ t-maps + summary")

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "global"): stage_global()
    if mode in ("all", "voxel"): stage_voxel()
