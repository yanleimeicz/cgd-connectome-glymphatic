# -*- coding: utf-8 -*-
r"""
CGD 第5步：HC vs PD 疾病效应（参考文献头条对比）
================================================
协议匹配：PD 全为长协议(n_orig~240)；HC 取长协议子集(n_orig>=200)消除协议混杂。
全局："降级"=PD explvar↓；"收缩"=PD range/std/ecc↓ (校正 age/sex/edu/mean_fd)。
体素：G1/G2/G3 组间 GLM t-map(+协变量) -> nifti + FDR。
敏感性：全 HC vs PD + 协议(长/短)作协变量。
用法：python cgd_05_hc_vs_pd.py
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import load_merged, node_vector_to_nifti, stack_gradient, MAST
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

GLOBAL = ["G1_explvar", "G2_explvar", "G3_explvar", "G1_range", "G2_range", "G3_range",
          "G1_std", "G2_std", "G3_std", "ecc_mean", "expl3_sum"]
COV = ["age", "sex_n", "edu", "mean_fd"]

def prep():
    df = load_merged()
    # 协议：n_orig 来自 qc
    qc = pd.read_csv(os.path.join(MAST, "fmri_qc.csv"))[["subject", "n_orig"]]
    df = df.merge(qc, on="subject", how="left")
    df["proto_long"] = (df["n_orig"] >= 200).astype(int)
    return df

def global_compare(df, tag, covs):
    out = []
    sub0 = df.dropna(subset=COV)
    for m in GLOBAL:
        d = sub0.dropna(subset=[m]).copy()
        if d["is_pd"].nunique() < 2: continue
        d["y"] = (d[m] - d[m].mean()) / d[m].std()
        r = smf.ols("y ~ is_pd + " + " + ".join(covs), data=d).fit()
        out.append(dict(metric=m, beta_PD=round(r.params["is_pd"], 3),
                        p=round(r.pvalues["is_pd"], 5), n=len(d),
                        HC_mean=round(d[d.is_pd == 0][m].mean(), 3),
                        PD_mean=round(d[d.is_pd == 1][m].mean(), 3)))
    res = pd.DataFrame(out)
    res["p_fdr"] = multipletests(res["p"], method="fdr_bh")[1].round(4)
    res["analysis"] = tag
    return res

def voxel_compare(df, tag):
    d = df.dropna(subset=COV).copy()
    subs = d["subject"].tolist()
    X = np.column_stack([np.ones(len(d)), d["is_pd"].values,
                         *[(d[c].values - d[c].mean()) / d[c].std() for c in COV]])
    os.makedirs(os.path.join(MAST, "voxel"), exist_ok=True)
    summ = []
    for comp, name in [(0, "G1"), (1, "G2"), (2, "G3")]:
        Y = stack_gradient(subs, comp=comp)
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        resid = Y - X @ beta; dof = X.shape[0] - X.shape[1]
        sigma2 = (resid**2).sum(0) / dof
        se = np.sqrt(sigma2 * np.linalg.inv(X.T @ X)[1, 1])
        t = beta[1] / (se + 1e-12)
        p = 2 * (1 - stats.t.cdf(np.abs(t), dof))
        sig = multipletests(p, method="fdr_bh")[1] < 0.05
        node_vector_to_nifti(t, os.path.join(MAST, "voxel", f"HCvsPD_{tag}_{name}_t.nii.gz"))
        node_vector_to_nifti(t * sig, os.path.join(MAST, "voxel", f"HCvsPD_{tag}_{name}_t_fdr.nii.gz"))
        summ.append(dict(analysis=tag, grad=name, n=len(subs), n_sig_fdr=int(sig.sum()),
                         t_min=round(float(t.min()), 2), t_max=round(float(t.max()), 2),
                         pct_sig=round(100 * sig.mean(), 1)))
    return pd.DataFrame(summ)

if __name__ == "__main__":
    df = prep()
    df = df[df["group"].isin(["HC", "PD"])].copy()
    df["is_pd"] = (df["group"] == "PD").astype(int)
    print("HC n=%d (long=%d), PD n=%d" % ((df.group=="HC").sum(),
          ((df.group=="HC")&(df.proto_long==1)).sum(), (df.group=="PD").sum()))

    # 主分析：协议匹配(HC长协议 + PD)
    matched = df[(df.proto_long == 1)].copy()
    g_main = global_compare(matched, "matched_long", COV)
    # 敏感性：全 HC vs PD + 协议协变量
    g_sens = global_compare(df, "all_protoCovar", COV + ["proto_long"])
    gall = pd.concat([g_main, g_sens], ignore_index=True)
    gall.to_csv(os.path.join(MAST, "hcvspd_global.csv"), index=False)
    print("\n=== HC vs PD 全局(主=protocol-matched) ===")
    print(g_main.to_string()); print("\n--- 敏感性(全样本+协议协变量) ---"); print(g_sens.to_string())

    v_main = voxel_compare(matched, "matched")
    v_main.to_csv(os.path.join(MAST, "hcvspd_voxel_summary.csv"), index=False)
    print("\n=== HC vs PD 体素(protocol-matched) ==="); print(v_main.to_string())
