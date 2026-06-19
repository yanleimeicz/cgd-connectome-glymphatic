# -*- coding: utf-8 -*-
r"""
CGD 第8步：体素级 梯度~运动严重度(UPDRS3) 关联图 + 网络解码
============================================================
PD 内：逐节点(对齐梯度 G1/G2/G3) ~ UPDRS3 + age/sex/edu/mean_fd，取 UPDRS3 的 t。
输出 t-map nifti(GM4) + FDR 掩膜；并把显著节点按 Schaefer-7网络归类(解码"哪些系统")。
用法：python cgd_08_voxel_motor.py
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import load_merged, node_vector_to_nifti, stack_gradient, MAST, TPL
import cgd_06_remine as R
from scipy import stats
from statsmodels.stats.multitest import multipletests

COV = ["age", "sex_n", "edu", "mean_fd"]
NET_NAMES = R.NET_NAMES

def run():
    df = load_merged()
    pdf = df[df.group == "PD"].dropna(subset=["UPDRS3"] + COV).copy()
    subs = pdf["subject"].tolist()
    print(f"PD n={len(subs)} (UPDRS3 体素分析)")
    cov = pdf[["UPDRS3"] + COV].values.astype(float)
    cov = (cov - cov.mean(0)) / cov.std(0)
    X = np.column_stack([np.ones(len(subs)), cov])   # intercept + UPDRS3 + covs
    net = np.load(R.ATLAS_NET_NPY)
    os.makedirs(os.path.join(MAST, "voxel"), exist_ok=True)
    summ = []
    netrows = []
    for comp, name in [(0, "G1"), (1, "G2"), (2, "G3")]:
        Y = stack_gradient(subs, comp=comp)
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        resid = Y - X @ beta; dof = X.shape[0] - X.shape[1]
        sigma2 = (resid**2).sum(0) / dof
        se = np.sqrt(sigma2 * np.linalg.inv(X.T @ X)[1, 1])
        t = beta[1] / (se + 1e-12)
        p = 2 * (1 - stats.t.cdf(np.abs(t), dof))
        q = multipletests(p, method="fdr_bh")[1]; sig = q < 0.05
        node_vector_to_nifti(t, os.path.join(MAST, "voxel", f"UPDRS3_{name}_t.nii.gz"))
        node_vector_to_nifti(t * sig, os.path.join(MAST, "voxel", f"UPDRS3_{name}_t_fdr.nii.gz"))
        summ.append(dict(grad=name, n=len(subs), n_sig_fdr=int(sig.sum()),
                         t_min=round(float(t.min()), 2), t_max=round(float(t.max()), 2)))
        # 网络解码：显著节点(分正负)落在哪些网络
        for sign, msk in [("pos", sig & (t > 0)), ("neg", sig & (t < 0))]:
            if msk.sum() == 0: continue
            for i, nm in enumerate(NET_NAMES, 1):
                k = int((msk & (net == i)).sum())
                if k > 0: netrows.append(dict(grad=name, sign=sign, network=nm, n_sig_nodes=k))
        print(f"[{name}] sig_fdr={int(sig.sum())} t∈[{t.min():.2f},{t.max():.2f}]")
    pd.DataFrame(summ).to_csv(os.path.join(MAST, "voxel", "UPDRS3_voxel_summary.csv"), index=False)
    nd = pd.DataFrame(netrows)
    if len(nd):
        nd = nd.sort_values(["grad", "sign", "n_sig_nodes"], ascending=[True, True, False])
        nd.to_csv(os.path.join(MAST, "voxel", "UPDRS3_network_decode.csv"), index=False)
        print("\n=== 显著节点网络分布 ==="); print(nd.to_string())
    print("-> master/voxel/UPDRS3_*")

if __name__ == "__main__":
    run()
