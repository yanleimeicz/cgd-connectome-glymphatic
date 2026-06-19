# -*- coding: utf-8 -*-
r"""
CGD 第19步：投稿前稳健性收尾
============================
A. 运动敏感性：
   - 去分化特征 vs 头动(meanFD) 相关(应弱) → 排除头动驱动
   - 头条 UPDRS3 关联 加严控制(meanFD + maxFD + n_scrub)
   - 低头动子样本(meanFD<0.2) 重测
B. 体素级 cluster 置换校正(替代/补充 node-wise FDR)：
   G1~UPDRS3 的 t 图 -> 形成阈 p<0.001 -> 3D 连通域 cluster -> 1000 次置换 max-cluster 零分布
   -> cluster-level p<0.05。
用法：python cgd_19_robustness.py [A|B|all]
"""
import os, sys, json, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import load_merged, MAST, DERIV, TPL, stack_gradient
import statsmodels.formula.api as smf
from scipy import stats, ndimage
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

FEATS = ["seg_Vis_Cont", "seg_SomMot_Cont", "seg_Vis_Default", "seg_mean", "G3_std", "G3_range"]
COV = ["age", "sex_n", "edu", "mean_fd"]

def add_motion(df):
    """补 maxFD(从 fd.npy) 与 n_scrub(从 qc.json)。"""
    rows = []
    for s in df["subject"]:
        fdf = os.path.join(DERIV, s, "func", "fd.npy"); qf = os.path.join(DERIV, s, "func", "qc.json")
        maxfd = float(np.load(fdf).max()) if os.path.exists(fdf) else np.nan
        nscr = json.load(open(qf)).get("n_scrub", np.nan) if os.path.exists(qf) else np.nan
        rows.append((s, maxfd, nscr))
    m = pd.DataFrame(rows, columns=["subject", "max_fd", "n_scrub"])
    return df.merge(m, on="subject", how="left")

def z(s): return (s - s.mean()) / s.std()

def stage_A():
    feats = pd.read_csv(os.path.join(MAST, "gradient_features_unaligned.csv"))
    df = load_merged(); df = df[df.group == "PD"].merge(feats, on="subject", how="inner", suffixes=("", "_f"))
    df = add_motion(df)
    print("=== A1. 去分化特征 vs 头动(meanFD) 相关(应弱, 证明非头动驱动) ===")
    for f in FEATS:
        d = df.dropna(subset=[f, "mean_fd"]); r, p = stats.pearsonr(d[f], d["mean_fd"])
        print(f"  {f} vs meanFD: r={r:+.3f} (p={p:.3f})")
    d = df.dropna(subset=["UPDRS3", "mean_fd"]); r, p = stats.pearsonr(d["UPDRS3"], d["mean_fd"])
    print(f"  UPDRS3 vs meanFD: r={r:+.3f} (p={p:.3f})")
    print("\n=== A2. 头条关联 加严运动控制 (||基线: +meanFD; 加严: +maxFD+n_scrub) ===")
    rows = []
    for f in FEATS:
        d = df.dropna(subset=[f, "UPDRS3"] + COV + ["max_fd", "n_scrub"]).copy()
        d["y"] = z(d[f]); d["e"] = z(d["UPDRS3"])
        b0 = smf.ols("y ~ e + age + sex_n + edu + mean_fd", data=d).fit()
        b1 = smf.ols("y ~ e + age + sex_n + edu + mean_fd + max_fd + n_scrub", data=d).fit()
        rows.append(dict(feature=f, beta_base=round(b0.params["e"], 3), p_base=round(b0.pvalues["e"], 4),
                         beta_strict=round(b1.params["e"], 3), p_strict=round(b1.pvalues["e"], 4), n=len(d)))
    A2 = pd.DataFrame(rows); print(A2.to_string())
    print("\n=== A3. 低头动子样本 (meanFD<0.2) 重测 ===")
    lo = df[df.mean_fd < 0.2]; rows = []
    for f in FEATS:
        d = lo.dropna(subset=[f, "UPDRS3"] + COV).copy()
        if len(d) < 25: continue
        d["y"] = z(d[f]); d["e"] = z(d["UPDRS3"])
        r = smf.ols("y ~ e + age + sex_n + edu + mean_fd", data=d).fit()
        rows.append(dict(feature=f, beta=round(r.params["e"], 3), p=round(r.pvalues["e"], 4), n=len(d)))
    A3 = pd.DataFrame(rows); print(A3.to_string())
    A2.to_csv(os.path.join(MAST, "robust_motion_strict.csv"), index=False)
    A3.to_csv(os.path.join(MAST, "robust_motion_lowmotion.csv"), index=False)
    print(f"\n低头动子样本 n={len(lo)} -> robust_motion_*.csv")

def _tmap(X, Y):
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta; dof = X.shape[0] - X.shape[1]
    sigma2 = (resid ** 2).sum(0) / dof
    se = np.sqrt(sigma2 * np.linalg.inv(X.T @ X)[1, 1])
    return beta[1] / (se + 1e-12), dof

def stage_B(nperm=1000):
    import nibabel as nib
    df = load_merged(); pdf = df[df.group == "PD"].dropna(subset=["UPDRS3"] + COV).copy()
    subs = pdf["subject"].tolist()
    cov = pdf[["UPDRS3"] + COV].values.astype(float); cov = (cov - cov.mean(0)) / cov.std(0)
    X = np.column_stack([np.ones(len(subs)), cov])
    Y = stack_gradient(subs, comp=0)            # G1 (n, Nc)
    t, dof = _tmap(X, Y)
    tcrit = stats.t.ppf(1 - 0.001 / 2, dof)     # 形成阈 p<0.001 双侧
    # 节点 -> GM4 体积, 连通域
    gm4 = nib.load(TPL + r"\gm_mni_4mm.nii.gz"); mask = np.asarray(gm4.dataobj) > 0
    canon = np.load(TPL + r"\canonical_nodes.npy")
    def clusters(tvec):
        vol = np.zeros(mask.shape, bool); full = np.zeros(int(mask.sum()), bool); full[canon] = np.abs(tvec) > tcrit
        vol[mask] = full
        lab, n = ndimage.label(vol, structure=np.ones((3, 3, 3)))
        return np.bincount(lab.ravel())[1:] if n else np.array([])
    obs = clusters(t); obs_sorted = np.sort(obs)[::-1]
    # 置换 max-cluster 零分布
    rng = np.random.RandomState(0); maxnull = []
    upd = X[:, 1].copy()
    for i in range(nperm):
        Xp = X.copy(); Xp[:, 1] = rng.permutation(upd)
        tp, _ = _tmap(Xp, Y); cl = clusters(tp)
        maxnull.append(cl.max() if len(cl) else 0)
    maxnull = np.array(maxnull); thr95 = np.percentile(maxnull, 95)
    sig = obs_sorted[obs_sorted > thr95]
    print(f"=== B. 体素 cluster 置换校正 (G1~UPDRS3, n={len(subs)}, 形成阈 p<0.001, {nperm}perm) ===")
    print(f"形成阈 |t|>{tcrit:.2f}; null max-cluster 95分位={thr95:.0f} 体素")
    print(f"观测 cluster 数={len(obs)}, 最大={obs_sorted[:5] if len(obs) else []}")
    print(f"cluster-level p<0.05 存活 cluster 数={len(sig)} (大小: {sig.astype(int).tolist()})")
    for c in obs_sorted[:5]:
        p = (np.sum(maxnull >= c) + 1) / (nperm + 1)
        print(f"  cluster {int(c)} 体素: cluster-p={p:.4f}")
    pd.DataFrame(dict(cluster_size=obs_sorted.astype(int),
                      cluster_p=[(np.sum(maxnull >= c) + 1) / (nperm + 1) for c in obs_sorted])
                 ).to_csv(os.path.join(MAST, "voxel", "G1_UPDRS3_cluster_perm.csv"), index=False)
    print("-> master/voxel/G1_UPDRS3_cluster_perm.csv")

if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "all"
    if w in ("A", "all"): stage_A()
    if w in ("B", "all"): stage_B()
