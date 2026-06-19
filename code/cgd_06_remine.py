# -*- coding: utf-8 -*-
r"""
CGD 第6步：未对齐梯度特征重算 + 穷尽式关联（Phase1 修正 + Phase2 深挖）
=====================================================================
Phase1 修正：Procrustes 对齐带缩放会抹平个体"收缩"差异 -> 收缩/分化特征一律用
            【未对齐梯度】的符号/反射不变量(Euclidean 距离类)。
特征(每例)：
  - 全局：G1/G2/G3 explvar(特征值)、range、std；ecc_mean(全局偏心)
  - 网络(Schaefer-400/7net)：每网络弥散(within-net spread)、网络间质心距离矩阵、
    平均网络间距离(整体分化)、感觉-跨模态关键对距离(Vis-Default, SomMot-Default)
关联：PD 内 vs {MoCA,MMSE,UPDRS3,HY,dur_mo}(校正 age/sex/edu/fd) + 谱趋势 + HC vs PD(协议匹配)。

用法：
  python cgd_06_remine.py features [--workers W]   # 重算未对齐特征 -> master/gradient_features_unaligned.csv
  python cgd_06_remine.py assoc                     # 穷尽关联 -> master/remine_*.csv
"""
import os, sys, json, argparse, traceback
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import cgd_02_gradient as G
from cgd_lib import MAST, DERIV

NET_NAMES = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
ATLAS_NET_NPY = os.path.join(G.TPL, "schaefer_net_canon.npy")   # 每 canonical 节点的网络编号(1-7,0=无)

def build_atlas_nodes():
    if os.path.exists(ATLAS_NET_NPY): return np.load(ATLAS_NET_NPY)
    import nibabel as nib
    from nilearn import datasets, image
    sch = datasets.fetch_atlas_schaefer_2018(n_rois=400, yeo_networks=7, resolution_mm=2)
    labels = [l.decode() if isinstance(l, bytes) else l for l in sch["labels"]]
    gm4 = nib.load(G.GM4); mask = np.asarray(gm4.dataobj) > 0
    a = image.resample_to_img(sch["maps"], gm4, interpolation="nearest", force_resample=True, copy_header=True)
    parc = np.asarray(a.dataobj).astype(int)[mask][np.load(G.NODES)]   # canonical 节点 parcel id
    net = np.zeros(parc.shape, int)
    for pid in np.unique(parc):
        if pid == 0: continue
        nm = labels[pid]            # '7Networks_LH_Vis_1'
        for i, n in enumerate(NET_NAMES, 1):
            if "_" + n + "_" in nm or nm.endswith("_" + n): net[parc == pid] = i
    np.save(ATLAS_NET_NPY, net)
    print("[atlas] 节点网络分配:", {NET_NAMES[i-1]: int((net == i).sum()) for i in range(1, 8)})
    return net

def features_one(sub):
    try:
        import nibabel as nib
        from brainspace.gradient import GradientMaps
        outd = os.path.join(DERIV, sub, "func")
        if not os.path.exists(os.path.join(outd, "func_mni3mm_clean.nii.gz")): return None
        gm4mask = np.asarray(nib.load(G.GM4).dataobj) > 0
        canon = np.load(G.NODES); net = np.load(ATLAS_NET_NPY)
        ts = G.load_nodes_ts(sub, gm4mask, canon)
        if ts.shape[0] < 50: return None
        aff = G.affinity(ts)
        gm = GradientMaps(n_components=10, approach="dm", kernel=None, random_state=0)
        gm.fit(aff)
        grad = gm.gradients_.astype(np.float64)     # 未对齐 (Nc,10) — 距离类不变量
        lam = gm.lambdas_; ev = lam / lam.sum()
        f = {"subject": sub}
        for g in range(3):
            x = grad[:, g]
            f[f"G{g+1}_explvar"] = float(ev[g])
            f[f"G{g+1}_range"]   = float(np.percentile(x, 97.5) - np.percentile(x, 2.5))
            f[f"G{g+1}_std"]     = float(np.std(x))
        M = grad[:, :3]; cen = M.mean(0)
        f["ecc_mean"] = float(np.sqrt(((M - cen)**2).sum(1)).mean())
        f["expl3_sum"] = float(ev[:3].sum())
        # 网络质心(3D) + 弥散
        cents = {}
        for i, nm in enumerate(NET_NAMES, 1):
            m = net == i
            if m.sum() < 5: continue
            sub_pts = M[m]; c = sub_pts.mean(0); cents[nm] = c
            f[f"disp_{nm}"] = float(np.sqrt(((sub_pts - c)**2).sum(1)).mean())
        # 网络间质心距离(分化/segregation)
        dists = []
        for i in range(len(NET_NAMES)):
            for j in range(i+1, len(NET_NAMES)):
                a_, b_ = NET_NAMES[i], NET_NAMES[j]
                if a_ in cents and b_ in cents:
                    d = float(np.sqrt(((cents[a_]-cents[b_])**2).sum())); dists.append(d)
                    if (a_, b_) in [("Vis", "Default"), ("SomMot", "Default"),
                                    ("Vis", "Cont"), ("SomMot", "Cont")]:
                        f[f"seg_{a_}_{b_}"] = d
        f["seg_mean"] = float(np.mean(dists)) if dists else np.nan
        return f
    except Exception as e:
        open(os.path.join(G.LOGS, f"remine_{sub}.txt"), "w").write(traceback.format_exc())
        return {"subject": sub, "error": str(e)[:80]}

def stage_features(workers):
    build_atlas_nodes()
    subs = G.all_subs()
    print(f"[features] {len(subs)} 例 workers={workers}", flush=True)
    import csv
    from concurrent.futures import ProcessPoolExecutor, as_completed
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(features_one, s) for s in subs]), 1):
            r = fut.result()
            if r and "error" not in r: rows.append(r)
            if i % 25 == 0: print(f"  {i}/{len(subs)} ok={len(rows)}", flush=True)
    rows.sort(key=lambda r: r["subject"])
    keys = ["subject"] + [k for k in rows[0] if k != "subject"]
    with open(os.path.join(MAST, "gradient_features_unaligned.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print(f"[features] {len(rows)} 例 {len(keys)-1} 特征 -> master/gradient_features_unaligned.csv")

# ---------------- 关联 ----------------
def stage_assoc():
    import pandas as pd, statsmodels.formula.api as smf
    from scipy import stats
    from statsmodels.stats.multitest import multipletests
    from cgd_lib import load_merged
    feats = pd.read_csv(os.path.join(MAST, "gradient_features_unaligned.csv"))
    base = load_merged()[["subject", "group", "spec", "MoCA", "MMSE", "UPDRS3", "HY",
                          "dur_mo", "age", "sex_n", "edu", "mean_fd", "qc_pass"]]
    df = feats.merge(base, on="subject", how="left")
    qc = pd.read_csv(os.path.join(MAST, "fmri_qc.csv"))[["subject", "n_orig"]]
    df = df.merge(qc, on="subject", how="left"); df["proto_long"] = (df["n_orig"] >= 200).astype(int)
    FEATS = [c for c in feats.columns if c != "subject"]
    COV = ["age", "sex_n", "edu", "mean_fd"]

    # A) PD 内多终点回归
    pd_df = df[df.group == "PD"]
    rowsA = []
    for ep in ["MoCA", "MMSE", "UPDRS3", "HY", "dur_mo"]:
        for fe in FEATS:
            d = pd_df.dropna(subset=[fe, ep] + COV)
            if len(d) < 40: continue
            d = d.assign(y=(d[fe]-d[fe].mean())/d[fe].std(), e=(d[ep]-d[ep].mean())/d[ep].std())
            r = smf.ols("y ~ e + age + sex_n + edu + mean_fd", data=d).fit()
            rowsA.append(dict(endpoint=ep, feature=fe, beta=round(r.params["e"], 3),
                              p=r.pvalues["e"], n=len(d)))
    A = pd.DataFrame(rowsA)
    A["p_fdr"] = np.nan
    for ep in A.endpoint.unique():
        idx = A.endpoint == ep
        A.loc[idx, "p_fdr"] = multipletests(A.loc[idx, "p"], method="fdr_bh")[1]
    A = A.sort_values("p"); A["p"] = A["p"].round(4); A["p_fdr"] = A["p_fdr"].round(4)
    A.to_csv(os.path.join(MAST, "remine_PD_endpoints.csv"), index=False)

    # B) HC vs PD 协议匹配
    m = df[(df.proto_long == 1) & df.group.isin(["HC", "PD"])].copy()
    m["is_pd"] = (m.group == "PD").astype(int)
    rowsB = []
    for fe in FEATS:
        d = m.dropna(subset=[fe] + COV)
        if d["is_pd"].nunique() < 2: continue
        d = d.assign(y=(d[fe]-d[fe].mean())/d[fe].std())
        r = smf.ols("y ~ is_pd + age + sex_n + edu + mean_fd", data=d).fit()
        rowsB.append(dict(feature=fe, beta_PD=round(r.params["is_pd"], 3), p=r.pvalues["is_pd"],
                          n=len(d), HC=round(d[d.is_pd==0][fe].mean(),3), PD=round(d[d.is_pd==1][fe].mean(),3)))
    B = pd.DataFrame(rowsB); B["p_fdr"] = multipletests(B["p"], method="fdr_bh")[1]
    B = B.sort_values("p"); B["p"] = B["p"].round(4); B["p_fdr"] = B["p_fdr"].round(4)
    B.to_csv(os.path.join(MAST, "remine_HCvsPD.csv"), index=False)

    print("=== A. PD 内 最强关联(top15 by p) ===")
    print(A.head(15).to_string())
    print("\n=== B. HC vs PD 最强(top12) ===")
    print(B.head(12).to_string())
    print(f"\nA 显著(p_fdr<.05): {(A.p_fdr<.05).sum()} / {len(A)};  B 显著: {(B.p_fdr<.05).sum()} / {len(B)}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["features", "assoc"])
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    if a.stage == "features": stage_features(a.workers)
    else: stage_assoc()
