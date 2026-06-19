# -*- coding: utf-8 -*-
r"""
CGD 第13步：AHBA PLS 的空间自相关零模型(spin/变异图 surrogate, brainsmash)
=========================================================================
MD 审稿要求：基因-影像空间关联需用保留空间自相关的零模型检验。
方法：brainsmash 用 Schaefer-400 质心距离矩阵生成保变异图的 surrogate 脑图，
      对每个 surrogate 重算 PLS R²，得空间零分布 -> p_spin。
产出 master/ahba/pls_spintest.csv + 缓存 expr/Y。
用法：python cgd_13_ahba_spintest.py
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import cgd_12_ahba as A           # 复用 get_atlas/parcellate_tmap/_patch_abagen + pandas 垫片
from cgd_lib import MAST
from sklearn.cross_decomposition import PLSRegression
OUT = os.path.join(MAST, "ahba"); os.makedirs(OUT, exist_ok=True)

def parcel_centroids(atlas_img):
    import nibabel as nib
    img = nib.load(atlas_img) if isinstance(atlas_img, str) else atlas_img
    a = np.asarray(img.dataobj).astype(int); aff = img.affine
    cents = []
    for i in range(1, 401):
        ijk = np.array(np.where(a == i))
        if ijk.shape[1] == 0: cents.append([np.nan]*3); continue
        c = ijk.mean(1); mni = aff @ np.array([*c, 1]); cents.append(mni[:3])
    return np.array(cents)

def main():
    atlas = A.get_atlas()
    print("[spin] 加载基因表达(本地)...", flush=True)
    import abagen
    A._patch_abagen()
    expr = abagen.get_expression_data(atlas, data_dir=r"F:\CGD\abagen-data",
                                      missing="centroids", lr_mirror="bidirectional", verbose=0)
    expr = expr.dropna(axis=1, how="any")
    tmap = os.path.join(MAST, "voxel", "UPDRS3_G1_t.nii.gz")
    yfull = A.parcellate_tmap(tmap, atlas)           # (400,)
    reg = expr.index.values - 1
    Y = yfull[reg]
    ok = ~np.isnan(Y)
    Xall = expr.values; idx = np.where(ok)[0]
    X = Xall[idx]; Yv = Y[idx]
    Xz = (X - X.mean(0)) / X.std(0); Yz = (Yv - Yv.mean()) / Yv.std()
    real_r2 = PLSRegression(1).fit(Xz, Yz).score(Xz, Yz)
    np.savez(os.path.join(OUT, "pls_cache.npz"), X=Xz, Y=Yz, reg=reg[ok])
    # 距离矩阵(只用有表达的区域)
    cents = parcel_centroids(atlas)[reg][ok]
    from scipy.spatial.distance import cdist
    D = cdist(cents, cents)
    # brainsmash 变异图 surrogate
    from brainsmash.mapgen.base import Base
    print(f"[spin] 生成 surrogate (n_region={ok.sum()}) ...", flush=True)
    gen = Base(Yz, D, resample=True)
    surr = gen(n=1000)                                # (1000, R)
    null = np.array([PLSRegression(1).fit(Xz, (s - s.mean())/s.std()).score(Xz, (s - s.mean())/s.std())
                     for s in surr])
    p_spin = (np.sum(null >= real_r2) + 1) / (len(null) + 1)
    res = pd.DataFrame([dict(R2=round(float(real_r2), 4), p_spin=round(float(p_spin), 4),
                             null_mean=round(float(null.mean()), 4), null_p95=round(float(np.percentile(null,95)),4),
                             n_region=int(ok.sum()), n_surrogate=len(null))])
    res.to_csv(os.path.join(OUT, "pls_spintest.csv"), index=False)
    np.save(os.path.join(OUT, "spin_null_r2.npy"), null)
    print(res.to_string())
    print(f"\n[spin] 真实 R²={real_r2:.3f}  spin p={p_spin:.4f}  (null 均值 {null.mean():.3f})")

if __name__ == "__main__":
    main()
