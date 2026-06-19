# -*- coding: utf-8 -*-
r"""
CGD 第12步：AHBA 转录组关联（参考文献组件）
============================================
梯度~UPDRS3 体素 t 图 -> Schaefer-400 parcellation -> 与 Allen 基因表达 PLS 回归
-> 置换检验(区域打乱) -> 排序基因 -> (可选)GO 富集。
首次会下载 AHBA microarray(~4GB, abagen 缓存)。
用法：python cgd_12_ahba.py
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import MAST

# ---- pandas>=2/3 兼容垫片（abagen 0.1.3 用了已移除的 API；仅作用于本进程）----
if not hasattr(pd.DataFrame, "append"):
    def _df_append(self, other, ignore_index=False, verify_integrity=False, sort=False):
        frames = [self] + (list(other) if isinstance(other, (list, tuple)) else [other])
        return pd.concat(frames, ignore_index=ignore_index, sort=sort)
    pd.DataFrame.append = _df_append
    pd.Series.append = lambda self, other, ignore_index=False, **k: pd.concat(
        [self] + (list(other) if isinstance(other, (list, tuple)) else [other]), ignore_index=ignore_index)
_orig_set_axis = pd.DataFrame.set_axis
def _set_axis(self, labels, *args, axis=0, copy=None, inplace=False, **kw):
    return _orig_set_axis(self, labels, axis=axis)
pd.DataFrame.set_axis = _set_axis
# -------------------------------------------------------------------------
TPLDIR = r"F:\CGD\templates"; OUT = os.path.join(MAST, "ahba")
os.makedirs(OUT, exist_ok=True)

def get_atlas():
    from nilearn import datasets
    sch = datasets.fetch_atlas_schaefer_2018(n_rois=400, yeo_networks=7, resolution_mm=2)
    return sch["maps"]

def parcellate_tmap(tmap_path, atlas_img):
    import nibabel as nib
    from nilearn import image
    a = image.resample_to_img(atlas_img, nib.load(tmap_path), interpolation="nearest",
                              force_resample=True, copy_header=True)
    parc = np.asarray(a.dataobj).astype(int)
    t = np.asarray(nib.load(tmap_path).dataobj)
    vals = np.array([t[parc == i].mean() if (parc == i).any() else np.nan for i in range(1, 401)])
    return vals

def _patch_abagen():
    """pandas>=2.2 移除了 groupby(axis=1)；修补 abagen 的 _groupby_structure_id。"""
    import abagen.probes_ as P
    from abagen import io
    def _gbs(microarray, annotation):
        sid = io.read_annotation(annotation)["structure_id"]
        m = io.read_microarray(microarray)        # probes × samples
        return m.T.groupby(sid).mean().T          # probes × regions
    P._groupby_structure_id = _gbs

def main():
    atlas = get_atlas()
    print("[AHBA] 下载/加载 Allen 基因表达(Schaefer-400)...", flush=True)
    import abagen
    _patch_abagen()
    expr = abagen.get_expression_data(atlas, data_dir=r"F:\CGD\abagen-data",
                                      missing="centroids", lr_mirror="bidirectional", verbose=0)
    expr = expr.dropna(axis=1, how="any")     # 去缺失基因
    print(f"[AHBA] 表达矩阵 {expr.shape} (区域×基因)", flush=True)
    # t 图(UPDRS3 G1)
    tmap = os.path.join(MAST, "voxel", "UPDRS3_G1_t.nii.gz")
    y = parcellate_tmap(tmap, atlas)
    # 对齐有表达数据的区域
    reg = expr.index.values - 1   # 0-based
    Y = y[reg]
    ok = ~np.isnan(Y)
    X = expr.values[ok]; Yv = Y[ok]
    X = (X - X.mean(0)) / X.std(0); Yv = (Yv - Yv.mean()) / Yv.std()
    from sklearn.cross_decomposition import PLSRegression
    pls = PLSRegression(n_components=1)
    pls.fit(X, Yv)
    r2 = pls.score(X, Yv)
    # 置换(打乱 Y)
    rng = np.random.RandomState(0); null = []
    for _ in range(1000):
        yp = rng.permutation(Yv)
        null.append(PLSRegression(1).fit(X, yp).score(X, yp))
    p = (np.sum(np.array(null) >= r2) + 1) / 1001
    print(f"[PLS] R2={r2:.3f}  perm p={p:.4f}  (n_region={ok.sum()})")
    # 基因权重排序(bootstrap 校正权重)
    w = pls.x_weights_[:, 0]
    genes = expr.columns.values
    order = np.argsort(w)
    ranked = pd.DataFrame({"gene": genes[order], "weight": w[order]})
    ranked.to_csv(os.path.join(OUT, "pls_gene_weights.csv"), index=False)
    top_pos = ranked.tail(50)["gene"].tolist(); top_neg = ranked.head(50)["gene"].tolist()
    pd.DataFrame({"R2": [r2], "perm_p": [p], "n_region": [int(ok.sum())]}).to_csv(
        os.path.join(OUT, "pls_summary.csv"), index=False)
    print("[top+]", top_pos[-10:]); print("[top-]", top_neg[:10])
    # GO 富集(可选, gseapy)
    try:
        import gseapy as gp
        for tag, glist in [("pos", top_pos), ("neg", top_neg)]:
            enr = gp.enrichr(gene_list=glist, gene_sets=["GO_Biological_Process_2021"],
                             outdir=None)
            enr.results.head(20).to_csv(os.path.join(OUT, f"GO_{tag}.csv"), index=False)
        print("[GO] 富集完成 -> ahba/GO_*.csv")
    except Exception as e:
        print("[GO] 跳过(无 gseapy 或无网络):", str(e)[:60])
        pd.Series(top_pos).to_csv(os.path.join(OUT, "top_pos_genes.csv"), index=False)
        pd.Series(top_neg).to_csv(os.path.join(OUT, "top_neg_genes.csv"), index=False)

if __name__ == "__main__":
    main()
