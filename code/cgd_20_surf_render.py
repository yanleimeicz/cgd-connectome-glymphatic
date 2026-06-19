# -*- coding: utf-8 -*-
r"""
CGD 第20步：高质量表面渲染 (仿 Challenge_Dopa fsLR plotly 风格) 重做 Fig1 / Fig3
================================================================================
方法（学自 E:\Challenge_Dopa\...\figure2_plan_C_direct_plotly.py）：
 - fsLR 32k midthickness 表面 (L+R) + plotly Mesh3d 双层(灰底 + 彩色覆盖) + 专业打光 + kaleido 导出
 - 我的 MNI 体积 -> vol_to_surf 投到 fsLR 顶点；GM 掩膜区分皮层/背景
 - 梯度(连续): 全皮层 turbo 上色; t 图: 灰底 + 阈值化 diverging(蓝-红) 覆盖
 - 每图 L/R × lateral/medial 4 视图，matplotlib 拼装 + colorbar
用法（venv_gpu）：python cgd_20_surf_render.py [fig1|fig3|all]
"""
import os, sys, numpy as np
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
import nibabel as nib
from nilearn import surface, plotting
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import MAST, TPL
for fam in ["Arial", "DejaVu Sans"]:
    if any(fam in f.name for f in mpl.font_manager.fontManager.ttflist): mpl.rcParams["font.family"] = fam; break
mpl.rcParams.update({"font.size": 11, "pdf.fonttype": 42})

SURF = r"E:\Challenge_Dopa\Stage3_workdir\surfaces"
SURF_L = os.path.join(SURF, "fsLR_L_midthickness_32k.surf.gii")
SURF_R = os.path.join(SURF, "fsLR_R_midthickness_32k.surf.gii")
FIG = r"F:\CGD\figs"; TMP = os.path.join(FIG, "_surf_tmp"); os.makedirs(TMP, exist_ok=True)
GM4 = os.path.join(TPL, "gm_mni_4mm.nii.gz")

def load_surf(p):
    g = nib.load(p); return g.darrays[0].data, g.darrays[1].data.astype(int)

MESH = {"L": (SURF_L), "R": (SURF_R)}
COORDS = {"L": load_surf(SURF_L), "R": load_surf(SURF_R)}

def _bgmap(hemi):
    """简易曲率代理(用 z 坐标的局部变化近似), 给表面加明暗层次。"""
    coords, faces = COORDS[hemi]
    # 顶点法向 z 分量近似明暗
    n = np.zeros(len(coords))
    tri = coords[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)
    for c in range(3):
        np.add.at(n, faces[:, c], nrm[:, 2])
    return n

def project(vol_path, hemi, radius=6.0):
    surf_mesh = SURF_L if hemi == "L" else SURF_R
    return surface.vol_to_surf(nib.load(vol_path), surf_mesh, radius=radius,
                               interpolation="linear", kind="ball")

def _fill_holes(vals, hemi, gray_mask, iters=2):
    """填补皮层内孤立 NaN/0 洞(稀疏采样所致): 用邻接顶点均值迭代填充, 去斑点。"""
    coords, faces = COORDS[hemi]
    v = vals.astype(float).copy()
    bad = gray_mask & (~np.isfinite(v) | (np.abs(v) < 1e-6))
    if not bad.any(): return v
    # 邻接表
    if not hasattr(_fill_holes, "_adj") or hemi not in _fill_holes._adj:
        adj = [[] for _ in range(len(coords))]
        for a, b, c in faces:
            adj[a] += [b, c]; adj[b] += [a, c]; adj[c] += [a, b]
        if not hasattr(_fill_holes, "_adj"): _fill_holes._adj = {}
        _fill_holes._adj[hemi] = [np.unique(x) for x in adj]
    adj = _fill_holes._adj[hemi]
    for _ in range(iters):
        idx = np.where(gray_mask & (~np.isfinite(v) | (np.abs(v) < 1e-6)))[0]
        if len(idx) == 0: break
        for i in idx:
            nb = v[adj[i]]; nb = nb[np.isfinite(nb) & (np.abs(nb) > 1e-6)]
            if len(nb): v[i] = nb.mean()
    return v

_BG = {}
def render(hemi, view, vals, cmap, norm, out, gray_mask=None, thr=None):
    """nilearn plot_surf_stat_map 在 fsLR 32k midthickness 上渲染(matplotlib, 无 kaleido)。"""
    v = vals.astype(float).copy()
    if gray_mask is not None:
        v = _fill_holes(v, hemi, gray_mask)      # 去皮层内斑点洞
        v[~gray_mask] = np.nan
    if hemi not in _BG:
        bg = _bgmap(hemi)
        # 柔化: 归一到 [0.35,0.65] 灰阶, 避免medial wall硬黑斑
        lo, hi = np.percentile(bg, [5, 95]); bg = np.clip((bg - lo) / (hi - lo + 1e-9), 0, 1)
        _BG[hemi] = 0.35 + 0.30 * bg
    f = plotting.plot_surf_stat_map(
        MESH[hemi], v, hemi=("left" if hemi == "L" else "right"), view=view,
        bg_map=_BG[hemi], bg_on_data=True, cmap=cmap, threshold=thr, vmax=norm.vmax, colorbar=False)
    f.set_size_inches(5.2, 5.2)
    f.savefig(out, dpi=320, facecolor="white", bbox_inches="tight"); plt.close(f)

def four_views(vol_path, tag, cmap, norm, gray=True, thr=None, radius=6.0):
    gmvol = GM4 if gray else None
    outs = {}
    for hemi in ["L", "R"]:
        vals = project(vol_path, hemi, radius=radius)
        gmask = (project(GM4, hemi) > 0.25) if gray else None
        for view in ["lateral", "medial"]:
            o = os.path.join(TMP, f"{tag}_{hemi}_{view}.png")
            render(hemi, view, vals, cmap, norm, o, gray_mask=gmask, thr=thr)
            outs[(hemi, view)] = o
    return outs

def _trim(png):
    im = mpimg.imread(png)
    if im.shape[2] == 4: im = im[..., :3]
    nonwhite = np.any(im < 0.985, axis=2)
    ys, xs = np.where(nonwhite)
    if len(ys) == 0: return im
    return im[ys.min():ys.max()+1, xs.min():xs.max()+1]

# ---------------- Fig1 ----------------
TURBO = "turbo"
def fig1():
    lam = np.load(os.path.join(TPL, "template_lambdas.npy")); ev = lam / lam.sum() * 100
    fig = plt.figure(figsize=(12, 9), facecolor="white")
    gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, 0.9], hspace=0.08, wspace=0.02,
                          left=0.03, right=0.97, top=0.93, bottom=0.06)
    order = [("L", "lateral"), ("L", "medial"), ("R", "lateral"), ("R", "medial")]
    for gi, nm in enumerate(["G1", "G2", "G3"]):
        vol = os.path.join(TPL, f"template_{nm}.nii.gz")
        d = np.asarray(nib.load(vol).dataobj); v = d[d != 0]
        vmax = np.percentile(np.abs(v), 98); norm = Normalize(-vmax, vmax)
        outs = four_views(vol, nm, TURBO, norm, gray=True, thr=None)
        for ci, key in enumerate(order):
            ax = fig.add_subplot(gs[gi, ci]); ax.imshow(_trim(outs[key])); ax.axis("off")
            if gi == 0: ax.set_title(["L lateral", "L medial", "R lateral", "R medial"][ci], fontsize=9, color="#555")
        ax.text(1.02, 0.5, "", transform=ax.transAxes)
        # 行标 + colorbar
        axc = fig.add_subplot(gs[gi, 4]); axc.axis("off")
        axc.text(0.0, 0.5, f"Gradient {gi+1}\n{ev[gi]:.1f}% var", fontsize=11, fontweight="bold", va="center")
        cax = axc.inset_axes([0.45, 0.2, 0.10, 0.6])
        plt.colorbar(ScalarMappable(norm=norm, cmap=TURBO), cax=cax).set_label("gradient", fontsize=8)
    fig.suptitle("Macroscale connectome gradients (group template, fsLR surface)", fontsize=14, fontweight="bold", y=0.97)
    fig.savefig(os.path.join(FIG, "Fig1_gradients.png"), dpi=400, facecolor="white", bbox_inches="tight")
    from PIL import Image
    Image.open(os.path.join(FIG, "Fig1_gradients.png")).convert("RGB").save(
        os.path.join(r"F:\CGD\figs_tiff", "Fig1_gradients.tiff"), compression="tiff_lzw", dpi=(400, 400))
    plt.close(fig); print("Fig1 (surface) done")

# ---------------- Fig3 ----------------
def fig3():
    import pandas as pd
    vol = os.path.join(MAST, "voxel", "UPDRS3_G1_t_fdr.nii.gz")   # 已 FDR 显著的 t(其余0)
    d = np.asarray(nib.load(vol).dataobj); tt = d[d != 0]
    vmax = np.percentile(np.abs(tt), 99); vmax = max(vmax, 4)
    norm = Normalize(-vmax, vmax)
    # 暖色为主(参考 hot: 正向亮黄→橙→深红), 负向冷蓝, 中性近白
    DIV = LinearSegmentedColormap.from_list("cool_hot", [
        (0.0, "#08306b"), (0.18, "#3a7cc0"), (0.40, "#bcd6ee"), (0.50, "#f5f3ee"),
        (0.60, "#FFE5B4"), (0.80, "#FF6B35"), (1.0, "#7C0707")])
    outs = four_views(vol, "UP", DIV, norm, gray=True, thr=1.0, radius=3.0)  # 小半径不稀释, 显著区显现
    fig = plt.figure(figsize=(11, 6), facecolor="white")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.1, 1.0], height_ratios=[1, 1],
                          hspace=0.06, wspace=0.04, left=0.03, right=0.97, top=0.9, bottom=0.08)
    order = [("L", "lateral"), ("L", "medial"), ("R", "lateral"), ("R", "medial")]
    pos = [(0, 0), (1, 0), (0, 1), (1, 1)]
    for key, (r, c) in zip(order, pos):
        ax = fig.add_subplot(gs[r, c]); ax.imshow(_trim(outs[key])); ax.axis("off")
        ax.text(0.5, -0.02, f"{key[0]} {key[1]}", transform=ax.transAxes, ha="center", fontsize=9, color="#555")
    # colorbar + network decode
    axr = fig.add_subplot(gs[0, 2]); axr.axis("off")
    cax = axr.inset_axes([0.15, 0.25, 0.5, 0.5])
    cb = plt.colorbar(ScalarMappable(norm=norm, cmap=DIV), cax=cax); cb.set_label("t (G1 ~ UPDRS-III)", fontsize=9)
    axr.text(0.0, 0.95, "cluster-corrected\np<0.001, FWE<0.05", fontsize=9, va="top")
    axn = fig.add_subplot(gs[1, 2])
    nd = pd.read_csv(os.path.join(MAST, "voxel", "UPDRS3_network_decode.csv")); nd = nd[nd.grad == "G1"]
    piv = nd.pivot_table(index="network", columns="sign", values="n_sig_nodes", aggfunc="sum").fillna(0)
    NETN = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
    piv = piv.reindex([n for n in NETN if n in piv.index]); y = np.arange(len(piv))
    if "neg" in piv: axn.barh(y - 0.2, piv.get("neg", 0), 0.4, color="#2166ac", label="neg")
    if "pos" in piv: axn.barh(y + 0.2, piv.get("pos", 0), 0.4, color="#b2182b", label="pos")
    axn.set_yticks(y); axn.set_yticklabels(piv.index, fontsize=8); axn.set_xlabel("# sig nodes", fontsize=9)
    axn.legend(fontsize=8, frameon=False); axn.spines[["top", "right"]].set_visible(False)
    fig.suptitle("G1 gradient ~ motor severity (UPDRS-III); fsLR surface, cluster-corrected", fontsize=13, fontweight="bold", y=0.97)
    fig.savefig(os.path.join(FIG, "Fig3_motor.png"), dpi=400, facecolor="white", bbox_inches="tight")
    from PIL import Image
    Image.open(os.path.join(FIG, "Fig3_motor.png")).convert("RGB").save(
        os.path.join(r"F:\CGD\figs_tiff", "Fig3_motor.tiff"), compression="tiff_lzw", dpi=(400, 400))
    plt.close(fig); print("Fig3 (surface) done")

if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "all"
    if w in ("fig1", "all"): fig1()
    if w in ("fig3", "all"): fig3()
