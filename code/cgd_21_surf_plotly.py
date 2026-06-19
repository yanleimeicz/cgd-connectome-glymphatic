# -*- coding: utf-8 -*-
r"""
CGD 第21步：plotly WebGL 表面渲染 (完全对齐 Challenge_Dopa 风格) 重做 Fig1/Fig3
==============================================================================
fsLR 32k midthickness + plotly Mesh3d 双层(灰底 + intensity/colorscale 彩色覆盖) + 专业打光。
梯度: 全皮层 turbo 连续; t 图: 灰底 + 暖色(参考 hot: 正)/冷色(负) 阈值化覆盖。
依赖 plotly 5.x + kaleido 0.2.1（写图 WebGL）。
用法: python cgd_21_surf_plotly.py [fig1|fig3|all]
"""
import os, sys, numpy as np
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
import nibabel as nib
from nilearn import surface
import plotly.graph_objects as go
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import MAST, TPL
for fam in ["Arial", "DejaVu Sans"]:
    if any(fam in f.name for f in mpl.font_manager.fontManager.ttflist): mpl.rcParams["font.family"] = fam; break

SURF = r"E:\Challenge_Dopa\Stage3_workdir\surfaces"
SURF_L = os.path.join(SURF, "fsLR_L_midthickness_32k.surf.gii")
SURF_R = os.path.join(SURF, "fsLR_R_midthickness_32k.surf.gii")
FIG = r"F:\CGD\figs"; TMP = os.path.join(FIG, "_surf_tmp"); os.makedirs(TMP, exist_ok=True)
TIFF = r"F:\CGD\figs_tiff"; GM4 = os.path.join(TPL, "gm_mni_4mm.nii.gz")

def load_surf(p):
    g = nib.load(p); return g.darrays[0].data, g.darrays[1].data.astype(int)
COORDS = {"L": load_surf(SURF_L), "R": load_surf(SURF_R)}
MESH = {"L": SURF_L, "R": SURF_R}
CAM = {("L", "lateral"): dict(x=-1.7, y=0, z=0), ("L", "medial"): dict(x=1.7, y=0, z=0),
       ("R", "lateral"): dict(x=1.7, y=0, z=0), ("R", "medial"): dict(x=-1.7, y=0, z=0)}

# 暖色(参考) + 冷色(负)
HOT = ["#FFE5B4", "#FF6B35", "#7C0707"]
COOL = ["#c6dbef", "#4292c6", "#08306b"]
def cmap_warm_cool():
    return LinearSegmentedColormap.from_list("cool_warm", [
        (0.0, "#08306b"), (0.18, "#4292c6"), (0.42, "#c6dbef"),
        (0.5, "#f2f2f2"), (0.58, "#FFE5B4"), (0.82, "#FF6B35"), (1.0, "#7C0707")])
def cmap_hot():
    return LinearSegmentedColormap.from_list("hot_ref", [(0.0, "#FFE5B4"), (0.4, "#FF6B35"), (1.0, "#7C0707")])

def project(vol, hemi, radius):
    return surface.vol_to_surf(nib.load(vol), MESH[hemi], radius=radius, interpolation="linear", kind="ball")

def _cs(cm, n=24):
    return [[i / (n - 1), "rgb(%d,%d,%d)" % tuple(int(c * 255) for c in cm(i / (n - 1))[:3])] for i in range(n)]

def render(hemi, view, vals, cm, vmin, vmax, out, gray_mask=None, thr=None, W=1000, H=850):
    coords, faces = COORDS[hemi]
    fig = go.Figure()
    fig.add_trace(go.Mesh3d(x=coords[:, 0], y=coords[:, 1], z=coords[:, 2], i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color="#c9c9c9", opacity=1.0, lighting=dict(ambient=0.65, diffuse=0.6, specular=0.04, roughness=0.9),
        lightposition=dict(x=100, y=200, z=10000), showscale=False, hoverinfo="skip", flatshading=False))
    fmean = np.nanmean(vals[faces], axis=1); valid = ~np.isnan(fmean)
    if gray_mask is not None: valid &= (gray_mask[faces].mean(1) > 0.5)
    if thr is not None: valid &= (np.abs(fmean) >= thr)
    if valid.sum() > 0:
        sf = faces[valid]; inten = np.nan_to_num(vals, nan=vmin)
        fig.add_trace(go.Mesh3d(x=coords[:, 0], y=coords[:, 1], z=coords[:, 2], i=sf[:, 0], j=sf[:, 1], k=sf[:, 2],
            intensity=inten, intensitymode="vertex", colorscale=_cs(cm), cmin=vmin, cmax=vmax, opacity=1.0,
            lighting=dict(ambient=0.75, diffuse=0.7, specular=0.08, roughness=0.85),
            lightposition=dict(x=100, y=200, z=10000), showscale=False, hoverinfo="skip", flatshading=False))
    fig.update_layout(scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
        bgcolor="white", aspectmode="data", camera=dict(eye=CAM[(hemi, view)], up=dict(x=0, y=0, z=1))),
        paper_bgcolor="white", margin=dict(l=0, r=0, t=0, b=0), showlegend=False, width=W, height=H)
    fig.write_image(out, scale=2)

def four(vol, tag, cm, vmin, vmax, radius, thr=None):
    outs = {}
    for hemi in ["L", "R"]:
        vals = project(vol, hemi, radius); gm = project(GM4, hemi, radius) > 0.25
        for view in ["lateral", "medial"]:
            o = os.path.join(TMP, f"P_{tag}_{hemi}_{view}.png")
            render(hemi, view, vals, cm, vmin, vmax, o, gray_mask=gm, thr=thr)
            outs[(hemi, view)] = o
    return outs

def _trim(png, pad=6):
    im = mpimg.imread(png)
    if im.ndim == 3 and im.shape[2] == 4: im = im[..., :3]
    nz = np.any(im < 0.985, axis=2); ys, xs = np.where(nz)
    if len(ys) == 0: return im
    y0, y1, x0, x1 = max(ys.min()-pad, 0), ys.max()+pad, max(xs.min()-pad, 0), xs.max()+pad
    return im[y0:y1, x0:x1]

def fig1():
    lam = np.load(os.path.join(TPL, "template_lambdas.npy")); ev = lam / lam.sum() * 100
    fig = plt.figure(figsize=(12, 9), facecolor="white")
    gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, 0.55], hspace=0.04, wspace=0.01,
                          left=0.02, right=0.98, top=0.93, bottom=0.04)
    order = [("L", "lateral"), ("L", "medial"), ("R", "lateral"), ("R", "medial")]
    cm = plt.get_cmap("turbo")
    for gi, nm in enumerate(["G1", "G2", "G3"]):
        vol = os.path.join(TPL, f"template_{nm}.nii.gz"); d = np.asarray(nib.load(vol).dataobj); v = d[d != 0]
        vmax = float(np.percentile(np.abs(v), 98))
        outs = four(vol, nm, cm, -vmax, vmax, radius=6.0, thr=None)
        for ci, key in enumerate(order):
            ax = fig.add_subplot(gs[gi, ci]); ax.imshow(_trim(outs[key])); ax.axis("off")
            if gi == 0: ax.set_title(["L lateral", "L medial", "R lateral", "R medial"][ci], fontsize=9, color="#555")
        axc = fig.add_subplot(gs[gi, 4]); axc.axis("off")
        axc.text(0.0, 0.5, f"Gradient {gi+1}\n{ev[gi]:.1f}% var", fontsize=11, fontweight="bold", va="center")
        cax = axc.inset_axes([0.55, 0.25, 0.10, 0.5])
        plt.colorbar(ScalarMappable(Normalize(-vmax, vmax), cm), cax=cax).set_label("gradient", fontsize=8)
    fig.suptitle("Macroscale connectome gradients (group template, fsLR surface)", fontsize=14, fontweight="bold", y=0.965)
    fig.savefig(os.path.join(FIG, "Fig1_gradients.png"), dpi=400, facecolor="white", bbox_inches="tight")
    from PIL import Image
    Image.open(os.path.join(FIG, "Fig1_gradients.png")).convert("RGB").save(os.path.join(TIFF, "Fig1_gradients.tiff"), compression="tiff_lzw", dpi=(400, 400))
    plt.close(fig); print("Fig1 plotly done")

def fig3():
    import pandas as pd
    vol = os.path.join(MAST, "voxel", "UPDRS3_G1_t_fdr.nii.gz")
    d = np.asarray(nib.load(vol).dataobj); tt = d[d != 0]; vmax = max(float(np.percentile(np.abs(tt), 99)), 4)
    cm = cmap_warm_cool()
    outs = four(vol, "UP", cm, -vmax, vmax, radius=3.0, thr=1.0)
    fig = plt.figure(figsize=(11, 6), facecolor="white")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.1, 0.95], hspace=0.02, wspace=0.02, left=0.02, right=0.98, top=0.9, bottom=0.06)
    order = [("L", "lateral"), ("L", "medial"), ("R", "lateral"), ("R", "medial")]; pos = [(0, 0), (1, 0), (0, 1), (1, 1)]
    for key, (r, c) in zip(order, pos):
        ax = fig.add_subplot(gs[r, c]); ax.imshow(_trim(outs[key])); ax.axis("off")
        ax.text(0.5, 0.0, f"{key[0]} {key[1]}", transform=ax.transAxes, ha="center", fontsize=9, color="#555")
    axr = fig.add_subplot(gs[0, 2]); axr.axis("off")
    cax = axr.inset_axes([0.12, 0.3, 0.45, 0.5])
    plt.colorbar(ScalarMappable(Normalize(-vmax, vmax), cm), cax=cax).set_label("t  (G1 ~ UPDRS-III)", fontsize=9)
    axr.text(0.0, 0.97, "cluster-corrected\np<0.001, FWE<0.05", fontsize=9, va="top")
    axn = fig.add_subplot(gs[1, 2])
    nd = pd.read_csv(os.path.join(MAST, "voxel", "UPDRS3_network_decode.csv")); nd = nd[nd.grad == "G1"]
    piv = nd.pivot_table(index="network", columns="sign", values="n_sig_nodes", aggfunc="sum").fillna(0)
    NETN = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]; piv = piv.reindex([n for n in NETN if n in piv.index]); y = np.arange(len(piv))
    if "neg" in piv: axn.barh(y - 0.2, piv.get("neg", 0), 0.4, color="#08519c", label="neg")
    if "pos" in piv: axn.barh(y + 0.2, piv.get("pos", 0), 0.4, color="#b2182b", label="pos")
    axn.set_yticks(y); axn.set_yticklabels(piv.index, fontsize=8); axn.set_xlabel("# sig nodes", fontsize=9)
    axn.legend(fontsize=8, frameon=False); axn.spines[["top", "right"]].set_visible(False)
    fig.suptitle("G1 gradient ~ motor severity (UPDRS-III); fsLR surface, cluster-corrected", fontsize=13, fontweight="bold", y=0.965)
    fig.savefig(os.path.join(FIG, "Fig3_motor.png"), dpi=400, facecolor="white", bbox_inches="tight")
    from PIL import Image
    Image.open(os.path.join(FIG, "Fig3_motor.png")).convert("RGB").save(os.path.join(TIFF, "Fig3_motor.tiff"), compression="tiff_lzw", dpi=(400, 400))
    plt.close(fig); print("Fig3 plotly done")

if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "all"
    if w in ("fig1", "all"): fig1()
    if w in ("fig3", "all"): fig3()
