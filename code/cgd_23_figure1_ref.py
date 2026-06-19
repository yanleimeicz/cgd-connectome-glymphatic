# -*- coding: utf-8 -*-
r"""
CGD: Figure 1 = 参考文献(Xia2020 Fig1)版式  [v2: 按用户逐条修改]
================================================================
A/B/C = Gradient 1/2/3。每行3列：
  左: 梯度表面(4视图, 每个标方位) + 横向色标; 行标题条在脑图上方(不重叠)
  中: 全局直方图 PD vs HC 叠绘 + KDE 曲线 + 标注
  右: 分系统(Yeo-7)直方图
全部字体黑色(网络标签用网络色)。无灰字。
"""
import os, sys, numpy as np
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from scipy import stats
import nibabel as nib
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import TPL, DERIV, load_merged
import cgd_06_remine as R
for fam in ["Arial", "DejaVu Sans"]:
    if any(fam in f.name for f in mpl.font_manager.fontManager.ttflist): mpl.rcParams["font.family"] = fam; break
mpl.rcParams.update({"font.size": 9, "text.color": "black", "axes.labelcolor": "black",
                     "xtick.color": "black", "ytick.color": "black",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7})
TMP = r"F:\CGD\figs\_surf_tmp"; OUT = r"F:\CGD\figs_MD"; TIFFD = r"F:\CGD\figs_tiff"
YEO = {"Vis": "#781286", "SomMot": "#4682B4", "DorsAttn": "#00760E", "SalVentAttn": "#C43AFA",
       "Limbic": "#B8860B", "Cont": "#E69422", "Default": "#CD3E4E"}
GLAB = {"Vis": "VIS", "SomMot": "SMN", "DorsAttn": "DAN", "SalVentAttn": "VAN", "Limbic": "LIM", "Cont": "FPN", "Default": "DMN"}
NETN = R.NET_NAMES
VIEWS = ["L_lateral", "L_medial", "R_lateral", "R_medial"]
VLAB = {"L_lateral": "L lateral", "L_medial": "L medial", "R_lateral": "R lateral", "R_medial": "R medial"}
HC_C, PD_C = "#3C6E9C", "#E08214"   # 统一 MD 配色: HC蓝, PD橙(colorblind安全)

def trim(png, pad=3):
    im = mpimg.imread(png)
    if im.ndim == 3 and im.shape[2] == 4: im = im[..., :3]
    nz = np.any(im < 0.985, axis=2); ys, xs = np.where(nz)
    if len(ys) == 0: return im
    return im[max(ys.min()-pad, 0):ys.max()+pad, max(xs.min()-pad, 0):xs.max()+pad]

def group_means():
    """HC / PD (qc-pass) 的组均对齐梯度 (Nc,10)。"""
    df = load_merged()
    out = {}
    for g in ["HC", "PD"]:
        subs = df[df.group == g]["subject"].tolist()
        acc = []
        for s in subs:
            f = os.path.join(DERIV, s, "func", "gradients_aligned.npy")
            if os.path.exists(f): acc.append(np.load(f))
        out[g] = np.nanmean(np.stack(acc), axis=0)
    return out

def build():
    tmpl = np.load(os.path.join(TPL, "template_gradients.npy")); net = np.load(R.ATLAS_NET_NPY)
    lam = np.load(os.path.join(TPL, "template_lambdas.npy")); ev = lam / lam.sum() * 100
    gm = group_means()
    fig = plt.figure(figsize=(13.8, 9.8), facecolor="white")
    outer = fig.add_gridspec(3, 3, width_ratios=[1.7, 1.05, 1.15], height_ratios=[1, 1, 1],
                             hspace=0.30, wspace=0.22, left=0.045, right=0.985, top=0.88, bottom=0.06)
    fig.text(0.185, 0.905, "Functional connectome gradient", ha="center", fontsize=11, fontweight="bold")
    fig.text(0.605, 0.905, "Global histogram", ha="center", fontsize=11, fontweight="bold")
    fig.text(0.855, 0.905, "System-based histogram", ha="center", fontsize=11, fontweight="bold")

    for gi, nm in enumerate(["G1", "G2", "G3"]):
        d = np.asarray(nib.load(os.path.join(TPL, f"template_{nm}.nii.gz")).dataobj); vv = d[d != 0]
        vmax = float(np.percentile(np.abs(vv), 98))
        # ---- 左: 标题条 + 4表面(每个标方位) + 色标 ----
        sub = GridSpecFromSubplotSpec(3, 4, subplot_spec=outer[gi, 0], height_ratios=[0.20, 1, 0.13], hspace=0.30, wspace=0.03)
        axt = fig.add_subplot(sub[0, :]); axt.axis("off")
        axt.text(0.0, 0.3, "ABC"[gi], fontsize=17, fontweight="bold", color="black", va="bottom", ha="left")
        axt.text(0.07, 0.35, f"Gradient {gi+1}  ({ev[gi]:.1f}% variance)", fontsize=11, fontweight="bold", color="black", va="bottom", ha="left")
        for ci, vw in enumerate(VIEWS):
            ax = fig.add_subplot(sub[1, ci]); ax.imshow(trim(os.path.join(TMP, f"{nm}_{vw}.png"))); ax.axis("off")
            ax.set_title(VLAB[vw], fontsize=8, color="black", pad=1)
        cax = fig.add_subplot(sub[2, 1:3])
        cb = plt.colorbar(ScalarMappable(Normalize(-vmax, vmax), "turbo"), cax=cax, orientation="horizontal")
        cb.set_label("gradient score", fontsize=8, color="black"); cb.ax.tick_params(labelsize=7, color="black")
        cb.set_ticks([-round(vmax), 0, round(vmax)])
        # ---- 中: 全局直方图 PD vs HC ----
        axh = fig.add_subplot(outer[gi, 1])
        hc = gm["HC"][:, gi]; pdv = gm["PD"][:, gi]; hc = hc[np.isfinite(hc)]; pdv = pdv[np.isfinite(pdv)]
        lo, hi = np.percentile(np.concatenate([hc, pdv]), [0.5, 99.5]); bins = np.linspace(lo, hi, 46)
        axh.hist(pdv, bins=bins, color=PD_C, alpha=0.32, density=True, edgecolor="none")
        axh.hist(hc, bins=bins, histtype="step", color=HC_C, lw=1.3, density=True)
        xs = np.linspace(lo, hi, 200)
        axh.plot(xs, stats.gaussian_kde(pdv)(xs), color=PD_C, lw=2.0, label="PD")
        axh.plot(xs, stats.gaussian_kde(hc)(xs), color=HC_C, lw=2.0, label="HC")
        axh.set_xlabel("Gradient score", fontsize=8.5, color="black"); axh.set_ylabel("Density", fontsize=8.5, color="black")
        axh.tick_params(labelsize=7.5); axh.legend(fontsize=8.5, frameon=False, loc="upper right")
        axh.set_title(f"Gradient {gi+1}", fontsize=9.5, loc="left", color="black")
        # ---- 右: 分系统 ridge ----
        axr = fig.add_subplot(outer[gi, 2])
        order = sorted(NETN, key=lambda n: np.nanmean(tmpl[net == (NETN.index(n)+1), gi]))
        xs2 = np.linspace(np.percentile(tmpl[:, gi], 0.5), np.percentile(tmpl[:, gi], 99.5), 200)
        for k, net_nm in enumerate(order):
            xv = tmpl[net == (NETN.index(net_nm)+1), gi]
            dens = stats.gaussian_kde(xv)(xs2); dens = dens / dens.max() * 0.92
            axr.fill_between(xs2, k, k + dens, color=YEO[net_nm], alpha=0.8, lw=0.4, edgecolor="white")
            axr.text(xs2[0], k + 0.45, GLAB[net_nm], fontsize=7.5, ha="right", va="center", color=YEO[net_nm], fontweight="bold")
        axr.set_yticks([]); axr.set_xlabel("Gradient score", fontsize=8.5, color="black"); axr.spines["left"].set_visible(False)
        axr.set_title(f"Gradient {gi+1}", fontsize=9.5, loc="left", color="black"); axr.tick_params(labelsize=7.5)

    fig.suptitle("Figure 1 | Connectome gradient mapping in patients with PD and HC",
                 fontsize=13.5, fontweight="bold", color="black", x=0.5, y=0.955)
    p = os.path.join(OUT, "Figure1.png"); fig.savefig(p, dpi=400, facecolor="white", bbox_inches="tight")
    from PIL import Image
    Image.open(p).convert("RGB").save(os.path.join(TIFFD, "Figure1.tiff"), compression="tiff_lzw", dpi=(400, 400))
    plt.close(fig); print("Figure1 v2 done")

if __name__ == "__main__":
    build()
