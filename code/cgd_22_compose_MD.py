# -*- coding: utf-8 -*-
r"""
CGD 第22步：合并为 4 张 MD 主图 (仿参考文献多面板; 严防字图重叠)
================================================================
数据面板直接画在子轴(无嵌套标题); 表面用 _surf_tmp 分视图 PNG 裁白拼入。
Fig1 梯度框架 | Fig2 去分化×运动 | Fig3 glymphatic耦合+中介 | Fig4 复现+分子+纵向
输出 figs_MD/Figure1-4.png + .tiff
用法: python cgd_22_compose_MD.py
"""
import os, sys, json, numpy as np, pandas as pd
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from scipy import stats
import nibabel as nib
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import load_merged, MAST, TPL
import cgd_06_remine as R
for fam in ["Arial", "DejaVu Sans"]:
    if any(fam in f.name for f in mpl.font_manager.fontManager.ttflist): mpl.rcParams["font.family"] = fam; break
mpl.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7})
FIG = r"F:\CGD\figs"; TMP = os.path.join(FIG, "_surf_tmp"); OUT = r"F:\CGD\figs_MD"; os.makedirs(OUT, exist_ok=True)
TIFFD = r"F:\CGD\figs_tiff"
YEO = {"Vis": "#781286", "SomMot": "#4682B4", "DorsAttn": "#00760E", "SalVentAttn": "#C43AFA",
       "Limbic": "#C9A227", "Cont": "#E69422", "Default": "#CD3E4E"}
GLAB = {"Vis": "VIS", "SomMot": "SMN", "DorsAttn": "DAN", "SalVentAttn": "VAN", "Limbic": "LIM", "Cont": "FPN", "Default": "DMN"}
NETN = R.NET_NAMES

def trim(png, pad=4):
    im = mpimg.imread(png)
    if im.ndim == 3 and im.shape[2] == 4: im = im[..., :3]
    nz = np.any(im < 0.985, axis=2); ys, xs = np.where(nz)
    if len(ys) == 0: return im
    return im[max(ys.min()-pad,0):ys.max()+pad, max(xs.min()-pad,0):xs.max()+pad]

def letter(ax, s, x=-0.02, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom", ha="right")

def surf_row(fig, gs_row, tag, views=("L_lateral", "L_medial", "R_lateral", "R_medial"), titles=True):
    axes = []
    for ci, vw in enumerate(views):
        ax = fig.add_subplot(gs_row[ci]); ax.imshow(trim(os.path.join(TMP, f"{tag}_{vw}.png"))); ax.axis("off")
        if titles: ax.set_title(vw.replace("_", " ").replace("L ", "L ").replace("R ", "R "), fontsize=8, color="black", pad=1)
        axes.append(ax)
    return axes

def cbar(ax, cmap, vmin, vmax, label):
    ax.axis("off"); cax = ax.inset_axes([0.30, 0.22, 0.14, 0.56])
    cb = plt.colorbar(ScalarMappable(Normalize(vmin, vmax), cmap), cax=cax); cb.set_label(label, fontsize=7.5)
    cb.ax.tick_params(labelsize=7)

# =================== FIGURE 1 ===================
def figure1():
    lam = np.load(os.path.join(TPL, "template_lambdas.npy")); ev = lam / lam.sum() * 100
    tmpl = np.load(os.path.join(TPL, "template_gradients.npy")); net = np.load(R.ATLAS_NET_NPY)
    fig = plt.figure(figsize=(13, 11), facecolor="white")
    gs = fig.add_gridspec(4, 5, width_ratios=[1, 1, 1, 1, 0.5], height_ratios=[1, 1, 1, 1.15],
                          hspace=0.30, wspace=0.04, left=0.03, right=0.98, top=0.91, bottom=0.05)
    cmaps = {"G1": "turbo", "G2": "turbo", "G3": "turbo"}
    for gi, nm in enumerate(["G1", "G2", "G3"]):
        d = np.asarray(nib.load(os.path.join(TPL, f"template_{nm}.nii.gz")).dataobj); v = d[d != 0]
        vmax = float(np.percentile(np.abs(v), 98))
        axs = surf_row(fig, [gs[gi, c] for c in range(4)], nm, titles=(gi == 0))
        letter(axs[0], "abc"[gi], x=0.02, y=1.02)
        axs[0].text(-0.04, 0.5, f"Gradient {gi+1}\n{ev[gi]:.1f}% var", transform=axs[0].transAxes,
                    fontsize=10, fontweight="bold", va="center", ha="right", rotation=90)
        cbar(fig.add_subplot(gs[gi, 4]), cmaps[nm], -vmax, vmax, "gradient")
    # d: gradient-space scatter
    axd = fig.add_subplot(gs[3, 0:2])
    for nm in NETN:
        m = net == (NETN.index(nm) + 1)
        axd.scatter(tmpl[m, 0], tmpl[m, 1], s=3, alpha=0.45, c=YEO[nm], label=GLAB[nm], edgecolors="none")
    axd.set_xlabel("Gradient 1 (sensory → transmodal)", fontsize=9); axd.set_ylabel("Gradient 2", fontsize=9)
    axd.legend(markerscale=3, fontsize=7, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), columnspacing=0.8, handletextpad=0.2)
    letter(axd, "d", x=-0.10)
    # e: network ridge histogram of G1
    axe = fig.add_subplot(gs[3, 2:4])
    order = sorted(NETN, key=lambda n: np.nanmean(tmpl[net == (NETN.index(n)+1), 0]))
    for k, nm in enumerate(order):
        x = tmpl[net == (NETN.index(nm)+1), 0]; xs = np.linspace(tmpl[:, 0].min(), tmpl[:, 0].max(), 200)
        dens = stats.gaussian_kde(x)(xs); dens = dens / dens.max() * 0.9
        axe.fill_between(xs, k, k + dens, color=YEO[nm], alpha=0.7, lw=0.4, edgecolor="white")
        axe.text(tmpl[:, 0].min(), k + 0.4, GLAB[nm], fontsize=7.5, ha="right", va="center")
    axe.set_yticks([]); axe.set_xlabel("Gradient 1 score", fontsize=9); axe.spines["left"].set_visible(False)
    letter(axe, "e", x=-0.06)
    # f: scree
    axf = fig.add_subplot(gs[3, 4]); axf.bar(range(1, 11), ev[:10], color="#3b6ea5", width=0.7)
    axf.set_xlabel("Grad", fontsize=8); axf.set_ylabel("% var", fontsize=8); axf.tick_params(labelsize=7)
    letter(axf, "f", x=-0.25)
    fig.suptitle("Figure 1 | Macroscale connectome gradient organization (drug-naïve PD + HC, fsLR surface)",
                 fontsize=13, fontweight="bold", x=0.5, y=0.965)
    _save(fig, "Figure1")

# =================== FIGURE 2 ===================
def figure2():
    fig = plt.figure(figsize=(13, 7.5), facecolor="white")
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1], height_ratios=[1, 1],
                          hspace=0.30, wspace=0.06, left=0.06, right=0.98, top=0.88, bottom=0.09)
    # a forest (spans left column, both rows)
    axa = fig.add_subplot(gs[:, 0])
    A = pd.read_csv(os.path.join(MAST, "remine_PD_endpoints.csv"))
    d = A[A.endpoint == "UPDRS3"]; d = d[d.feature.str.contains("seg_|G3_|ecc")].sort_values("beta")
    y = np.arange(len(d)); col = ["#D9730D" if q < 0.05 else "#C2CBD4" for q in d.p_fdr]
    axa.barh(y, d.beta, color=col); axa.axvline(0, color="k", lw=0.6)
    axa.set_yticks(y); axa.set_yticklabels(d.feature, fontsize=7.5); axa.set_xlabel("Std. β (per SD UPDRS-III)", fontsize=8.5)
    axa.set_title("De-differentiation\nvs motor severity", fontsize=9.5); letter(axa, "a", x=-0.55)
    # b surface t (4 views in 2x2 in middle two columns)
    pos = [(0, 1), (1, 1), (0, 2), (1, 2)]; vws = ["L_lateral", "L_medial", "R_lateral", "R_medial"]
    for (r, c), vw in zip(pos, vws):
        ax = fig.add_subplot(gs[r, c]); ax.imshow(trim(os.path.join(TMP, f"UP_{vw}.png"))); ax.axis("off")
        ax.text(0.5, -0.03, vw.replace("_", " "), transform=ax.transAxes, ha="center", fontsize=7.5, color="black")
        if (r, c) == (0, 1): letter(ax, "b", x=0.0, y=1.04)
    # colorbar for t
    dd = np.asarray(nib.load(os.path.join(MAST, "voxel", "UPDRS3_G1_t_fdr.nii.gz")).dataobj); tt = dd[dd != 0]
    vmax = max(float(np.percentile(np.abs(tt), 99)), 4)
    DIV = LinearSegmentedColormap.from_list("ch", [(0,"#08306b"),(0.18,"#3a7cc0"),(0.4,"#bcd6ee"),(0.5,"#f5f3ee"),(0.6,"#FFE5B4"),(0.8,"#FF6B35"),(1,"#7C0707")])
    # c network decode (right column)
    axc = fig.add_subplot(gs[:, 3])
    nd = pd.read_csv(os.path.join(MAST, "voxel", "UPDRS3_network_decode.csv")); nd = nd[nd.grad == "G1"]
    piv = nd.pivot_table(index="network", columns="sign", values="n_sig_nodes", aggfunc="sum").fillna(0)
    piv = piv.reindex([n for n in NETN if n in piv.index]); yb = np.arange(len(piv))
    if "neg" in piv: axc.barh(yb - 0.2, piv.get("neg", 0), 0.4, color="#3C6E9C", label="neg (visual)")
    if "pos" in piv: axc.barh(yb + 0.2, piv.get("pos", 0), 0.4, color="#E08214", label="pos (assoc.)")
    axc.set_yticks(yb); axc.set_yticklabels([GLAB[n] for n in piv.index], fontsize=8)
    axc.set_xlabel("# FDR-sig nodes", fontsize=8.5)
    axc.legend(fontsize=7.5, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.99),
               handlelength=1.1, handletextpad=0.4, borderaxespad=0.2)
    axc.set_title("Network decoding", fontsize=9.5); letter(axc, "c", x=-0.32)
    # 在 b 区上方加色标(用一个小 inset 在 figure 顶部)
    cax = fig.add_axes([0.42, 0.92, 0.16, 0.018]); cb = plt.colorbar(ScalarMappable(Normalize(-vmax, vmax), DIV), cax=cax, orientation="horizontal")
    cb.set_label("t (G1 ~ UPDRS-III), cluster FWE<0.05", fontsize=7.5); cb.ax.tick_params(labelsize=6.5)
    fig.suptitle("Figure 2 | Hierarchy de-differentiation tracks motor severity in drug-naïve PD",
                 fontsize=13, fontweight="bold", x=0.5, y=0.975)
    _save(fig, "Figure2")

# =================== FIGURE 3 ===================
def figure3():
    fig = plt.figure(figsize=(13.5, 5.4), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 0.95, 1.45], wspace=0.32, left=0.05, right=0.985, top=0.84, bottom=0.14)
    # a heatmap
    axa = fig.add_subplot(gs[0, 0])
    C = pd.read_csv(os.path.join(MAST, "integrate_grad_glymph_corr.csv"))
    piv = C.pivot(index="grad", columns="glymph", values="r")
    im = axa.imshow(piv.values, cmap="RdBu_r", vmin=-.25, vmax=.25, aspect="auto")
    axa.set_xticks(range(len(piv.columns))); axa.set_xticklabels(piv.columns, rotation=40, ha="right", fontsize=7.5)
    axa.set_yticks(range(len(piv.index))); axa.set_yticklabels(piv.index, fontsize=7.5)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            row = C[(C.grad == piv.index[i]) & (C.glymph == piv.columns[j])]
            if len(row) and row.p_fdr.iloc[0] < 0.05: axa.text(j, i, "*", ha="center", va="center", fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=axa, label="partial r", shrink=0.8, pad=0.02)
    axa.set_title("Gradient × glymphatic (PD)", fontsize=9.5); letter(axa, "a", x=-0.18)
    # b scatter
    axb = fig.add_subplot(gs[0, 1])
    df = load_merged(); df = df[df.group == "PD"]
    feats = pd.read_csv(os.path.join(MAST, "gradient_features_unaligned.csv"))
    df = df.merge(feats[["subject", "seg_SomMot_Cont"]], on="subject")
    d = df.dropna(subset=["seg_SomMot_Cont", "bold_csf_coupling"])
    axb.scatter(d.bold_csf_coupling, d.seg_SomMot_Cont, s=11, alpha=0.5, color="#2a9d8f", edgecolors="none")
    z = np.polyfit(d.bold_csf_coupling, d.seg_SomMot_Cont, 1); xx = np.linspace(d.bold_csf_coupling.min(), d.bold_csf_coupling.max(), 50)
    axb.plot(xx, np.polyval(z, xx), color="#264653", lw=1.8)
    axb.set_xlabel("BOLD–CSF coupling", fontsize=8.5); axb.set_ylabel("SMN–FPN segregation", fontsize=8.5)
    axb.set_title("r=0.22, FDR<.01\n(holds | UPDRS-III)", fontsize=9.5); letter(axb, "b", x=-0.20)
    # c mediation diagram (L 形, 大框+安全边距, 不裁切)
    axc = fig.add_subplot(gs[0, 2]); axc.axis("off"); axc.set_xlim(0, 1); axc.set_ylim(0, 1)
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    BLUE, ORANGE, DARK = "#3C6E9C", "#E08214", "#2b3a55"
    BW, BH = 0.40, 0.20
    boxes = [("Glymphatic\ndysfunction", 0.24, 0.78, "#eaf1f8", BLUE),
             ("Hierarchy\nde-differentiation", 0.24, 0.30, "#eef3f8", DARK),
             ("Motor\nseverity", 0.78, 0.54, "#fdf0e3", ORANGE)]
    for txt, x, y, fc, ec in boxes:
        axc.add_patch(FancyBboxPatch((x-BW/2, y-BH/2), BW, BH, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=1.6))
        axc.text(x, y, txt, ha="center", va="center", fontsize=8.5, color="black")
    # 路径 a: 竖箭头(左), 字母在其右侧空白
    axc.add_patch(FancyArrowPatch((0.24, 0.68), (0.24, 0.40), arrowstyle="-|>", mutation_scale=15, lw=1.8, color=DARK))
    axc.text(0.285, 0.54, "a", fontsize=10, style="italic", fontweight="bold", color="black", ha="left", va="center")
    # 路径 b: 斜箭头(去分化→运动), 字母在其下方空白
    axc.add_patch(FancyArrowPatch((0.44, 0.34), (0.58, 0.48), arrowstyle="-|>", mutation_scale=15, lw=1.8, color=DARK))
    axc.text(0.50, 0.335, "b", fontsize=10, style="italic", fontweight="bold", color="black", ha="center", va="top")
    # direct: 虚线(glymph→运动), 字母在其上方空白
    axc.add_patch(FancyArrowPatch((0.44, 0.74), (0.58, 0.60), arrowstyle="-|>", mutation_scale=13, lw=1.2, color="#9aa3af", ls="--"))
    axc.text(0.50, 0.745, "direct", fontsize=7.5, color="#6b7280", ha="center", va="bottom")
    axc.text(0.5, 0.07, "5 significant indirect paths (a×b):\nglymphatic → de-differentiation → UPDRS-III", ha="center", va="center", fontsize=8, color="black")
    axc.set_title("Mediation", fontsize=9.5, color="black"); letter(axc, "c", x=-0.02, y=0.98)
    fig.suptitle("Figure 3 | Hierarchy de-differentiation is coupled to glymphatic dysfunction and mediates the glymphatic–motor link",
                 fontsize=12.5, fontweight="bold", x=0.5, y=0.96)
    _save(fig, "Figure3")

# =================== FIGURE 4 ===================
def figure4():
    fig = plt.figure(figsize=(13, 9), facecolor="white")
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.34, left=0.06, right=0.97, top=0.90, bottom=0.07)
    # a internal split direction-consistency
    axa = fig.add_subplot(gs[0, 0])
    stab = pd.read_csv(os.path.join(MAST, "split_stability_motor.csv")).sort_values("dir_consistent_pct")
    yb = np.arange(len(stab)); axa.barh(yb, stab.dir_consistent_pct, color="#2a9d8f"); axa.axvline(95, ls="--", color="k", lw=0.6)
    axa.set_yticks(yb); axa.set_yticklabels(stab.feature, fontsize=7); axa.set_xlim(0, 102)
    axa.set_xlabel("% of 1000 splits dir-consistent", fontsize=8); axa.set_title("Internal replication", fontsize=9.5); letter(axa, "a", x=-0.08, y=1.05)
    # b external replication β compare
    axb = fig.add_subplot(gs[0, 1])
    disc = pd.read_csv(os.path.join(MAST, "remine_PD_endpoints.csv")); disc = disc[disc.endpoint == "UPDRS3"].set_index("feature")["beta"]
    val = pd.read_csv(os.path.join(MAST, "zheda_validation_PD.csv")).set_index("feature")
    feats = ["seg_Vis_Default", "seg_SomMot_Cont", "seg_mean", "seg_Vis_Cont", "G3_std", "G3_range"]
    yb = np.arange(len(feats)); w = 0.38
    axb.barh(yb + w/2, [disc.get(f, np.nan) for f in feats], w, color="#3C6E9C", label="Discovery (n=301)")
    axb.barh(yb - w/2, [val.loc[f, "beta"] if f in val.index else np.nan for f in feats], w, color="#E08214", label="External (n=61)")
    axb.axvline(0, color="k", lw=0.6); axb.set_yticks(yb); axb.set_yticklabels(feats, fontsize=7)
    axb.set_xlabel("Std. β (UPDRS-III)", fontsize=8)
    axb.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.99),
               handlelength=1.1, handletextpad=0.4, borderaxespad=0.2)
    axb.set_title("External replication", fontsize=9.5); letter(axb, "b", x=-0.08, y=1.05)
    # c external scatter
    axc = fig.add_subplot(gs[0, 2])
    zf = pd.read_csv(os.path.join(MAST, "zheda_features.csv")); cl = pd.read_excel(r"G:\Analysis_ZheDa_20160108\datalist.xlsx").rename(columns={"ANumber": "subject"})
    cl = cl.rename(columns={cl.columns[1]: "grp", "UPDRS-III": "UPDRS3"}); dd = zf.merge(cl[["subject", "grp", "UPDRS3"]], on="subject"); dd = dd[dd.grp == 1].dropna(subset=["seg_Vis_Default", "UPDRS3"])
    axc.scatter(dd.UPDRS3, dd.seg_Vis_Default, s=12, alpha=0.6, color="#E08214", edgecolors="none")
    z = np.polyfit(dd.UPDRS3, dd.seg_Vis_Default, 1); xx = np.linspace(dd.UPDRS3.min(), dd.UPDRS3.max(), 50); axc.plot(xx, np.polyval(z, xx), color="#264653", lw=1.6)
    r, p = stats.pearsonr(dd.UPDRS3, dd.seg_Vis_Default)
    axc.set_xlabel("UPDRS-III (external)", fontsize=8); axc.set_ylabel("Visual–Default seg.", fontsize=8)
    axc.set_title(f"External PD: r={r:.2f}", fontsize=9.5); letter(axc, "c", x=-0.08, y=1.05)
    # d AHBA spin null
    axd = fig.add_subplot(gs[1, 0])
    null = np.load(os.path.join(MAST, "ahba", "spin_null_r2.npy")); spin = pd.read_csv(os.path.join(MAST, "ahba", "pls_spintest.csv")).iloc[0]
    axd.hist(null, bins=40, color="#b0b0b0"); axd.axvline(spin["R2"], color="#c0392b", lw=2)
    axd.set_xlim(float(null.min()) - 0.01, float(spin["R2"]) * 1.14)   # 红线右侧留白, 不贴右框
    axd.annotate("observed", xy=(spin["R2"], axd.get_ylim()[1] * 0.92), xytext=(-3, 0),
                 textcoords="offset points", ha="right", va="top", fontsize=6.5, color="#c0392b")
    axd.set_xlabel("PLS1 R² (spin null)", fontsize=8); axd.set_ylabel("# surrogates", fontsize=8)
    axd.set_title(f"Transcriptomic: R²={spin['R2']:.2f}, spin p={spin['p_spin']:.3f}", fontsize=9); letter(axd, "d", x=-0.08, y=1.05)
    # e GO
    axe = fig.add_subplot(gs[1, 1])
    try:
        go = pd.read_csv(os.path.join(MAST, "ahba", "GO_pos.csv")).sort_values("Adjusted P-value").head(6); yb = np.arange(len(go))
        vals = -np.log10(go["Adjusted P-value"]).values
        axe.barh(yb, vals, color="#e76f51"); axe.set_yticks(yb); axe.set_yticklabels([])
        # GO 名称放进柱内左对齐, 腾空 d/e 之间的间隙, 避免与 d 图红线重叠
        labs = [t.split(" (GO")[0] for t in go["Term"]]
        for i, lab in enumerate(labs):
            axe.text(0.04, yb[i], lab, va="center", ha="left", fontsize=6.2, color="white", fontweight="bold")
        thr = -np.log10(0.05); axe.axvline(thr, ls="--", color="k", lw=0.6)
        axe.set_xlim(0, max(float(vals.max()), thr) * 1.10)
        axe.set_xlabel("−log10 adj.P", fontsize=8); axe.invert_yaxis()
    except Exception: axe.axis("off")
    axe.set_title("GO enrichment (cAMP/PKA)", fontsize=9); letter(axe, "e", x=-0.08, y=1.05)
    # f longitudinal
    axf = fig.add_subplot(gs[1, 2])
    lo = pd.read_csv(os.path.join(MAST, "sfl3_progression_data.csv")).dropna(subset=["seg_Vis_Default", "UPDRS3_rate"])
    axf.scatter(lo.seg_Vis_Default, lo.UPDRS3_rate, s=14, alpha=0.55, color="#B5651D", edgecolors="none")
    z = np.polyfit(lo.seg_Vis_Default, lo.UPDRS3_rate, 1); xx = np.linspace(lo.seg_Vis_Default.min(), lo.seg_Vis_Default.max(), 50); axf.plot(xx, np.polyval(z, xx), color="#264653", lw=1.6)
    r, p = stats.pearsonr(lo.seg_Vis_Default, lo.UPDRS3_rate)
    axf.set_xlabel("Baseline Visual–Default seg.", fontsize=8); axf.set_ylabel("UPDRS-III change/yr", fontsize=8)
    axf.set_title(f"Prediction: r={r:.2f} (n={len(lo)})", fontsize=9); letter(axf, "f", x=-0.08, y=1.05)
    fig.suptitle("Figure 4 | Reproducibility, transcriptomic association, and prognostic value",
                 fontsize=13, fontweight="bold", x=0.5, y=0.955)
    _save(fig, "Figure4")

def _save(fig, name):
    p = os.path.join(OUT, name + ".png"); fig.savefig(p, dpi=400, facecolor="white", bbox_inches="tight")
    from PIL import Image
    Image.open(p).convert("RGB").save(os.path.join(TIFFD, name + ".tiff"), compression="tiff_lzw", dpi=(400, 400))
    plt.close(fig); print(name, "done")

if __name__ == "__main__":
    figure1(); figure2(); figure3(); figure4()
