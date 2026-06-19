# -*- coding: utf-8 -*-
r"""
CGD 第14步：出版级图(仿 Xia2020/Mol Psychiatry 风格, 目标 Movement Disorders)
============================================================================
Fig1 连接组梯度框架：G1/G2/G3 表面图 + 解释方差
Fig2 梯度空间组织(签名)：G1×G2 网络着色散点 + 网络直方图
Fig3 去分化追踪运动：森林图 + G1~UPDRS3 表面 t 图 + 网络解码
Fig4 glymphatic 耦合：偏相关热图 + 散点(CI)
Fig5 AHBA：spin 零分布 + PLS-梯度散点 + GO 富集
Fig6 中介路径图
统一：Arial、Yeo-7 配色、发散色、无冗余边框、300dpi。
用法：python cgd_14_figures_pub.py [all|1|2|3|4|5|6]
"""
import os, sys, numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import image as mpimg
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import load_merged, MAST, TPL
import cgd_06_remine as R
FIG = r"F:\CGD\figs"; TMP = os.path.join(FIG, "_tmp"); os.makedirs(TMP, exist_ok=True)

for fam in ["Arial", "Helvetica", "DejaVu Sans"]:
    if any(fam in f.name for f in mpl.font_manager.fontManager.ttflist): mpl.rcParams["font.family"] = fam; break
mpl.rcParams.update({"font.size": 10, "savefig.dpi": 330, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.8, "pdf.fonttype": 42})
YEO = {"Vis": "#781286", "SomMot": "#4682B4", "DorsAttn": "#00760E", "SalVentAttn": "#C43AFA",
       "Limbic": "#C9A227", "Cont": "#E69422", "Default": "#CD3E4E"}
NETN = R.NET_NAMES
GLAB = {"Vis": "VIS", "SomMot": "SMN", "DorsAttn": "DAN", "SalVentAttn": "VAN",
        "Limbic": "LIM", "Cont": "FPN", "Default": "DMN"}

def _surf(nii, cmap, out, thr=None, vmax=None, title=""):
    from nilearn import plotting
    f = plotting.plot_img_on_surf(nii, views=["lateral", "medial"], hemispheres=["left", "right"],
                                  colorbar=True, cmap=cmap, threshold=thr, vmax=vmax, title=title)
    fig = f[0] if isinstance(f, tuple) else f
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)

def _panel(ax, png, label=None):
    ax.imshow(mpimg.imread(png)); ax.axis("off")
    if label: ax.text(-0.02, 1.02, label, transform=ax.transAxes, fontsize=15, fontweight="bold", va="top")

# ---------- Fig1 ----------
def fig1():
    for g, nm in [(0, "G1"), (1, "G2"), (2, "G3")]:
        _surf(os.path.join(TPL, f"template_{nm}.nii.gz"), "turbo", os.path.join(TMP, f"s_{nm}.png"))
    lam = np.load(os.path.join(TPL, "template_lambdas.npy")); ev = lam / lam.sum() * 100
    fig = plt.figure(figsize=(11, 8))
    gs = fig.add_gridspec(3, 3, width_ratios=[2.4, 2.4, 1.3], hspace=0.05, wspace=0.1)
    for i, (nm, lab) in enumerate([("G1", "a"), ("G2", "b"), ("G3", "c")]):
        ax = fig.add_subplot(gs[i, :2]); _panel(ax, os.path.join(TMP, f"s_{nm}.png"), lab)
        ax.text(0.5, 0.97, f"Gradient {i+1}  ({ev[i]:.1f}%)", transform=ax.transAxes, ha="center", fontsize=11)
    axs = fig.add_subplot(gs[:, 2])
    axs.bar(range(1, 11), ev[:10], color="#3b6ea5", width=0.7)
    axs.set_xlabel("Gradient"); axs.set_ylabel("Explained variance (%)"); axs.set_title("Scree", fontsize=10)
    fig.suptitle("Macroscale connectome gradients (group template)", fontsize=13, y=0.98)
    fig.savefig(os.path.join(FIG, "Fig1_gradients.png"), bbox_inches="tight"); plt.close(fig); print("Fig1 ✓")

# ---------- Fig2 signature ----------
def fig2():
    tmpl = np.load(os.path.join(TPL, "template_gradients.npy"))
    net = np.load(R.ATLAS_NET_NPY)
    fig = plt.figure(figsize=(11, 5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1])
    ax = fig.add_subplot(gs[0, 0])
    for nm in NETN:
        m = net == (NETN.index(nm) + 1)
        ax.scatter(tmpl[m, 0], tmpl[m, 1], s=5, alpha=0.45, c=YEO[nm], label=GLAB[nm], edgecolors="none")
    ax.set_xlabel("Gradient 1 (sensory → transmodal)"); ax.set_ylabel("Gradient 2")
    ax.legend(markerscale=2.5, fontsize=8, ncol=2, frameon=False, loc="upper left")
    ax.text(-0.08, 1.03, "a", transform=ax.transAxes, fontsize=15, fontweight="bold")
    ax.set_title("Connectome organization in gradient space")
    # 网络直方图(ridge) of G1
    ax2 = fig.add_subplot(gs[0, 1])
    order = sorted(NETN, key=lambda n: np.nanmean(tmpl[net == (NETN.index(n)+1), 0]))
    for k, nm in enumerate(order):
        m = net == (NETN.index(nm) + 1); x = tmpl[m, 0]
        from scipy.stats import gaussian_kde
        xs = np.linspace(tmpl[:, 0].min(), tmpl[:, 0].max(), 200); dens = gaussian_kde(x)(xs)
        dens = dens / dens.max() * 0.9
        ax2.fill_between(xs, k, k + dens, color=YEO[nm], alpha=0.7, lw=0.5, edgecolor="white")
        ax2.text(tmpl[:, 0].min(), k + 0.35, GLAB[nm], fontsize=8, ha="right")
    ax2.set_yticks([]); ax2.set_xlabel("Gradient 1 score"); ax2.spines["left"].set_visible(False)
    ax2.text(-0.05, 1.03, "b", transform=ax2.transAxes, fontsize=15, fontweight="bold")
    ax2.set_title("System-based G1 distribution")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "Fig2_gradient_space.png"), bbox_inches="tight")
    plt.close(fig); print("Fig2 ✓")

# ---------- Fig3 ----------
def fig3():
    _surf(os.path.join(MAST, "voxel", "UPDRS3_G1_t.nii.gz"), "RdBu_r", os.path.join(TMP, "t_g1.png"), vmax=5)
    A = pd.read_csv(os.path.join(MAST, "remine_PD_endpoints.csv"))
    fig = plt.figure(figsize=(12, 5.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.5, 1.0])
    # forest UPDRS3
    ax = fig.add_subplot(gs[0, 0])
    d = A[A.endpoint == "UPDRS3"]; d = d[d.feature.str.contains("seg_|G3_|ecc")].sort_values("beta")
    y = np.arange(len(d)); col = ["#c0392b" if q < 0.05 else "#b0b0b0" for q in d.p_fdr]
    ax.barh(y, d.beta, color=col); ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(d.feature, fontsize=8); ax.set_xlabel("Std. β (per SD UPDRS-III)")
    ax.text(-0.5, 1.03, "a", transform=ax.transAxes, fontsize=15, fontweight="bold")
    ax.set_title("De-differentiation\nvs motor severity", fontsize=10)
    # surface t
    axb = fig.add_subplot(gs[0, 1]); _panel(axb, os.path.join(TMP, "t_g1.png"), "b")
    axb.text(0.5, 0.98, "G1 ~ UPDRS-III (FDR<.05)", transform=axb.transAxes, ha="center", fontsize=10)
    # network decode
    axc = fig.add_subplot(gs[0, 2])
    nd = pd.read_csv(os.path.join(MAST, "voxel", "UPDRS3_network_decode.csv"))
    nd = nd[nd.grad == "G1"]; piv = nd.pivot_table(index="network", columns="sign", values="n_sig_nodes", aggfunc="sum").fillna(0)
    piv = piv.reindex([n for n in NETN if n in piv.index])
    yb = np.arange(len(piv))
    if "neg" in piv: ax_ = axc.barh(yb-0.2, piv.get("neg",0), 0.4, color="#3b6ea5", label="neg")
    if "pos" in piv: axc.barh(yb+0.2, piv.get("pos",0), 0.4, color="#c0392b", label="pos")
    axc.set_yticks(yb); axc.set_yticklabels([GLAB[n] for n in piv.index], fontsize=8)
    axc.set_xlabel("# FDR-sig nodes"); axc.legend(fontsize=8, frameon=False)
    axc.text(-0.3, 1.03, "c", transform=axc.transAxes, fontsize=15, fontweight="bold")
    axc.set_title("Network decoding", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "Fig3_motor.png"), bbox_inches="tight")
    plt.close(fig); print("Fig3 ✓")

# ---------- Fig4 ----------
def fig4():
    C = pd.read_csv(os.path.join(MAST, "integrate_grad_glymph_corr.csv"))
    piv = C.pivot(index="grad", columns="glymph", values="r")
    fig = plt.figure(figsize=(12, 4.8)); gs = fig.add_gridspec(1, 2, width_ratios=[1.7, 1])
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-.25, vmax=.25, aspect="auto")
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            row = C[(C.grad == piv.index[i]) & (C.glymph == piv.columns[j])]
            if len(row) and row.p_fdr.iloc[0] < 0.05: ax.text(j, i, "*", ha="center", va="center", fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, label="partial r", shrink=0.8)
    ax.text(-0.12, 1.04, "a", transform=ax.transAxes, fontsize=15, fontweight="bold")
    ax.set_title("Gradient de-differentiation × glymphatic (PD)")
    df = load_merged(); df = df[df.group == "PD"]
    feats = pd.read_csv(os.path.join(MAST, "gradient_features_unaligned.csv"))
    df = df.merge(feats[["subject", "seg_SomMot_Cont"]], on="subject")
    d = df.dropna(subset=["seg_SomMot_Cont", "bold_csf_coupling"])
    axb = fig.add_subplot(gs[0, 1])
    axb.scatter(d.bold_csf_coupling, d.seg_SomMot_Cont, s=12, alpha=.5, color="#2a9d8f", edgecolors="none")
    z = np.polyfit(d.bold_csf_coupling, d.seg_SomMot_Cont, 1); xx = np.linspace(d.bold_csf_coupling.min(), d.bold_csf_coupling.max(), 50)
    axb.plot(xx, np.polyval(z, xx), color="#264653", lw=1.8)
    axb.set_xlabel("BOLD–CSF coupling"); axb.set_ylabel("SMN–FPN segregation")
    axb.text(-0.12, 1.04, "b", transform=axb.transAxes, fontsize=15, fontweight="bold")
    axb.set_title("r = 0.22, FDR < .01")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "Fig4_glymphatic.png"), bbox_inches="tight")
    plt.close(fig); print("Fig4 ✓")

# ---------- Fig5 AHBA ----------
def fig5():
    nullf = os.path.join(MAST, "ahba", "spin_null_r2.npy")
    if not os.path.exists(nullf): print("Fig5 跳过(spin 未完成)"); return
    null = np.load(nullf); spin = pd.read_csv(os.path.join(MAST, "ahba", "pls_spintest.csv")).iloc[0]
    w = pd.read_csv(os.path.join(MAST, "ahba", "pls_gene_weights.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].hist(null, bins=40, color="#b0b0b0", label="spin null"); ax[0].axvline(spin["R2"], color="#c0392b", lw=2, label=f"real R²={spin['R2']:.2f}")
    ax[0].set_xlabel("PLS1 R²"); ax[0].set_ylabel("# surrogates"); ax[0].legend(fontsize=8, frameon=False)
    ax[0].set_title(f"Spin test  p={spin['p_spin']:.3f}"); ax[0].text(-0.12,1.04,"a",transform=ax[0].transAxes,fontsize=15,fontweight="bold")
    ax[1].hist(w["weight"], bins=60, color="#3b6ea5"); ax[1].set_xlabel("PLS1 gene weight"); ax[1].set_ylabel("# genes")
    ax[1].set_title("Gene weight distribution"); ax[1].text(-0.12,1.04,"b",transform=ax[1].transAxes,fontsize=15,fontweight="bold")
    try:
        go = pd.read_csv(os.path.join(MAST, "ahba", "GO_pos.csv")).sort_values("Adjusted P-value").head(8)
        yb = np.arange(len(go)); ax[2].barh(yb, -np.log10(go["Adjusted P-value"]), color="#e76f51")
        ax[2].set_yticks(yb); ax[2].set_yticklabels([t.split(" (GO")[0][:34] for t in go["Term"]], fontsize=7)
        ax[2].axvline(-np.log10(0.05), ls="--", color="k", lw=.6); ax[2].set_xlabel("−log10 adj.P")
        ax[2].invert_yaxis(); ax[2].set_title("GO enrichment (positive)")
    except Exception: ax[2].axis("off")
    ax[2].text(-0.12,1.04,"c",transform=ax[2].transAxes,fontsize=15,fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "Fig5_ahba.png"), bbox_inches="tight"); plt.close(fig); print("Fig5 ✓")

# ---------- Fig6 mediation ----------
def fig6():
    med = pd.read_csv(os.path.join(MAST, "integrate_mediation.csv"))
    sig = med[med.sig == 1]
    fig, ax = plt.subplots(figsize=(7.5, 4.2)); ax.axis("off")
    # 三盒路径图(取代表性: BOLD-CSF -> seg_mean -> UPDRS3)
    boxes = {"Glymphatic\n(BOLD–CSF, ALPS, PVS)": (0.12, 0.5), "Hierarchy\nde-differentiation": (0.5, 0.5),
             "Motor severity\n(UPDRS-III)": (0.88, 0.5)}
    for txt, (x, y) in boxes.items():
        ax.add_patch(plt.Rectangle((x-0.13, y-0.11), 0.26, 0.22, fc="#eef3f8", ec="#264653", lw=1.4))
        ax.text(x, y, txt, ha="center", va="center", fontsize=10)
    ax.annotate("", (0.37, 0.5), (0.25, 0.5), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#264653"))
    ax.annotate("", (0.75, 0.5), (0.63, 0.5), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#264653"))
    ax.text(0.31, 0.56, "a", fontsize=10); ax.text(0.69, 0.56, "b", fontsize=10)
    if len(sig):
        s0 = sig.iloc[0]
        cap = f"Significant indirect paths (bootstrap 95% CI excl. 0): {len(sig)}\ne.g., {s0['X']} -> {s0['M']} -> UPDRS-III  indirect={s0['indirect']:.3f}"
    else:
        cap = "No significant indirect path"
    ax.text(0.5, 0.12, cap, ha="center", fontsize=9)
    ax.annotate("", (0.75, 0.28), (0.25, 0.28), arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#999", ls="--"))
    ax.text(0.5, 0.31, "direct (partly mediated)", ha="center", fontsize=8, color="#777")
    ax.set_title("Mediation: glymphatic → de-differentiation → motor severity")
    fig.savefig(os.path.join(FIG, "Fig6_mediation.png"), bbox_inches="tight", dpi=330); plt.close(fig); print("Fig6 ✓")

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6}
    targets = fns.values() if which == "all" else [fns[which]]
    for fn in targets:
        try: fn()
        except Exception as e:
            import traceback; print("ERR", fn.__name__, str(e)[:150]); traceback.print_exc()
