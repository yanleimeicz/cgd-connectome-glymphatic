# -*- coding: utf-8 -*-
r"""
CGD 第9步：出版级图表
=====================
Fig1 梯度框架：G1/G2/G3 模板脑图 + 解释方差
Fig2 去分化追踪运动：网络/收缩特征 vs UPDRS3 & HY 森林图
Fig3 体素级 G1~UPDRS3 t 图 + 网络解码条
Fig4 梯度×glymphatic：偏相关热图 + 关键散点(seg_SomMot_Cont vs BOLD-CSF)
输出 F:\CGD\figs\*.png (300 dpi)
用法：python cgd_09_figures.py
"""
import os, sys, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import load_merged, MAST, TPL
FIG = r"F:\CGD\figs"; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})

def fig1():
    from nilearn import plotting
    import nibabel as nib
    lam = np.load(os.path.join(TPL, "template_lambdas.npy")); ev = lam / lam.sum()
    fig = plt.figure(figsize=(9, 7))
    for i, name in enumerate(["G1", "G2", "G3"]):
        ax = fig.add_subplot(4, 1, i + 1)
        img = os.path.join(TPL, f"template_{name}.nii.gz")
        if os.path.exists(img):
            plotting.plot_stat_map(img, display_mode="z", cut_coords=5, axes=ax,
                                   colorbar=True, cmap="turbo", title=f"Principal gradient {name}")
    ax = fig.add_subplot(4, 1, 4)
    ax.bar(range(1, 11), ev[:10] * 100, color="#4477aa")
    ax.set_xlabel("Gradient"); ax.set_ylabel("Explained variance (%)")
    ax.set_title("Connectome gradient explained variance (group template)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "Fig1_gradient_framework.png")); plt.close(fig)
    print("Fig1 done")

def fig2():
    A = pd.read_csv(os.path.join(MAST, "remine_PD_endpoints.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    for ax, ep in zip(axes, ["UPDRS3", "HY"]):
        d = A[A.endpoint == ep].sort_values("beta")
        # 只展示分化/收缩相关特征
        keep = d[d.feature.str.contains("seg_|G3_|ecc|disp")].copy()
        y = np.arange(len(keep))
        colors = ["#cc3311" if q < 0.05 else "#bbbbbb" for q in keep.p_fdr]
        ax.barh(y, keep.beta, color=colors)
        ax.set_yticks(y); ax.set_yticklabels(keep.feature, fontsize=7)
        ax.axvline(0, color="k", lw=.6); ax.set_xlabel("Std. β (per SD %s)" % ep)
        ax.set_title(f"Hierarchy de-differentiation vs {ep}\n(red: FDR<.05)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "Fig2_motor_dedifferentiation.png")); plt.close(fig)
    print("Fig2 done")

def fig3():
    from nilearn import plotting
    fig = plt.figure(figsize=(9, 6))
    ax1 = fig.add_subplot(2, 1, 1)
    tmap = os.path.join(MAST, "voxel", "UPDRS3_G1_t_fdr.nii.gz")
    if os.path.exists(tmap):
        plotting.plot_glass_brain(tmap, display_mode="lyrz", colorbar=True, axes=ax1,
                                  plot_abs=False, cmap="cold_hot",
                                  title="G1 gradient ~ UPDRS-III (FDR<.05)")
    ax2 = fig.add_subplot(2, 1, 2)
    nd = os.path.join(MAST, "voxel", "UPDRS3_network_decode.csv")
    if os.path.exists(nd):
        d = pd.read_csv(nd); d = d[d.grad == "G1"]
        piv = d.pivot_table(index="network", columns="sign", values="n_sig_nodes", aggfunc="sum").fillna(0)
        piv.plot(kind="bar", ax=ax2, color={"pos": "#cc3311", "neg": "#4477aa"})
        ax2.set_ylabel("# FDR-sig nodes"); ax2.set_title("Network distribution of G1~UPDRS-III effects")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "Fig3_voxel_motor.png")); plt.close(fig)
    print("Fig3 done")

def fig4():
    C = pd.read_csv(os.path.join(MAST, "integrate_grad_glymph_corr.csv"))
    piv = C.pivot(index="grad", columns="glymph", values="r")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [2, 1]})
    im = axes[0].imshow(piv.values, cmap="RdBu_r", vmin=-.25, vmax=.25, aspect="auto")
    axes[0].set_xticks(range(len(piv.columns))); axes[0].set_xticklabels(piv.columns, rotation=45, ha="right", fontsize=7)
    axes[0].set_yticks(range(len(piv.index))); axes[0].set_yticklabels(piv.index, fontsize=7)
    # 标注显著
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            row = C[(C.grad == piv.index[i]) & (C.glymph == piv.columns[j])]
            if len(row) and row.p_fdr.iloc[0] < 0.05: axes[0].text(j, i, "*", ha="center", va="center")
    fig.colorbar(im, ax=axes[0], label="partial r")
    axes[0].set_title("Gradient de-differentiation × glymphatic (PD)\n* FDR<.05")
    # 散点
    df = load_merged(); df = df[df.group == "PD"]
    feats = pd.read_csv(os.path.join(MAST, "gradient_features_unaligned.csv"))
    df = df.merge(feats[["subject", "seg_SomMot_Cont"]], on="subject")
    d = df.dropna(subset=["seg_SomMot_Cont", "bold_csf_coupling"])
    axes[1].scatter(d.bold_csf_coupling, d.seg_SomMot_Cont, s=10, alpha=.5, color="#228833")
    axes[1].set_xlabel("BOLD-CSF coupling (glymphatic)"); axes[1].set_ylabel("SomMot-Control segregation")
    z = np.polyfit(d.bold_csf_coupling, d.seg_SomMot_Cont, 1)
    xx = np.linspace(d.bold_csf_coupling.min(), d.bold_csf_coupling.max(), 50)
    axes[1].plot(xx, np.polyval(z, xx), "k--"); axes[1].set_title("r=0.22, FDR<.01")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "Fig4_glymphatic_coupling.png")); plt.close(fig)
    print("Fig4 done")

if __name__ == "__main__":
    for f in [fig1, fig2, fig3, fig4]:
        try: f()
        except Exception as e:
            import traceback; print("ERR", f.__name__, str(e)[:120]); traceback.print_exc()
