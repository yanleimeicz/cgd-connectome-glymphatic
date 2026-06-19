# -*- coding: utf-8 -*-
r"""
CGD 第15步：内部 discovery/replication 拆分验证
================================================
PD 队列随机 50/50 拆分，验证两条主线的可复现性：
 (1) 梯度去分化 ~ 运动严重度(UPDRS3)
 (2) 梯度去分化 × glymphatic(BOLD-CSF) 偏相关
方法：
 A. 单次固定拆分(seed=0)：discovery 半 vs replication 半的 β/p；跨特征 β 相关。
 B. 1000 次随机拆分稳定性：跨半 β 相关分布；每特征"方向一致率""复现显著率"。
产出 master/split_*.csv + figs/Fig7_split_validation.png
用法：python cgd_15_split_validation.py
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from cgd_lib import load_merged, MAST
import statsmodels.formula.api as smf
from scipy import stats
import matplotlib as mpl; mpl.use("Agg")
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
import matplotlib.pyplot as plt
for fam in ["Arial", "DejaVu Sans"]:
    if any(fam in f.name for f in mpl.font_manager.fontManager.ttflist): mpl.rcParams["font.family"] = fam; break
mpl.rcParams.update({"font.size": 10, "savefig.dpi": 330, "axes.spines.top": False, "axes.spines.right": False})

FEATS = ["seg_mean", "seg_Vis_Cont", "seg_SomMot_Cont", "seg_Vis_Default", "seg_SomMot_Default",
         "G3_std", "G3_range", "ecc_mean"]
COV = ["age", "sex_n", "edu", "mean_fd"]

def z(s): return (s - s.mean()) / s.std()

def build():
    feats = pd.read_csv(os.path.join(MAST, "gradient_features_unaligned.csv"))
    base = load_merged()
    cols = ["subject", "group", "UPDRS3", "bold_csf_coupling"] + COV
    df = feats.merge(base[cols], on="subject", how="inner")
    return df[df.group == "PD"].dropna(subset=["UPDRS3"] + COV).reset_index(drop=True)

def beta_motor(d, feat):
    dd = d.dropna(subset=[feat, "UPDRS3"] + COV)
    if len(dd) < 25: return np.nan, np.nan, len(dd)
    dd = dd.assign(y=z(dd[feat]), e=z(dd["UPDRS3"]))
    r = smf.ols("y ~ e + age + sex_n + edu + mean_fd", data=dd).fit()
    return r.params["e"], r.pvalues["e"], len(dd)

def pcorr_glymph(d, feat="seg_SomMot_Cont", g="bold_csf_coupling"):
    dd = d.dropna(subset=[feat, g] + COV)
    if len(dd) < 25: return np.nan, np.nan, len(dd)
    rx = smf.ols(f"{feat} ~ " + " + ".join(COV), data=dd).fit().resid
    ry = smf.ols(f"{g} ~ " + " + ".join(COV), data=dd).fit().resid
    r, p = stats.pearsonr(rx, ry); return r, p, len(dd)

def split(df, seed):
    idx = np.random.RandomState(seed).permutation(len(df)); h = len(df) // 2
    return df.iloc[idx[:h]], df.iloc[idx[h:]]

def single_split(df):
    disc, rep = split(df, 0)
    rows = []
    for f in FEATS:
        bd, pd_, nd = beta_motor(disc, f); br, pr, nr = beta_motor(rep, f)
        rows.append(dict(feature=f, beta_disc=round(bd, 3), p_disc=round(pd_, 4),
                         beta_rep=round(br, 3), p_rep=round(pr, 4),
                         dir_consistent=int(np.sign(bd) == np.sign(br)),
                         rep_sig=int((pd_ < 0.05) and (pr < 0.05) and (np.sign(bd) == np.sign(br)))))
    T = pd.DataFrame(rows)
    rho = stats.pearsonr(T.beta_disc, T.beta_rep)
    # glymph 单次
    gd = pcorr_glymph(disc); gr = pcorr_glymph(rep)
    T.to_csv(os.path.join(MAST, "split_single_motor.csv"), index=False)
    print(f"[单次拆分 seed=0] n_disc={len(disc)} n_rep={len(rep)}")
    print(T.to_string())
    print(f"跨特征 β 相关(disc vs rep): r={rho[0]:.3f}, p={rho[1]:.4f}")
    print(f"glymph 耦合 seg_SomMot_Cont×BOLD-CSF: disc r={gd[0]:.3f}(p={gd[1]:.3f}) | rep r={gr[0]:.3f}(p={gr[1]:.3f})")
    return T, rho

def multi_split(df, n=1000):
    cross_rho = []; feat_dir = {f: 0 for f in FEATS}; feat_repsig = {f: 0 for f in FEATS}
    gly_dir = 0; gly_repsig = 0; bd_all = {f: [] for f in FEATS}
    for s in range(n):
        disc, rep = split(df, s)
        bds, brs = [], []
        for f in FEATS:
            bd, pd_, _ = beta_motor(disc, f); br, pr, _ = beta_motor(rep, f)
            bds.append(bd); brs.append(br); bd_all[f].append(bd)
            if np.sign(bd) == np.sign(br): feat_dir[f] += 1
            if (pd_ < 0.05) and (pr < 0.05) and np.sign(bd) == np.sign(br): feat_repsig[f] += 1
        cross_rho.append(stats.pearsonr(bds, brs)[0])
        gd = pcorr_glymph(disc); gr = pcorr_glymph(rep)
        if np.sign(gd[0]) == np.sign(gr[0]): gly_dir += 1
        if (gd[1] < 0.05) and (gr[1] < 0.05) and np.sign(gd[0]) == np.sign(gr[0]): gly_repsig += 1
    cross_rho = np.array(cross_rho)
    stab = pd.DataFrame([dict(feature=f, mean_beta=round(np.mean(bd_all[f]), 3),
                              dir_consistent_pct=round(100 * feat_dir[f] / n, 1),
                              both_sig_pct=round(100 * feat_repsig[f] / n, 1)) for f in FEATS])
    stab.to_csv(os.path.join(MAST, "split_stability_motor.csv"), index=False)
    summ = dict(n_splits=n, crosshalf_beta_r_median=round(float(np.median(cross_rho)), 3),
                crosshalf_beta_r_p2_5=round(float(np.percentile(cross_rho, 2.5)), 3),
                crosshalf_beta_r_p97_5=round(float(np.percentile(cross_rho, 97.5)), 3),
                glymph_dir_consistent_pct=round(100 * gly_dir / n, 1),
                glymph_both_sig_pct=round(100 * gly_repsig / n, 1))
    pd.DataFrame([summ]).to_csv(os.path.join(MAST, "split_stability_summary.csv"), index=False)
    print("\n[1000 次拆分稳定性]")
    print(stab.to_string())
    print("跨半 β 相关 中位数 %.3f [95%%: %.3f, %.3f]" % (summ["crosshalf_beta_r_median"],
          summ["crosshalf_beta_r_p2_5"], summ["crosshalf_beta_r_p97_5"]))
    print("glymph 耦合 方向一致率 %.1f%%  两半均显著率 %.1f%%" % (summ["glymph_dir_consistent_pct"], summ["glymph_both_sig_pct"]))
    return stab, cross_rho, summ

def figure(T, stab, summ):
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    # a 单次 disc vs rep β(示例): 所有特征同象限+方向一致
    ax[0].axhline(0, color="#ccc", lw=.6); ax[0].axvline(0, color="#ccc", lw=.6)
    ax[0].scatter(T.beta_disc, T.beta_rep, s=50, color="#c0392b", zorder=3)
    lim = [min(T.beta_disc.min(), T.beta_rep.min()) - .05, 0.05]
    ax[0].plot(lim, lim, "--", color="#264653", lw=1)
    ax[0].set_xlabel("β discovery half"); ax[0].set_ylabel("β replication half")
    ax[0].set_title("Single split (illustrative)\nall features direction-consistent")
    ax[0].text(-0.12, 1.04, "a", transform=ax[0].transAxes, fontsize=15, fontweight="bold")
    # b per-feature 方向一致率(1000)
    s = stab.sort_values("dir_consistent_pct"); y = np.arange(len(s))
    ax[1].barh(y, s.dir_consistent_pct, color="#2a9d8f"); ax[1].axvline(95, ls="--", color="k", lw=.6)
    ax[1].set_yticks(y); ax[1].set_yticklabels(s.feature, fontsize=8)
    ax[1].set_xlabel("% of 1000 splits direction-consistent"); ax[1].set_xlim(0, 102)
    ax[1].set_title("Direction reproducibility")
    ax[1].text(-0.3, 1.04, "b", transform=ax[1].transAxes, fontsize=15, fontweight="bold")
    # c 两半均显著率(1000) + glymph 耦合
    s2 = stab.sort_values("both_sig_pct"); y2 = np.arange(len(s2))
    ax[2].barh(y2, s2.both_sig_pct, color="#3b6ea5", label="motor de-diff.")
    ax[2].barh([len(s2) + 0.6], [summ["glymph_both_sig_pct"]], color="#e76f51", label="glymph coupling")
    ax[2].set_yticks(list(y2) + [len(s2) + 0.6]); ax[2].set_yticklabels(list(s2.feature) + ["seg_SomMot_Cont×BOLD-CSF"], fontsize=8)
    ax[2].set_xlabel("% of 1000 splits sig. in BOTH halves"); ax[2].legend(fontsize=8, frameon=False, loc="lower right")
    ax[2].set_title("Both-halves significance")
    ax[2].text(-0.45, 1.04, "c", transform=ax[2].transAxes, fontsize=15, fontweight="bold")
    fig.tight_layout(); fig.savefig(r"F:\CGD\figs\Fig7_split_validation.png", bbox_inches="tight"); plt.close(fig)
    print("Fig7 done")

if __name__ == "__main__":
    df = build()
    print(f"PD n={len(df)}")
    T, _ = single_split(df)
    stab, cross_rho, summ = multi_split(df, 1000)
    figure(T, stab, summ)
