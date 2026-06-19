# -*- coding: utf-8 -*-
r"""
CGD 第18步：浙大外部独立队列验证 (G:\Analysis_ZheDa_20160108)
=============================================================
队列：HC(60) / 前驱期PD prodromal(50,未服药) / PD(61,服药)；含 UPDRS-III 等临床。
影像：DPARSF 预处理 FunImgTARWDCF(MNI 3mm, 已回归滤波, 未平滑) -> 直接做体素梯度。
用【与 discovery 同一套】特征(未对齐反射不变量 + Schaefer 网络分化)，对齐到 discovery 组模板。
预指定验证(单侧, 期望负 β = 去分化↔运动重)：de-differentiation × UPDRS-III。
注：不同站点+不同管线(DPARSF) → 复现即证稳健; PD 为服药态(discovery 为未服药)。
用法：python cgd_18_zheda_validation.py features [--workers W] ; 然后 ... assoc
"""
import os, sys, glob, json, argparse, traceback
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import cgd_02_gradient as G2
import cgd_06_remine as R
from cgd_lib import MAST
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

ZD = r"G:\Analysis_ZheDa_20160108"
FUN = os.path.join(ZD, "FunImgTARWDCF")
RP = os.path.join(ZD, "RealignParameter")
OUTF = os.path.join(MAST, "zheda_features.csv")
NETN = R.NET_NAMES

def mean_fd(sub):
    f = glob.glob(os.path.join(RP, sub, "rp_*.txt"))
    if not f: return np.nan
    m = np.loadtxt(f[0])
    if m.ndim != 2 or m.shape[1] < 6: return np.nan
    d = np.abs(np.diff(m[:, :6], axis=0)); d[:, 3:] *= 50.0
    return float(d.sum(1).mean())

def load_ts(funcpath, gm4mask, canon):
    import nibabel as nib
    from nilearn import image
    r4 = image.resample_to_img(nib.load(funcpath), G2.GM4, interpolation="linear",
                               force_resample=True, copy_header=True)
    D = np.asarray(r4.dataobj)
    ts = D[gm4mask].T.astype(np.float32)[:, canon]
    sd = ts.std(0); bad = sd < 1e-6
    if bad.any():
        rng = np.random.RandomState(0); ts[:, bad] += rng.normal(0, 1e-3, (ts.shape[0], bad.sum())).astype(np.float32)
    return ts

def feats_one(sub):
    try:
        import nibabel as nib
        from brainspace.gradient import GradientMaps
        fs = glob.glob(os.path.join(FUN, sub, "*.nii"))
        if not fs: return {"subject": sub, "error": "no func"}
        gm4mask = np.asarray(nib.load(G2.GM4).dataobj) > 0
        canon = np.load(G2.NODES); net = np.load(R.ATLAS_NET_NPY)
        ts = load_ts(fs[0], gm4mask, canon)
        if ts.shape[0] < 50: return {"subject": sub, "error": "short"}
        aff = G2.affinity(ts)
        gm = GradientMaps(n_components=10, approach="dm", kernel=None, random_state=0); gm.fit(aff)
        grad = gm.gradients_.astype(np.float64); lam = gm.lambdas_; ev = lam / lam.sum()
        f = {"subject": sub, "mean_fd": mean_fd(sub)}
        for g in range(3):
            x = grad[:, g]
            f[f"G{g+1}_explvar"] = float(ev[g]); f[f"G{g+1}_range"] = float(np.percentile(x, 97.5) - np.percentile(x, 2.5)); f[f"G{g+1}_std"] = float(np.std(x))
        M = grad[:, :3]; cen = M.mean(0); f["ecc_mean"] = float(np.sqrt(((M - cen) ** 2).sum(1)).mean()); f["expl3_sum"] = float(ev[:3].sum())
        cents = {}
        for i, nm in enumerate(NETN, 1):
            m = net == i
            if m.sum() < 5: continue
            sp = M[m]; c = sp.mean(0); cents[nm] = c; f[f"disp_{nm}"] = float(np.sqrt(((sp - c) ** 2).sum(1)).mean())
        ds = []
        for i in range(len(NETN)):
            for j in range(i + 1, len(NETN)):
                a_, b_ = NETN[i], NETN[j]
                if a_ in cents and b_ in cents:
                    dd = float(np.sqrt(((cents[a_] - cents[b_]) ** 2).sum())); ds.append(dd)
                    if (a_, b_) in [("Vis", "Default"), ("SomMot", "Default"), ("Vis", "Cont"), ("SomMot", "Cont")]:
                        f[f"seg_{a_}_{b_}"] = dd
        f["seg_mean"] = float(np.mean(ds)) if ds else np.nan
        return f
    except Exception as e:
        open(os.path.join(G2.LOGS, f"zderr_{sub}.txt"), "w").write(traceback.format_exc())
        return {"subject": sub, "error": str(e)[:80]}

def stage_features(workers):
    subs = sorted([d for d in os.listdir(FUN) if os.path.isdir(os.path.join(FUN, d))])
    print(f"[zheda features] {len(subs)} 例 workers={workers}", flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(feats_one, s) for s in subs]), 1):
            r = fut.result()
            if r and "error" not in r: rows.append(r)
            if i % 20 == 0: print(f"  {i}/{len(subs)} ok={len(rows)}", flush=True)
    rows.sort(key=lambda r: r["subject"])
    pd.DataFrame(rows).to_csv(OUTF, index=False)
    print(f"[zheda features] {len(rows)} 例 -> {OUTF}")

def stage_assoc():
    import statsmodels.formula.api as smf
    from scipy import stats
    from statsmodels.stats.multitest import multipletests
    feats = pd.read_csv(OUTF)
    cl = pd.read_excel(os.path.join(ZD, "datalist.xlsx")).rename(
        columns={"ANumber": "subject", pd.read_excel(os.path.join(ZD, "datalist.xlsx")).columns[1]: "grp",
                 "UPDRS-III": "UPDRS3", "Age": "age", "Sex": "sex_n", "Education": "edu"})
    df = feats.merge(cl[["subject", "grp", "UPDRS3", "age", "sex_n", "edu", "MoCA"]], on="subject", how="inner")
    # discovery 显著的去分化特征(预指定)
    PRESPEC = ["seg_Vis_Cont", "seg_SomMot_Cont", "seg_Vis_Default", "seg_mean", "G3_std", "G3_range"]
    COV = ["age", "sex_n", "edu", "mean_fd"]
    def z(s): return (s - s.mean()) / s.std()
    results = {}
    for tag, mask in [("PD", df.grp == 1), ("PD+prodromal", df.grp.isin([1, 2]))]:
        d0 = df[mask]
        rows = []
        for f in PRESPEC:
            d = d0.dropna(subset=[f, "UPDRS3"] + COV)
            if len(d) < 25: continue
            d = d.assign(y=z(d[f]), e=z(d["UPDRS3"]))
            r = smf.ols("y ~ e + age + sex_n + edu + mean_fd", data=d).fit()
            p2 = r.pvalues["e"]; b = r.params["e"]
            p1 = p2 / 2 if b < 0 else 1 - p2 / 2     # 单侧(期望负β)
            rows.append(dict(feature=f, beta=round(b, 3), p_twosided=round(p2, 4),
                             p_onesided_neg=round(p1, 4), n=len(d), replicated=int(b < 0 and p1 < 0.05)))
        T = pd.DataFrame(rows)
        T["p_fdr_1s"] = multipletests(T["p_onesided_neg"], method="fdr_bh")[1].round(4)
        T.to_csv(os.path.join(MAST, f"zheda_validation_{tag.replace('+','_')}.csv"), index=False)
        results[tag] = T
        print(f"\n=== 外部验证 [{tag}] (n={d0['UPDRS3'].notna().sum()}, 单侧期望负β) ===")
        print(T.to_string())
        print(f"复现(负向且单侧p<.05): {int(T.replicated.sum())}/{len(T)};  FDR<.05: {int((T.p_fdr_1s<.05).sum())}/{len(T)}")
    # 谱趋势 HC<prodromal<PD on seg_mean (附加)
    g = df.dropna(subset=["seg_mean"])
    for lab, gg in [("HC", 0), ("prodromal", 2), ("PD", 1)]:
        print(f"seg_mean {lab}: {g[g.grp==gg]['seg_mean'].mean():.3f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["features", "assoc"])
    ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    if a.stage == "features": stage_features(a.workers)
    else: stage_assoc()
