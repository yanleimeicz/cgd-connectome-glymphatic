# -*- coding: utf-8 -*-
r"""
CGD 第2步：功能连接组梯度 (diffusion map embedding, BrainSpace)
================================================================
复刻 Margulies2016 / Xia2020 / Hong2019：
  clean BOLD(3mm) -> 重采样 4mm GM(固定节点集) -> 体素FC(Pearson)
  -> 每节点 top10% 连接 -> normalized angle 亲和度
  -> diffusion map embedding(alpha=0.5, 10分量) -> Procrustes 对齐组模板
产出：每例 gradients_aligned.npy (Nc×10) + grad_metrics.json；模板/节点存 templates/。

关键设计：所有被试共用【固定节点集 canonical_nodes】=在全部 QC-pass 例中均有有效信号
(std>0)的 GM4mm 体素 -> 每例 FC/梯度矩阵同维、Procrustes 可直接对齐、便于体素级组比较。

阶段：
  nodes                 # 定义固定节点集(交集于 QC-pass 例)
  template [--workers W] # 累积平均亲和度 -> 组模板梯度
  fit [N] [--workers W]  # 逐例梯度 + 对齐 + 指标
  collect                # 汇总 -> master/gradient_metrics.csv
"""
import os, sys, glob, json, argparse, traceback
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

CGD = r"F:\CGD"
DERIV = os.path.join(CGD, "derivatives")
TPL  = os.path.join(CGD, "templates")
MAST = os.path.join(CGD, "master")
LOGS = os.path.join(CGD, "logs")
GM3  = os.path.join(TPL, "gm_mni_3mm.nii.gz")
GM4  = os.path.join(TPL, "gm_mni_4mm.nii.gz")
NODES = os.path.join(TPL, "canonical_nodes.npy")        # bool over GM4 voxels
TPL_GRAD = os.path.join(TPL, "template_gradients.npy")  # (Nc,10)
TPL_LAMB = os.path.join(TPL, "template_lambdas.npy")
QC = os.path.join(MAST, "fmri_qc.csv")
NCOMP = 10
TOPP  = 0.10

def ensure_gm4():
    import nibabel as nib
    from nilearn import image
    if not os.path.exists(GM4):
        gm3 = nib.load(GM3)
        gm4 = image.resample_img(gm3, target_affine=np.eye(3)*4.0, interpolation="nearest",
                                 force_resample=True, copy_header=True)
        nib.Nifti1Image((np.asarray(gm4.dataobj) > 0).astype("uint8"), gm4.affine).to_filename(GM4)
    return nib.load(GM4)

def qc_pass_subs():
    import csv
    subs = []
    with open(QC) as f:
        for r in csv.DictReader(f):
            if r["qc_pass"] == "1": subs.append(r["subject"])
    return sorted(subs)

def all_subs():
    return sorted([d for d in os.listdir(DERIV)
                   if os.path.isfile(os.path.join(DERIV, d, "func", "func_mni3mm_clean.nii.gz"))])

def load_ts_gm4(sub, gm4mask):
    """clean 3mm -> 4mm -> GM4 体素时间序列 (T, Ngm)，节点顺序=gm4mask True 顺序。"""
    import nibabel as nib
    from nilearn import image
    f = os.path.join(DERIV, sub, "func", "func_mni3mm_clean.nii.gz")
    img4 = nib.load(f)
    r4 = image.resample_to_img(img4, GM4, interpolation="linear", force_resample=True, copy_header=True)
    D = np.asarray(r4.dataobj)
    return D[gm4mask].T.astype(np.float32)     # (T, Ngm)

# ---------- nodes ----------
def stage_nodes():
    gm4 = ensure_gm4(); gm4mask = np.asarray(gm4.dataobj) > 0
    subs = qc_pass_subs()
    print(f"[nodes] 交集于 {len(subs)} QC-pass 例 (GM4={gm4mask.sum()})", flush=True)
    valid = np.ones(int(gm4mask.sum()), bool)
    for i, s in enumerate(subs, 1):
        ts = load_ts_gm4(s, gm4mask)
        valid &= (ts.std(0) > 1e-6)
        if i % 50 == 0: print(f"  {i}/{len(subs)} 当前节点={valid.sum()}", flush=True)
    np.save(NODES, valid)
    print(f"[nodes] 固定节点 Nc={valid.sum()} -> {NODES}")

def load_nodes_ts(sub, gm4mask, canon):
    ts = load_ts_gm4(sub, gm4mask)[:, canon]
    # 极少数节点本例可能恒定 -> 加微噪声避免 corrcoef nan
    sd = ts.std(0); bad = sd < 1e-6
    if bad.any():
        rng = np.random.RandomState(0)
        ts[:, bad] += rng.normal(0, 1e-3, size=(ts.shape[0], bad.sum())).astype(np.float32)
    return ts

def affinity(ts):
    from brainspace.gradient.kernels import compute_affinity
    fc = np.corrcoef(ts.T).astype(np.float32)
    np.fill_diagonal(fc, 0)
    N = fc.shape[0]; k = max(1, int(round(N * TOPP)))
    thr = np.partition(fc, N - k, axis=1)[:, N - k][:, None]
    fc[fc < thr] = 0
    return compute_affinity(fc, kernel="normalized_angle", sparsity=0).astype(np.float32)

# ---------- template ----------
def stage_template(workers):
    gm4 = ensure_gm4(); gm4mask = np.asarray(gm4.dataobj) > 0
    canon = np.load(NODES); Nc = int(canon.sum())
    subs = qc_pass_subs()
    print(f"[template] {len(subs)} 例累积平均亲和度 Nc={Nc}", flush=True)
    acc = np.zeros((Nc, Nc), np.float64); cnt = 0
    for i, s in enumerate(subs, 1):
        try:
            ts = load_nodes_ts(s, gm4mask, canon)
            acc += affinity(ts); cnt += 1
            if i % 25 == 0: print(f"  累积 {i}/{len(subs)} used={cnt}", flush=True)
        except Exception as e:
            print("  skip", s, str(e)[:60], flush=True)
    acc /= max(cnt, 1)
    from brainspace.gradient import GradientMaps
    gm = GradientMaps(n_components=NCOMP, approach="dm", kernel=None, random_state=0)
    gm.fit(acc.astype(np.float32))
    np.save(TPL_GRAD, gm.gradients_.astype(np.float32))
    np.save(TPL_LAMB, gm.lambdas_)
    print(f"[template] used={cnt} -> {TPL_GRAD}  lambdas(top3 explvar)="
          f"{(gm.lambdas_[:3]/gm.lambdas_.sum()).round(3)}")

# ---------- fit ----------
def metrics(grad, lam):
    out = {}; ev = lam / np.nansum(lam)
    for g in range(3):
        x = grad[:, g]
        out[f"G{g+1}_explvar"] = float(ev[g])
        out[f"G{g+1}_range"]   = float(np.percentile(x, 97.5) - np.percentile(x, 2.5))
        out[f"G{g+1}_std"]     = float(np.std(x))
    M = grad[:, :3]; cen = M.mean(0)
    out["ecc_mean"]  = float(np.sqrt(((M - cen)**2).sum(1)).mean())
    out["expl3_sum"] = float(ev[:3].sum())
    return out

def _fit_one(sub):
    try:
        import nibabel as nib
        from brainspace.gradient import GradientMaps
        outd = os.path.join(DERIV, sub, "func")
        outf = os.path.join(outd, "gradients_aligned.npy")
        if os.path.exists(outf) and os.path.exists(os.path.join(outd, "grad_metrics.json")):
            return (sub, "SKIP")
        gm4mask = np.asarray(nib.load(GM4).dataobj) > 0
        canon = np.load(NODES); tmpl = np.load(TPL_GRAD)
        ts = load_nodes_ts(sub, gm4mask, canon)
        if ts.shape[0] < 50: return (sub, "SHORT")
        aff = affinity(ts)
        gm = GradientMaps(n_components=NCOMP, approach="dm", kernel=None,
                          alignment="procrustes", random_state=0)
        gm.fit(aff, reference=tmpl)
        grad = gm.aligned_.astype(np.float32)
        np.save(outf, grad)
        m = metrics(grad, gm.lambdas_); m["subject"] = sub
        json.dump(m, open(os.path.join(outd, "grad_metrics.json"), "w"), indent=2)
        return (sub, "OK")
    except Exception as e:
        open(os.path.join(LOGS, f"graderr_{sub}.txt"), "w").write(traceback.format_exc())
        return (sub, "ERR:" + str(e)[:100])

def stage_fit(N, workers):
    subs = all_subs()           # 全部例(含高头动)都算梯度，统计阶段再按 QC 取舍
    if N: subs = subs[:N]
    print(f"[fit] {len(subs)} 例 workers={workers}", flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    ok = err = skip = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(_fit_one, s) for s in subs]), 1):
            s, st = f.result(); ok += st == "OK"; err += st.startswith("ERR"); skip += st == "SKIP"
            if i % 20 == 0 or st.startswith("ERR"):
                print(f"  {i}/{len(subs)} ok={ok} skip={skip} err={err} {s}:{st}", flush=True)
    print(f"[fit完成] ok={ok} skip={skip} err={err}")

def stage_collect():
    import csv
    rows = []
    for d in sorted(os.listdir(DERIV)):
        j = os.path.join(DERIV, d, "func", "grad_metrics.json")
        if os.path.exists(j): rows.append(json.load(open(j)))
    if not rows: print("无指标"); return
    keys = ["subject"] + [k for k in rows[0] if k != "subject"]
    with open(os.path.join(MAST, "gradient_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"[collect] {len(rows)} 例 -> master/gradient_metrics.csv")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["nodes", "template", "fit", "collect"])
    ap.add_argument("n", nargs="?", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.stage == "nodes": stage_nodes()
    elif a.stage == "template": stage_template(a.workers)
    elif a.stage == "fit": stage_fit(a.n if a.n > 0 else 0, a.workers)
    else: stage_collect()

if __name__ == "__main__":
    main()
