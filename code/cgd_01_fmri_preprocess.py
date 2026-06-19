# -*- coding: utf-8 -*-
r"""
CGD 课题 第1步：静息态 fMRI 预处理 -> MNI 3mm 去噪时间序列
============================================================
目的：为"功能连接组梯度(diffusion map embedding)"准备干净的体素级 BOLD。
引擎：antspyx (配准/运动校正/分割) + nilearn (去混杂/带通) + scipy。
数据：只读 F:\PVS；所有产出写到 F:\CGD\derivatives。

每例流程（个体 func 已是在线 moco 的原始 4D）：
  1. 载入 4D func，丢前 DROP 帧
  2. ants.motion_correction 重估刚体运动 -> 6 参数 + FD（用于混杂回归与 scrubbing/QC）
  3. 取 mean func，刚体配准 mean func -> T1_brain（func->T1）
  4. SyN 配准 T1_brain -> MNI 模板（T1->MNI）；Atropos 3 类分割 T1 得 WM/CSF
  5. 复合变换把 4D func 重采样到 MNI 3mm
  6. 在 MNI 空间提取 WM/CSF 平均信号 + Friston-24 运动 + 线性/二次趋势 = 混杂
  7. nilearn signal.clean: 去混杂 + 带通 0.01-0.08Hz + 标准化
  8. scrubbing：FD>0.5mm 帧（及相邻）线性插值
  9. 保存 derivatives/sub-XXX/func/func_mni3mm_clean.nii.gz + confounds + QC

用法（用 venv_gpu 的 python 跑）：
  F:\PVS\venv_gpu\Scripts\python.exe cgd_01_fmri_preprocess.py prep        # 准备 MNI3mm 模板+GM掩膜
  ...                                              test sub-HC0001          # 单例调试
  ...                                              run [N] --workers 8       # 批量(0/省略=全部)
"""
import os, sys, glob, json, argparse, traceback
os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

PVS   = r"F:\PVS"
NIFTI = os.environ.get("CGD_NIFTI", os.path.join(PVS, "nifti"))
PVS_DERIV = os.environ.get("CGD_T1DERIV", os.path.join(PVS, "derivatives"))
CGD   = r"F:\CGD"
DERIV = os.environ.get("CGD_OUTDERIV", os.path.join(CGD, "derivatives"))
TPL   = os.path.join(CGD, "templates")
LOGS  = os.path.join(CGD, "logs")
for d in (DERIV, TPL, LOGS): os.makedirs(d, exist_ok=True)

MNI3   = os.path.join(TPL, "mni152_3mm.nii.gz")        # func 标准空间
GM3    = os.path.join(TPL, "gm_mni_3mm.nii.gz")        # 灰质掩膜(去混杂/梯度共用)
DROP   = 5
FD_THR = 0.5

# ---------------------------------------------------------------- prep
def prep():
    """准备 3mm MNI 模板 + GM 掩膜（梯度分析在 4mm，预处理在 3mm）。"""
    from nilearn import datasets, image
    import nibabel as nib
    print("[prep] 载入 ICBM152-2009 组织概率图...")
    icbm = datasets.fetch_icbm152_2009()
    mni2 = datasets.load_mni152_template(resolution=2)
    # 3mm 网格模板
    mni3 = image.resample_img(mni2, target_affine=np.eye(3)*3.0, interpolation="continuous",
                              force_resample=True, copy_header=True)
    mni3.to_filename(MNI3)
    gm = nib.load(icbm["gm"])
    gm3 = image.resample_to_img(gm, mni3, interpolation="continuous", force_resample=True, copy_header=True)
    gmmask = image.math_img("img>0.25", img=gm3)
    gmmask.to_filename(GM3)
    print(f"[prep] 写出 {MNI3} 形状={mni3.shape}; GM体素={int(np.asarray(gmmask.dataobj).sum())} -> {GM3}")

# ---------------------------------------------------------------- helpers
def pick_func(sub):
    fd = os.path.join(NIFTI, sub, "func")
    nii = glob.glob(os.path.join(fd, "*.nii.gz"))
    # 排除扩散/DWI，优先 bold/rest 命名
    nii = [f for f in nii if not any(k in os.path.basename(f).lower() for k in ("diff", "dwi", "mddw", "dti"))]
    bold = [f for f in nii if any(k in os.path.basename(f).lower() for k in ("bold", "rest", "rsfmri", "fmri"))]
    pool = bold or nii
    return max(pool, key=os.path.getsize) if pool else None

def get_tr(path):
    j = path.replace(".nii.gz", ".json")
    try:
        with open(j) as f: return float(json.load(f).get("RepetitionTime", 2.0))
    except Exception: return 2.0

def _euler_from_R(R):
    sy = np.sqrt(R[2, 1]**2 + R[2, 2]**2)
    return np.array([np.arctan2(R[2, 1], R[2, 2]),
                     np.arctan2(-R[2, 0], sy),
                     np.arctan2(R[1, 0], R[0, 0])])

def read_motion6(mp):
    """mc['motion_parameters'] (list of [GenericAffine.mat]) -> (T,6) [3平移, 3欧拉角]."""
    import ants
    rows = []
    for el in mp:
        path = el[-1] if isinstance(el, (list, tuple)) else el
        p = np.asarray(ants.read_transform(path).parameters)
        R = p[:9].reshape(3, 3); t = p[9:12]
        rows.append(np.concatenate([t, _euler_from_R(R)]))
    return np.asarray(rows)

def friston24(motion):
    m = motion.copy()
    dm = np.vstack([np.zeros((1, m.shape[1])), np.diff(m, axis=0)])
    return np.hstack([m, dm, m**2, dm**2])

# ---------------------------------------------------------------- core
def process(sub, verbose=False):
    import ants, nibabel as nib
    from nilearn import signal as nsignal
    fpath = pick_func(sub)
    if not fpath: return (sub, "NO_FUNC")
    ad = os.path.join(PVS_DERIV, sub, "anat")
    t1b = os.path.join(ad, "T1_brain.nii.gz")
    if not os.path.exists(t1b): return (sub, "NO_T1BRAIN")
    out_dir = os.path.join(DERIV, sub, "func"); os.makedirs(out_dir, exist_ok=True)
    out_clean = os.path.join(out_dir, "func_mni3mm_clean.nii.gz")
    if os.path.exists(out_clean): return (sub, "SKIP")
    try:
        tr = get_tr(fpath)
        img4 = ants.image_read(fpath)
        arr = img4.numpy()
        if arr.ndim != 4 or arr.shape[3] < 50: return (sub, "BAD_FUNC")
        norig = arr.shape[3]
        # 丢前 DROP 帧
        img4 = ants.from_numpy(arr[..., DROP:], origin=img4.origin, spacing=img4.spacing,
                               direction=img4.direction, has_components=False)
        # 1) 运动校正(重估，拿参数+FD)
        mc = ants.motion_correction(img4, type_of_transform="Rigid", verbose=False)
        moco = mc["motion_corrected"]
        motion = read_motion6(mc["motion_parameters"])    # (T,6)
        fd = np.asarray(mc["FD"], dtype=float); fd[0] = 0.0
        meanfd = float(np.mean(fd))
        # 2) mean func -> T1_brain (刚体)
        meanf = ants.get_average_of_timeseries(moco)
        t1img = ants.image_read(t1b)
        f2t1 = ants.registration(fixed=t1img, moving=meanf, type_of_transform="Rigid")
        # 3) T1 -> MNI3 (SyN quick)
        mni = ants.image_read(MNI3)
        t2mni = ants.registration(fixed=mni, moving=t1img, type_of_transform="SyNRA")
        comp = t2mni["fwdtransforms"] + f2t1["fwdtransforms"]   # MNI<-T1<-func
        # 4) 4D func -> MNI3
        moco_mni = ants.apply_transforms(fixed=mni, moving=moco, transformlist=comp,
                                         imagetype=3, interpolator="linear")
        # 5) 组织分割(T1) -> WM/CSF 信号(warp到MNI3)
        seg = ants.atropos(a=t1img, m="[0.2,1x1x1]", c="[3,0]",
                           i="kmeans[3]", x=ants.get_mask(t1img))
        probs = seg["probabilityimages"]   # 1=CSF,2=GM,3=WM (按强度升序)
        wm_t1, csf_t1 = probs[2], probs[0]
        wm_mni  = ants.apply_transforms(fixed=mni, moving=wm_t1,  transformlist=t2mni["fwdtransforms"])
        csf_mni = ants.apply_transforms(fixed=mni, moving=csf_t1, transformlist=t2mni["fwdtransforms"])
        D = moco_mni.numpy()                     # (X,Y,Z,T)
        wm_m  = wm_mni.numpy()  > 0.8
        csf_m = csf_mni.numpy() > 0.8
        def avgsig(m):
            return D[m].mean(0) if m.sum() >= 10 else np.zeros(D.shape[3])
        wm_ts, csf_ts = avgsig(wm_m), avgsig(csf_m)
        # 6) 混杂矩阵: Friston24 + WM + CSF
        conf = np.hstack([friston24(motion), wm_ts[:, None], csf_ts[:, None]])
        # 7) 在 GM 掩膜内 clean
        gm = nib.load(GM3); gmask = np.asarray(gm.dataobj) > 0
        Y = D[gmask].T                            # (T, nvox)
        Yc = nsignal.clean(Y, detrend=True, standardize="zscore_sample",
                           confounds=conf, t_r=tr, low_pass=0.08, high_pass=0.01)
        # 8) scrubbing: FD>thr 帧 + 相邻 线性插值
        bad = fd > FD_THR
        bad_idx = np.where(bad)[0]
        scrub = set()
        for b in bad_idx:
            for o in (-1, 0, 1, 2):
                if 0 <= b + o < Yc.shape[0]: scrub.add(b + o)
        scrub = sorted(scrub)
        good = np.array([i for i in range(Yc.shape[0]) if i not in scrub])
        if len(scrub) and len(good) > 10:
            xall = np.arange(Yc.shape[0])
            for j in range(Yc.shape[1]):
                Yc[scrub, j] = np.interp(np.array(scrub), good, Yc[good, j])
        # 写回 4D
        out = np.zeros(D.shape, dtype=np.float32)
        out[gmask] = Yc.T
        clean_img = nib.Nifti1Image(out, gm.affine, gm.header)
        clean_img.to_filename(out_clean)
        np.save(os.path.join(out_dir, "confounds.npy"), conf)
        np.save(os.path.join(out_dir, "fd.npy"), fd)
        qc = {"subject": sub, "tr": tr, "n_orig": int(norig), "n_used": int(Yc.shape[0]),
              "mean_fd": meanfd, "n_scrub": int(len(scrub)),
              "gm_vox": int(gmask.sum())}
        with open(os.path.join(out_dir, "qc.json"), "w") as f: json.dump(qc, f, indent=2)
        if verbose:
            print(json.dumps(qc, indent=2))
        return (sub, f"OK fd={meanfd:.3f} scrub={len(scrub)} n={Yc.shape[0]}")
    except Exception as e:
        with open(os.path.join(LOGS, f"err_{sub}.txt"), "w") as f:
            f.write(traceback.format_exc())
        return (sub, "ERR:" + str(e)[:120])

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "test", "run"])
    ap.add_argument("arg", nargs="?", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.mode == "prep": prep(); return
    if a.mode == "test":
        print(process(a.arg or "sub-HC0001", verbose=True)); return
    subs = sorted([d for d in os.listdir(NIFTI)
                   if d.startswith("sub-") and os.path.isdir(os.path.join(NIFTI, d, "func"))])
    if a.arg and int(a.arg) > 0: subs = subs[:int(a.arg)]
    print(f"[CGD-preproc] {len(subs)} 例, {a.workers} 进程", flush=True)
    import csv
    from concurrent.futures import ProcessPoolExecutor, as_completed
    rows = []; ok = skip = err = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(process, s) for s in subs]
        for i, f in enumerate(as_completed(futs), 1):
            s, st = f.result(); rows.append((s, st))
            ok += st.startswith("OK"); skip += st == "SKIP"; err += st.startswith("ERR")
            if i % 10 == 0 or st.startswith("ERR"):
                print(f"  {i}/{len(subs)} ok={ok} skip={skip} err={err} | {s}:{st}", flush=True)
    with open(os.path.join(LOGS, "preproc_manifest.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([("subject", "status")] + rows)
    print(f"[完成] ok={ok} skip={skip} err={err} -> logs/preproc_manifest.csv")

if __name__ == "__main__":
    main()
