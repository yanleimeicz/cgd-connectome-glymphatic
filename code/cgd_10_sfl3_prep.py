# -*- coding: utf-8 -*-
r"""
CGD 第10步(纵向-1)：随访(sfl3) 结构预处理 = N4 + HD-BET -> T1_brain
==================================================================
为随访 90 例(nifti_sfl3/sub-SubXXX)做结构脑提取，产物写 F:\CGD\derivatives_sfl3。
之后用 cgd_01(环境变量重指向)做 func 预处理、cgd_06 算梯度特征。
用法：python cgd_10_sfl3_prep.py n4   ; 然后 ... hdbet ; 然后分发
"""
import os, sys, glob, shutil, subprocess
os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "2")
import numpy as np

PVS = r"F:\PVS"; SF_NIFTI = os.path.join(PVS, "nifti_sfl3")
OUTD = r"F:\CGD\derivatives_sfl3"
STAGE = r"F:\CGD\_sfl3_hdbet_in"; HOUT = r"F:\CGD\_sfl3_hdbet_out"
HDBET = r"F:\PVS\venv_gpu\Scripts\hd-bet.exe"
for d in (OUTD, STAGE, HOUT): os.makedirs(d, exist_ok=True)

def pick_t1(sub):
    c = glob.glob(os.path.join(SF_NIFTI, sub, "anat_T1", "*.nii.gz"))
    c = [x for x in c if "Crop" not in x]
    return max(c, key=os.path.getsize) if c else None

def do_n4(args):
    sub, t1 = args
    import ants
    out = os.path.join(OUTD, sub, "anat"); os.makedirs(out, exist_ok=True)
    o = os.path.join(out, "T1_n4.nii.gz")
    if os.path.exists(o): return (sub, "SKIP")
    try:
        ants.image_write(ants.n4_bias_field_correction(ants.image_read(t1)), o); return (sub, "OK")
    except Exception as e: return (sub, "ERR:"+str(e)[:60])

def stage_n4():
    subs = sorted([d for d in os.listdir(SF_NIFTI) if d.startswith("sub-")])
    tasks = [(s, pick_t1(s)) for s in subs if pick_t1(s)]
    print(f"[N4] {len(tasks)} 例", flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    ok = 0
    with ProcessPoolExecutor(max_workers=12) as ex:
        for f in as_completed([ex.submit(do_n4, t) for t in tasks]):
            s, st = f.result(); ok += st == "OK"
    print(f"[N4完成] ok={ok}")

def stage_hdbet():
    n = 0
    for sub in sorted(os.listdir(OUTD)):
        n4 = os.path.join(OUTD, sub, "anat", "T1_n4.nii.gz")
        brain = os.path.join(OUTD, sub, "anat", "T1_brain.nii.gz")
        if os.path.exists(n4) and not os.path.exists(brain):
            dst = os.path.join(STAGE, sub + ".nii.gz")
            if not os.path.exists(dst): shutil.copy(n4, dst); n += 1
    print(f"[暂存] {n} 例 -> HD-BET", flush=True)
    r = subprocess.run([HDBET, "-i", STAGE, "-o", HOUT, "-device", "cuda", "--save_bet_mask", "--disable_tta"])
    print("[HD-BET] rc", r.returncode)
    dist = 0
    for f in glob.glob(os.path.join(HOUT, "sub-*.nii.gz")):
        bn = os.path.basename(f)
        if bn.endswith("_bet.nii.gz"):
            sub = bn[:-len("_bet.nii.gz")]
            shutil.copy(f, os.path.join(OUTD, sub, "anat", "brainmask.nii.gz")); continue
        sub = bn[:-7]
        if os.path.isdir(os.path.join(OUTD, sub)):
            shutil.copy(f, os.path.join(OUTD, sub, "anat", "T1_brain.nii.gz")); dist += 1
    print(f"[分发] T1_brain {dist} 例")

if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "all"
    if st in ("all", "n4"): stage_n4()
    if st in ("all", "hdbet"): stage_hdbet()
