# -*- coding: utf-8 -*-
r"""CGD 公共工具：数据合并、节点<->体素映射。"""
import os, numpy as np, pandas as pd

CGD = r"F:\CGD"; PVS = r"F:\PVS"
DERIV = os.path.join(CGD, "derivatives"); TPL = os.path.join(CGD, "templates"); MAST = os.path.join(CGD, "master")
GM4 = os.path.join(TPL, "gm_mni_4mm.nii.gz")
NODES = os.path.join(TPL, "canonical_nodes.npy")
CLIN = os.path.join(PVS, "master", "master_analysis.csv")

# 认知谱序数编码
SPEC = {"PD-NC": 0, "PD-MCI": 1, "PD-msCI": 2}

def _fill_hc_demographics(df):
    """HC 在主表无 age/edu -> 从 F:\PVS\HC\HC人口学*.xlsx 按姓名经 id_map 回填。"""
    import glob
    try:
        fx = glob.glob(os.path.join(PVS, "HC", "*.xlsx"))[0]
        hd = pd.read_excel(fx)
        hd = hd.rename(columns={hd.columns[0]: "name", hd.columns[2]: "sex_h",
                                hd.columns[3]: "age_h", hd.columns[4]: "edu_h",
                                hd.columns[5]: "MMSE_h"})[["name", "sex_h", "age_h", "edu_h", "MMSE_h"]]
        idm = pd.read_csv(os.path.join(PVS, "master", "id_map.csv"), encoding="utf-8-sig")
        idm.columns = ["name", "grp", "bids_id"]
        idm["name"] = idm["name"].astype(str).str.strip()
        hd["name"] = hd["name"].astype(str).str.strip()
        hd = hd.merge(idm[idm["grp"] == "HC"][["name", "bids_id"]], on="name", how="inner")
        hd["subject"] = "sub-" + hd["bids_id"].astype(str)
        m = df.merge(hd[["subject", "sex_h", "age_h", "edu_h", "MMSE_h"]], on="subject", how="left")
        hc = m["group"] == "HC"
        m.loc[hc, "age"] = m.loc[hc, "age_h"]
        m.loc[hc, "edu"] = m.loc[hc, "edu_h"]
        m.loc[hc & m["MMSE"].isna(), "MMSE"] = m.loc[hc & m["MMSE"].isna(), "MMSE_h"]
        # HC 性别主表缺失 -> 用 HC 人口学表回填(1=男,2=女)
        m.loc[hc & m["sex_h"].notna(), "sex_n"] = (m.loc[hc & m["sex_h"].notna(), "sex_h"] == 1).astype(int)
        return m.drop(columns=["sex_h", "age_h", "edu_h", "MMSE_h"])
    except Exception as e:
        print("[warn] HC 人口学回填失败:", str(e)[:80]); return df

def load_clinical():
    df = pd.read_csv(CLIN, encoding="utf-8-sig")
    df = df.rename(columns={"组别": "group", "认知分层": "cogstrat", "性别": "sex",
                            "入组年龄": "age", "教育程度（年）": "edu", "病程（月）": "dur_mo",
                            "MoCA_bl": "MoCA", "MMSE_bl": "MMSE", "UPDRS3_bl": "UPDRS3", "HY_bl": "HY"})
    df["subject"] = "sub-" + df["bids_id"].astype(str)
    def _male(v):
        s = str(v).strip()
        if s in ("1", "1.0", "男", "M", "male"): return 1
        if s in ("2", "2.0", "女", "F", "female"): return 0
        return 1 if ("男" in s or s.upper().startswith("M")) else 0
    df["sex_n"] = df["sex"].map(_male).astype(int)
    df["spec"] = df["cogstrat"].map(SPEC)     # PD 谱序数(HC/未知=nan)
    df = _fill_hc_demographics(df)
    return df

def load_merged(require_qc=True):
    """合并：梯度指标 + fMRI QC + 临床。返回 DataFrame(含 qc_pass)。"""
    g = pd.read_csv(os.path.join(MAST, "gradient_metrics.csv"))
    qc = pd.read_csv(os.path.join(MAST, "fmri_qc.csv"))[["subject", "mean_fd", "n_used", "qc_pass"]]
    c = load_clinical()
    df = g.merge(qc, on="subject", how="left").merge(c, on="subject", how="left")
    if require_qc: df = df[df["qc_pass"] == 1].copy()
    return df

def node_vector_to_nifti(vec, out_path, fill=0.0):
    """把 Nc(canonical 节点) 向量写回 GM4 体素空间 nifti。"""
    import nibabel as nib
    gm4 = nib.load(GM4); mask = np.asarray(gm4.dataobj) > 0
    canon = np.load(NODES)
    full_gm = np.full(int(mask.sum()), fill, np.float32); full_gm[canon] = vec
    vol = np.full(mask.shape, fill, np.float32); vol[mask] = full_gm
    nib.Nifti1Image(vol, gm4.affine).to_filename(out_path)

def stack_gradient(subs, comp=0):
    """堆叠若干例的对齐梯度第 comp 分量 -> (n_subj, Nc)。"""
    X = []
    for s in subs:
        f = os.path.join(DERIV, s, "func", "gradients_aligned.npy")
        X.append(np.load(f)[:, comp])
    return np.asarray(X)
