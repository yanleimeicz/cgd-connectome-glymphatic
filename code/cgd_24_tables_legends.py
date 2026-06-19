# -*- coding: utf-8 -*-
r"""
CGD: 生成 MD 投稿用 表格Word + 图注Word
========================================
- Tables_MD.docx          : Table 1(人口学) + Table 2(梯度-运动) 带标题与脚注
- Supplementary_Tables.docx: S1–S11 补充表 带标题与脚注
- Figure_Legends.docx      : 主图 Fig1–4 + Graphical Abstract 专业图注
- Supplementary_Figure_Legends.docx : 补充图 S1–S5 图注
存入 F:\CGD\MD_submission\05_Tables 与 06_Supplementary
"""
import os, pandas as pd, numpy as np, pypandoc
M = r"F:\CGD\master"; DST = r"F:\CGD\MD_submission"

def pipe(df, floatfmt=3):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind in "fc":
            df[c] = df[c].map(lambda v: ("" if pd.isna(v) else f"{v:.{floatfmt}f}"))
        else:
            df[c] = df[c].astype(str)
    head = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    rows = ["| " + " | ".join(r) + " |" for r in df.values]
    return "\n".join([head, sep] + rows)

REN = {"seg_Vis_Cont": "Visual–Control segregation", "seg_SomMot_Cont": "Sensorimotor–Control segregation",
       "seg_Vis_Default": "Visual–Default segregation", "seg_SomMot_Default": "Sensorimotor–Default segregation",
       "seg_mean": "Mean network segregation", "G3_std": "G3 dispersion (SD)", "G3_range": "G3 range",
       "ecc_mean": "Gradient eccentricity", "disp_DorsAttn": "Dorsal-attention dispersion",
       "G1_explvar": "G1 explained variance", "G2_explvar": "G2 explained variance", "G3_explvar": "G3 explained variance",
       "G1_range": "G1 range", "G2_range": "G2 range", "G1_std": "G1 dispersion (SD)", "G2_std": "G2 dispersion (SD)",
       "expl3_sum": "Top-3 explained variance"}
def ren(df, col="feature"):
    if col in df.columns: df[col] = df[col].map(lambda x: REN.get(x, x))
    return df

def save_docx(md_text, out):
    mdfile = out.replace(".docx", ".md")
    open(mdfile, "w", encoding="utf-8").write(md_text)
    pypandoc.convert_file(mdfile, "docx", outputfile=out)
    print("->", os.path.basename(out))

# ============ MAIN TABLES ============
def main_tables():
    t1 = pd.read_csv(os.path.join(M, "Table1_demographics_CGD.csv"))
    A = pd.read_csv(os.path.join(M, "remine_PD_endpoints.csv"))
    def sub(ep):
        d = A[A.endpoint == ep]; d = d[d.feature.str.contains("seg_|G3_|ecc")].copy().sort_values("p")
        d = d[["feature", "beta", "p", "p_fdr", "n"]].rename(columns={"beta": "β", "p": "P", "p_fdr": "P(FDR)", "n": "N"})
        return ren(d)
    t2a, t2b = sub("UPDRS3"), sub("HY")
    md = []
    md.append("**Table 1.** Demographic and clinical characteristics of the study cohort.\n")
    md.append(pipe(t1, floatfmt=1))
    md.append("\n*Values are mean ± SD unless otherwise stated. HC, healthy controls; PD-NC, Parkinson's disease with "
              "normal cognition; PD-MCI, PD with mild cognitive impairment; PD-msCI, PD with moderate-to-severe cognitive "
              "impairment; MMSE, Mini-Mental State Examination; MoCA, Montreal Cognitive Assessment; MDS-UPDRS-III, Movement "
              "Disorder Society–Unified Parkinson's Disease Rating Scale, Part III; n, number of participants. All patients "
              "were drug-naïve at assessment. Cognitive strata were defined by education-adjusted MoCA.*\n")
    md.append("\n---\n")
    md.append("**Table 2.** Associations between connectome-gradient de-differentiation features and motor severity within "
              "drug-naïve Parkinson's disease.\n")
    md.append("*Part A — MDS-UPDRS-III*\n")
    md.append(pipe(t2a))
    md.append("\n*Part B — Hoehn–Yahr stage*\n")
    md.append(pipe(t2b))
    md.append("\n*Standardized linear-regression coefficients (β) with participant-level covariates age, sex, education, and "
              "mean framewise displacement; features were z-scored. P, uncorrected; P(FDR), Benjamini–Hochberg false-discovery-"
              "rate–corrected within each endpoint family. Negative β indicates reduced segregation/dispersion (a more "
              "contracted, de-differentiated hierarchy) with greater motor severity. N, number of participants.*\n")
    save_docx("\n".join(md), os.path.join(DST, "05_Tables", "Tables_MD.docx"))

# ============ SUPPLEMENTARY TABLES ============
def supp_tables():
    blocks = []
    def add(title, csv, note, fmt=3, renc=None, cols=None):
        p = os.path.join(M, csv)
        if not os.path.exists(p): p = os.path.join(M, "ahba", csv)
        if not os.path.exists(p): p = os.path.join(M, "voxel", csv)
        if not os.path.exists(p): print("MISS", csv); return
        d = pd.read_csv(p)
        if cols: d = d[[c for c in cols if c in d.columns]]
        if renc: d = ren(d, renc)
        blocks.append(f"**{title}**\n\n{pipe(d, fmt)}\n\n*{note}*\n\n---\n")
    add("Supplementary Table S1. Gradient de-differentiation × glymphatic-proxy partial correlations (PD).",
        "integrate_grad_glymph_corr.csv",
        "Partial Pearson correlations adjusting for age, sex, education and mean framewise displacement. glymph: ALPS, "
        "DTI-ALPS index; bold_csf_coupling, global BOLD–CSF coupling; pvs_*, basal-ganglia perivascular-space morphometry. "
        "P(FDR), Benjamini–Hochberg across all cells. Positive r with ALPS/BOLD–CSF and negative r with PVS burden both "
        "indicate that worse glymphatic function accompanies a more contracted hierarchy.", renc="grad")
    add("Supplementary Table S2. Mediation models: glymphatic → de-differentiation → motor severity.",
        "integrate_mediation.csv",
        "Product-of-coefficients mediation with 5,000 bootstrap resamples; a, exposure→mediator; b, mediator→outcome; "
        "indirect = a×b with bias-corrected 95% CI (ci_lo, ci_hi); sig=1 if CI excludes zero. Cross-sectional; orderings "
        "are statistically compatible alternatives, not proven causal direction.")
    add("Supplementary Table S3. Incremental variance in MDS-UPDRS-III explained by gradient and glymphatic measures.",
        "integrate_incremental_updrs.csv",
        "Nested linear models (covariates: age, sex, education, motion). ΔR² shows independent contributions of gradient and "
        "glymphatic blocks.")
    add("Supplementary Table S4. Common-cause control: gradient–glymphatic coupling with and without adjustment for motor severity.",
        "commoncause_test.csv",
        "Partial correlations before (r_cov) and after additionally controlling MDS-UPDRS-III (r_plusUPDRS). Minimal "
        "attenuation argues against the coupling being a by-product of shared dependence on disease severity.")
    add("Supplementary Table S5. External independent-cohort validation (manifest PD, n=61).",
        "zheda_validation_PD.csv",
        "Pre-specified one-sided test (expected negative β) of discovery-significant features against MDS-UPDRS-III in an "
        "independent cohort (different scanner, DPARSF preprocessing, medicated PD). p_onesided_neg, one-sided P; p_fdr_1s, "
        "FDR across the pre-specified set; replicated=1 if direction-consistent and one-sided P<0.05.", renc="feature")
    add("Supplementary Table S6. Internal discovery/replication stability (1,000 random splits).",
        "split_stability_motor.csv",
        "For each feature: mean β across splits; dir_consistent_pct, % of splits with concordant direction across halves; "
        "both_sig_pct, % of splits significant in both halves (power-limited at n≈150).", renc="feature")
    add("Supplementary Table S7. Longitudinal prediction of motor change (baseline gradients → SFL3, n=73).",
        "sfl3_progression.csv",
        "Standardized β of baseline features predicting annualized change, adjusting for baseline score, age, sex, education "
        "and follow-up interval. Exploratory: single follow-up; follow-up UPDRS-III is medication-modified.", renc="feature")
    add("Supplementary Table S8. Head-motion sensitivity of the headline motor associations.",
        "robust_motion_strict.csv",
        "Headline associations re-estimated with additional motion covariates (maximum framewise displacement and number of "
        "scrubbed frames). Persistence indicates the effects are not motion artefacts. See also low-motion-subsample analysis.",
        renc="feature")
    add("Supplementary Table S9. Voxel-wise G1–UPDRS-III cluster-level permutation inference.",
        "G1_UPDRS3_cluster_perm.csv",
        "Cluster sizes (number of 4-mm nodes) and family-wise-error cluster-level P values from 1,000 permutations "
        "(cluster-forming P<0.001).")
    add("Supplementary Table S10. Transcriptomic association spin-test.",
        "pls_spintest.csv",
        "PLS-regression R² of the gradient–motor effect map versus cortical gene expression, with a spatial-autocorrelation-"
        "preserving (variogram surrogate) null; p_spin, spin-test P; null_mean / null_p95, null distribution summaries.")
    save_docx("\n".join(blocks), os.path.join(DST, "06_Supplementary", "Supplementary_Tables.docx"))

# ============ FIGURE LEGENDS ============
MAIN_LEG = r"""# Figure legends

**Figure 1. Connectome gradient mapping in patients with PD and HC.** (A–C) Group-level principal connectome gradients G1–G3, derived by diffusion-map embedding of voxel-wise resting-state functional connectomes (525 participants). For each gradient: *left*, cortical maps on the fsLR 32k midthickness surface (left and right hemispheres, lateral and medial views; warmer colour = higher gradient score; percentage = variance explained); *middle*, global histograms of vertex-wise gradient scores for patients with PD (orange) and healthy controls (HC, blue) with kernel-density curves; *right*, system-based (Yeo seven-network) ridge distributions of gradient scores. G1 extends from primary visual/sensorimotor to transmodal default-mode cortex; G2 separates default-mode from ventral-attention systems; G3 separates sensorimotor from visual systems. VIS, visual; SMN, sensorimotor; DAN, dorsal attention; VAN, ventral attention; LIM, limbic; FPN, frontoparietal; DMN, default-mode network.

**Figure 2. Hierarchy de-differentiation tracks motor severity in drug-naïve PD.** (A) Standardized regression coefficients (β) of connectome-gradient de-differentiation features against MDS-UPDRS-III within PD (covariates: age, sex, education, mean framewise displacement); orange bars survive false-discovery-rate correction (q<0.05); all significant features indicate reduced sensory↔transmodal segregation or higher-order dispersion with greater motor severity. (B) Vertex-wise association between the principal gradient (G1) and MDS-UPDRS-III on the fsLR surface (cluster-forming P<0.001, family-wise-error cluster-level P<0.05); cool colours denote lower gradient score with greater severity (predominantly visual cortex) and warm colours higher score (transmodal ventral-attention, control and default-mode regions). (C) Distribution of significant vertices across Yeo seven networks (blue, negative/visual; orange, positive/association).

**Figure 3. Hierarchy de-differentiation is coupled to glymphatic dysfunction and mediates the glymphatic–motor association.** (A) Partial-correlation matrix between gradient de-differentiation features (rows) and three glymphatic proxies (columns: DTI-ALPS, global BOLD–CSF coupling, perivascular-space morphology) within PD, adjusting for age, sex, education and motion; asterisk, FDR q<0.05. (B) Representative association between sensorimotor–control segregation and BOLD–CSF coupling (partial r=0.22, FDR<0.01); the coupling persisted after additional adjustment for MDS-UPDRS-III. (C) Mediation model: glymphatic dysfunction → hierarchy de-differentiation (path a) → motor severity (path b); five indirect paths were significant (bootstrap 95% CI excluding zero). The dashed arrow denotes the direct effect. Owing to the cross-sectional design, the model is interpreted as one of several statistically compatible orderings.

**Figure 4. Reproducibility, transcriptomic association, and prognostic value.** (A) Direction-consistency of de-differentiation–motor associations across 1,000 random discovery/replication splits (dashed line, 95%). (B) Standardized coefficients in the discovery cohort versus an independent external cohort. (C) Visual–default segregation versus MDS-UPDRS-III in the external PD cohort. (D) Partial-least-squares R² of the gradient–motor effect map against cortical gene expression, relative to a spatial-autocorrelation-preserving (spin) null (red line, observed). (E) Gene-ontology enrichment of the leading genes (cAMP/protein-kinase-A signalling). (F) Baseline visual–default segregation predicting subsequent MDS-UPDRS-III change in a follow-up subsample (exploratory).

**Graphical Abstract.** In drug-naïve Parkinson's disease, glymphatic dysfunction (lower BOLD–CSF coupling and DTI-ALPS, greater perivascular-space burden) is associated with de-differentiation of the macroscale functional connectome hierarchy (reduced sensory↔transmodal segregation), which in turn relates to greater motor severity (MDS-UPDRS-III, Hoehn–Yahr). The association network was reproduced by internal split-half resampling and an independent external cohort, aligned with cortical gene-expression profiles (spin-test P=0.001), and baseline gradients carried prognostic information for subsequent motor change.
"""

SUPP_LEG = r"""# Supplementary figure legends

**Supplementary Figure S1. Transcriptomic association (detail).** Partial-least-squares (PLS) analysis relating the vertex-wise G1–UPDRS-III effect map (parcellated to 400 cortical regions) to Allen Human Brain Atlas gene expression. *Left*, observed PLS1 R² (red line) against the spatial-autocorrelation-preserving (variogram surrogate) null distribution (P=0.001). *Middle*, distribution of PLS1 gene weights. *Right*, Gene-Ontology Biological-Process enrichment of the leading positively-weighted genes (dashed line, FDR q=0.05); cAMP/protein-kinase-A–related terms predominate.

**Supplementary Figure S2. Mediation model (detail).** Path diagram of the glymphatic dysfunction → hierarchy de-differentiation → motor-severity model, summarizing the five significant indirect paths (bootstrap 95% CI excluding zero) reported in Supplementary Table S2.

**Supplementary Figure S3. Internal discovery/replication.** (Left) Discovery- versus replication-half standardized coefficients for a representative random split. (Middle) Direction-consistency of each de-differentiation feature across 1,000 random 50/50 splits. (Right) Proportion of splits in which features were significant in both halves (power-limited at n≈150); the gradient–glymphatic coupling was the most robust effect.

**Supplementary Figure S4. Longitudinal prediction.** Baseline visual-network segregation (Visual–Default and Visual–Control) versus subsequent annualized change in MDS-UPDRS-III in the follow-up subsample (n=73). The positive association (opposite in sign to the cross-sectional relationship) is consistent with a reserve/trajectory interpretation and is exploratory (single follow-up; medication-modified motor scores).

**Supplementary Figure S5. External independent-cohort replication.** (Left) Discovery- versus external-cohort standardized coefficients for the pre-specified de-differentiation features. (Right) Visual–default segregation versus MDS-UPDRS-III in the external manifest-PD group (n=61). Replication held despite a different site, scanner, preprocessing pipeline (DPARSF) and medication state.
"""

if __name__ == "__main__":
    main_tables()
    supp_tables()
    save_docx(MAIN_LEG, os.path.join(DST, "03_Main_Figures", "Figure_Legends.docx"))
    save_docx(SUPP_LEG, os.path.join(DST, "06_Supplementary", "Supplementary_Figure_Legends.docx"))
    print("ALL DONE")
