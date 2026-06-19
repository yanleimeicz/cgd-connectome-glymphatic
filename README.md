# Connectome de-differentiation, glymphatic function, and motor severity in drug-naïve PD

Analysis code and **aggregate (group-level) results** supporting the *Movement Disorders* submission:
*"Connectome de-differentiation, glymphatic function, and motor severity in drug-naïve PD."*

## What this repository contains

| Folder | Contents |
|---|---|
| `code/` | Full analysis pipeline (Python): preprocessing, diffusion-map gradients, gradient–motor statistics, glymphatic coupling, mediation, imaging-transcriptomics (AHBA + spin-test), split-half and external-cohort validation, figures. |
| `results/master/` | Aggregate result tables (feature-level β/p/FDR, group statistics, mediation paths, replication summaries). **No individual-level rows.** |
| `results/ahba/` | Transcriptomic PLS outputs, spin-test null, gene weights, GO enrichment. |
| `results/voxel/` | Group-level statistical maps (t-maps, cluster-permutation results, network decoding). |
| `templates/` | Group gradient template, canonical node index, parcellation/MNI templates. |
| `figures/` | Final main figures (Figure 1–4, 600 dpi TIFF). |

## What this repository does NOT contain (by design — ethics / privacy)

To protect participant privacy and comply with the study's ethics approval (Ethics Committee of The Affiliated Brain Hospital of Nanjing Medical University, approval no. 2019KY01801), the following are **deliberately excluded** and are **not** to be uploaded:

- Raw or preprocessed MRI (no NIfTI / DICOM, no per-subject derivatives).
- Any individual-level data (per-subject feature tables, QC tables).
- Any patient-identifiable information (names, dates, demographic records).
- The Allen Human Brain Atlas donor data (governed by its own licence; obtain via `abagen`).

**Derived per-subject data are available from the corresponding author (Weiguo Liu, wgliunbh@sina.com) on reasonable request, subject to institutional data-sharing and ethics agreements.** Raw imaging is available under the same agreements.

## Reproducing the analysis

The scripts in `code/` document every step. File paths inside the scripts point to the local acquisition/derivatives tree on the original analysis machine and **must be adapted** to your environment; the raw inputs are not distributed here. Main dependencies are listed in `requirements.txt`.

## Citation

If you use this code, please cite the paper (citation to be updated on acceptance).

## Licence

Code is released under the MIT Licence (see `LICENSE`). Aggregate result tables and figures may be reused under CC-BY-4.0 with attribution.
