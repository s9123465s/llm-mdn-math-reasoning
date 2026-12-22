# Beyond Language Comprehension: Large Language Model Representations Predict Multiple-Demand Network Responses during Problem Solving

**Code & De-Identified Data Repository**

**Authors:** Yi-Cheng Cho<sup>1</sup>, Ming-Chien Hsu<sup>2</sup>, Chan-Tat Ng<sup>1</sup>, Shen-Hsuan Liu<sup>2</sup>, Yi-Rong Lin<sup>2</sup>, Kai-Lin Yang<sup>2</sup>, Nien-Yi Jan<sup>2</sup>, Xin-Yu Chen<sup>1</sup>, Yung-Hui Li<sup>2</sup>, and Ting-Ting Chang<sup>1,3,*</sup>

<sup>1</sup> Department of Psychology, National Chengchi University, Taipei, Taiwan  
<sup>2</sup> Hon Hai Research Institute, Taipei City, Taiwan  
<sup>3</sup> Research Center for Mind, Brain, and Learning, National Chengchi University, Taipei, Taiwan  
<sup>*</sup> Correspondence: Ting-Ting Chang (`ttchang@nccu.edu.tw`)

> **Archiving Note:** This repository accompanies our manuscript submitted to *Communications Psychology*. Upon acceptance, the final release will be archived with a persistent Zenodo DOI.

---

## Overview

This repository accompanies the manuscript investigating whether internal sentence representations from five open-weight large language models (LLMs; 3B–70B parameters, 292 transformer layers total) align with human brain responses in the multiple-demand network (MDN), language network (LN), and default mode network (DMN) during arithmetic and non-arithmetic word-problem comprehension, and how these neural and model representations relate to out-of-scanner behavioral problem-solving efficiency.

All Main Results (**Figures 2–5**) and Supplementary Information (**Supplementary Tables 1–13**, **Supplementary Figures 1–3**, and **Supplementary Data 1–3**) can be reproduced directly from the files in this repository without requiring GPU hardware.

---

## Repository Structure

```text
llm-mdn-math-reasoning/
├── README.md                  # Project overview, reproducibility guide, and manuscript mapping
├── DATA_DICTIONARY.md         # Variable definitions for all tabular datasets
├── LICENSE                    # Dual license: MIT (code) + CC BY 4.0 (de-identified data & results)
├── CITATION.cff               # Citation metadata for this repository and accompanying manuscript
├── .gitignore                 # Excludes raw MRI volumes, large embeddings, and OS/IDE cache files
├── requirements.txt           # Python dependencies
├── install_R_packages.R       # R package installer for Main Figures 2–5 R scripts
├── code/                      # Extraction, nested-CV encoding, verification, and plotting scripts
│   ├── 01_extract_llm_embeddings.py
│   ├── 02_run_nested_cv_encoding.py
│   ├── 03_reproduce_all_results.py
│   ├── 04_plot_all_figures.py
│   └── figures/               # Original manuscript Main Figure R plotting scripts (Figs. 2–5)
│       ├── utils_figures.R
│       ├── fig2_plot.R
│       ├── fig3_plot.R
│       ├── fig4_plot.R
│       ├── fig5_plot.R
│       └── make_all_figures.R
├── data/                      # De-identified fMRI/behavioral tables, stimuli, ROI & LLM specs
│   ├── fmri_trial_level_deidentified.csv
│   ├── behavior_outscan_deidentified.csv
│   ├── stimuli_metadata_128items.csv
│   ├── roi_definitions_neurosynth.csv
│   └── llm_specifications.csv
├── results/                   # Out-of-fold predictions, summaries, and reproduced figures
│   ├── model_predictions/     # Model A (3), Model B peaks (15), Model C peaks (15), Efficiency peaks (5), MDN refit null
│   ├── summaries/             # Peak tables, Model A/B/C comparisons, Fig. 3/5 tables, sanitized config, verification report
│   └── figures/               # Main Figures 2–5 and Supplementary Figures S1–S3 (PDF & PNG)
└── supp_data/                 # Complete layer-wise Supplementary Data 1–3 and Tables S1–S13b
    ├── Supplementary_Data_1_ModelB_876layers.csv
    ├── Supplementary_Data_2_ModelC_876layers.csv
    ├── Supplementary_Data_3_Efficiency_292layers.csv
    └── tables/                # Table_S1 through Table_S13b (14 CSV files)
```

---

## Two-Tier Reproducibility

### Tier 1 — Fast Mode (CPU Only, ~15 Seconds)

Reproduces and verifies all statistical claims in the Main Text (R1–R6), Supplementary Tables S1–S13b, and Figures 2–5 / S1–S3 directly from the de-identified datasets and out-of-fold prediction files:

```bash
# 1. Install Python dependencies (Python >= 3.10 recommended)
pip install -r requirements.txt

# 2. Reproduce & verify all Main and Supplementary statistics (writes results/summaries/reproduction_report.md)
python code/03_reproduce_all_results.py

# 3. Reproduce Main Figures 2–5 and Supplementary Figures S1–S3 in Python (writes to results/figures/)
python code/04_plot_all_figures.py
```

To regenerate the **original publication R versions of Main Figures 2–5** (including individual panel exports):

```bash
Rscript install_R_packages.R
Rscript code/figures/make_all_figures.R
```

### Tier 2 — Full Mode from Raw Stimulus Text (GPU Required)

Raw high-dimensional LLM hidden-state arrays (292 layers across 5 models) are omitted from this repository to stay within GitHub's file-size limits. Because all five evaluated LLMs use public open-weight HuggingFace checkpoints (see `data/llm_specifications.csv`), all representations and nested cross-validated Ridge encoding models can be regenerated from scratch from the 128 stimulus sentences in `data/stimuli_metadata_128items.csv`:

```bash
# Optional GPU dependencies:
pip install torch transformers accelerate

# 1. Extract 292 transformer-layer sentence representations (text-only, max_length=50, attention-mask mean pooling)
python code/01_extract_llm_embeddings.py --all --out-dir embeddings_cache

# 2. Re-run 64-fold Leave-One-Pair-Out nested-CV Ridge regression (Models A, B, C & Efficiency)
python code/02_run_nested_cv_encoding.py --mode full --emb-dir embeddings_cache --out-dir results/rerun
```

To verify Model A (surface-feature baseline) without downloading LLM weights:

```bash
python code/02_run_nested_cv_encoding.py --mode modelA --out-dir results/rerun
```

---

## Manuscript & Supplementary Information Mapping

| Manuscript / SI Item | Description | Primary Source Files | Reproducing Script |
|---|---|---|---|
| **Figure 2 & Tables S4–S5** | Peak Model B encoding (876 tests, BY-FDR), condition separation, graded & time-on-task partial *r* | `supp_data/Supplementary_Data_1_ModelB_876layers.csv`, `supp_data/tables/Table_S4_*.csv`, `results/model_predictions/ModelB_peaks/` | `03_reproduce_all_results.py`, `code/figures/fig2_plot.R`, `04_plot_all_figures.py` |
| **Figure 3 & Tables S6–S8** | Split-half reliability across 3 networks & 26 ROIs (seed = 42); item-level variance (Brown–Forsythe) | `data/fmri_trial_level_deidentified.csv`, `data/roi_definitions_neurosynth.csv`, `results/summaries/fig3_reliability.csv` | `03_reproduce_all_results.py`, `code/figures/fig3_plot.R`, `04_plot_all_figures.py` |
| **Figure 4 & Table S9** | Model A vs. B vs. C comparison & 45-test stratified paired bootstrap | `results/summaries/ABC_peak_r.csv`, `results/model_predictions/Model{A,B_peaks,C_peaks}/` | `03_reproduce_all_results.py`, `code/figures/fig4_plot.R`, `04_plot_all_figures.py` |
| **Figure 5 & Tables S10–S12** | Observed brain–behavior sensitivity (**Table S10**), 292-layer LLM efficiency prediction (**Table S11**), predicted MDN & strict refit null (**Table S12**) | `data/behavior_outscan_deidentified.csv`, `results/summaries/fig5*.csv`, `supp_data/Supplementary_Data_3_Efficiency_292layers.csv`, `results/model_predictions/refit_null_MDN_FoxBrain_L25.csv` | `03_reproduce_all_results.py`, `code/figures/fig5_plot.R`, `04_plot_all_figures.py` |
| **Table S1** | Stimulus matching across 6 lexical/orthographic metrics (incl. NAER 2018 word frequency) | `data/stimuli_metadata_128items.csv` | `03_reproduce_all_results.py` |
| **Tables S2–S3** | Neurosynth 26 ROI definitions (MNI coordinates, voxel counts) & 5 LLM HuggingFace specifications | `data/roi_definitions_neurosynth.csv`, `data/llm_specifications.csv` | Direct reference tables |
| **Tables S13a–S13b** | Neurosynth mask sensitivity (`MDN_noPrecuneus`, `LN_noCalcarine`; exact voxel-weighted composites) | `data/fmri_trial_level_deidentified.csv`, `data/roi_definitions_neurosynth.csv`, `data/behavior_outscan_deidentified.csv` | `03_reproduce_all_results.py` |
| **Supplementary Figs. 1–3** | Layer-wise Model B, Model A/B/C, and behavioral efficiency profiles across all 292 layers | `supp_data/Supplementary_Data_{1,2,3}_*.csv` | `04_plot_all_figures.py` |

---

## Privacy & Data Availability Statement

- **De-identified tabular data**: All participant identifiers have been replaced with anonymous sequential codes (`sub-01` through `sub-26`) consistently linked across the in-scanner fMRI (`data/fmri_trial_level_deidentified.csv`) and out-of-scanner behavioral (`data/behavior_outscan_deidentified.csv`) datasets. All scan dates, session timestamps, E-Prime clock logs, and original filenames have been stripped.
- **Stimulus lexical norms**: Because the historical download URL for the 2019 Mandarin word frequency list from the National Academy for Educational Research (NAER) is no longer persistently hosted, the exact item-level frequency and stroke counts used in the study are archived in `data/stimuli_metadata_128items.csv` to guarantee long-term reproducibility.
- **Raw neuroimaging volumes**: Raw individual NIfTI MRI volumes (`.nii` / `.nii.gz`) cannot be made publicly available due to participant privacy restrictions under the approved ethics protocol of the Research Ethics Committee of National Chengchi University. Qualified researchers may request controlled access from the corresponding author (Ting-Ting Chang, `ttchang@nccu.edu.tw`), subject to institutional ethics approval and a data-use agreement (requests are typically reviewed within 4 weeks).

---

## Acknowledgements & Funding

This research was supported by the National Science and Technology Council (NSTC), Taiwan (Grant No. NSTC114-2628-H-004-009-MY3) to T.-T.C. We thank the Taiwan Mind & Brain Imaging Center (TMBIC) at National Chengchi University for MRI scanning support, and all participants who took part in this study.

---

## Citation

If you use the code or data from this repository, please cite the accompanying manuscript (citation and Zenodo DOI will be updated upon publication):

> Cho, Y.-C., Hsu, M.-C., Ng, C.-T., Liu, S.-H., Lin, Y.-R., Yang, K.-L., Jan, N.-Y., Chen, X.-Y., Li, Y.-H., & Chang, T.-T. *From Sentence Comprehension to Problem Solving: LLM Representations Predict Human Multiple-Demand Network Responses.* (Manuscript submitted for publication).

---

## License

- **Code** (`code/`, `install_R_packages.R`): MIT License.
- **De-identified Data & Summary Results** (`data/`, `results/`, `supp_data/`): Creative Commons Attribution 4.0 International (CC BY 4.0).

See `LICENSE` for full terms.
