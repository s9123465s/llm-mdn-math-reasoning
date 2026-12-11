# Data Dictionary

All tabular files are encoded in UTF-8 with BOM (`utf-8-sig`) for seamless compatibility with Python (`pandas`), R (`readr`), and Microsoft Excel (Traditional Chinese stimulus text).

---

## 1. `data/`

### `data/fmri_trial_level_deidentified.csv` (1,664 rows × 38 columns)
Single-trial GLMsingle beta estimates (26 participants × 64 trials = 1,664 trials) across 3 meta-analytic networks and 26 constituent ROIs.
- `participant_id`: Anonymized participant identifier (`sub-01` to `sub-26`), linked 1-to-1 with `behavior_outscan_deidentified.csv`.
- `item_id`: Unique stimulus identifier (`item_001` to `item_128`).
- `items`: Stimulus sentence text in Traditional Chinese.
- `stimulus_set`: Counterbalanced stimulus list (`A` or `B`; 14 participants completed Set A in-scanner and Set B out-of-scanner; 12 completed the reverse).
- `condition`: Experimental condition (`AWP` = arithmetic word problem; `NWP` = non-arithmetic word problem).
- `trial`: Trial index within the fMRI session.
- `inscan_resp_acc`, `inscan_blank_acc`, `inscan_resp_rt_ms`: In-scanner verification response accuracy (0/1) and response window latency (ms).
- `MD_netw`, `Lang_netw`, `DM_netw`: Voxel-weighted composite BOLD beta estimates for the Multiple-Demand Network (MDN, 2,097 voxels), Language Network (LN, 3,181 voxels), and Default Mode Network (DMN, 10,276 voxels).
- `MD_*` (8 columns), `Lang_*` (6 columns), `DM_*` (12 columns): Individual Neurosynth ROI mean beta estimates (`<Network>_<Region>_<MNI_x>_<MNI_y>_<MNI_z>`).

### `data/behavior_outscan_deidentified.csv` (1,664 rows × 8 columns)
Out-of-scanner self-paced behavioral responses (26 participants × 64 trials = 1,664 trials) on the complementary stimulus set.
- `participant_id`: Anonymized participant identifier (`sub-01` to `sub-26`).
- `item_id`, `items`, `stimulus_set`, `condition`, `trial`: Stimulus and trial metadata matching `fmri_trial_level_deidentified.csv`.
- `acc`: Response accuracy (`1` = correct, `0` = incorrect).
- `rt_ms`: Self-paced response time in milliseconds.

### `data/stimuli_metadata_128items.csv` (128 rows × 23 columns)
Item-level stimulus properties, surface controls, aggregated fMRI responses, and out-of-scanner behavioral metrics across all 128 items (64 AWP, 64 NWP).
- `item_id`, `items`, `condition`, `stimulus_set`: Core item identifiers.
- `operation`: Arithmetic operation (`0` = NWP, `1` = subtraction, `2` = addition).
- `problem_size`: Problem-size category (`0` = NWP, `1` = small, `2` = large).
- `correct_response`: Ground-truth verification key (`1` = true, `2` = false).
- `sentence_length_chars`: Total sentence length in characters (including digits and punctuation).
- `segmented_word_count`: Number of segmented Chinese words.
- `chinese_char_count`: Number of Chinese characters excluding Arabic digits and punctuation (used as surface feature in Models A and C).
- `mean_word_frequency_NAER2019`, `total_word_frequency_NAER2019`: Mean and cumulative word frequency per item based on the 2019 NAER Mandarin word frequency list (`mean_word_frequency_NAER2019` used in Models A and C).
- `mean_stroke_count`, `total_stroke_count`: Mean stroke count per Chinese character and total stroke count (`mean_stroke_count` used in Models A and C).
- `fmri_n`, `MD_netw_mean`, `Lang_netw_mean`, `DM_netw_mean`: Participant count per item in fMRI (14 for Set A, 12 for Set B) and item-averaged network beta responses.
- `outscan_n`, `outscan_acc_mean`, `outscan_rt_all_ms`, `outscan_rt_correct_ms`: Out-of-scanner participant count per item (12 for Set A, 14 for Set B), mean accuracy, mean RT across all trials (ms), and mean RT across correct trials (ms).
- `efficiency`: Item-level behavioral efficiency composite computed as $(z(\text{ACC}) - z(\text{RT}_{\text{all}})) / 2$, where $z$-scores use sample standard deviation (`ddof = 1`) across the 128 items.

### `data/roi_definitions_neurosynth.csv` (26 rows × 9 columns)
Exact Neurosynth cluster definitions (identical to `supp_data/tables/Table_S2_neurosynth_ROIs.csv`): `Network`, `ROI_Column`, `ROI_Label`, `MNI_x`, `MNI_y`, `MNI_z`, `Voxel_Count`, `Voxel_Weight`, `Network_Total_Voxels`.

### `data/llm_specifications.csv` (5 rows × 7 columns)
Exact open-weight LLM identifiers and extraction parameters (identical to `supp_data/tables/Table_S3_LLM_specifications.csv`): `Model`, `HuggingFace_ID`, `Parameters`, `Transformer_Layers`, `Hidden_Size`, `Max_Tokens`, `Pooling`.

---

## 2. `results/`

- `results/model_predictions/ModelA/result_ModelA_<NET>.csv`: 128-item out-of-fold predictions (`y_true`, `y_pred`, `best_alpha`) for the surface-feature baseline across MDN, LN, and DMN.
- `results/model_predictions/ModelB_peaks/result_<MODEL>_Layer<L>_<NET>.csv`: 128-item out-of-fold predictions at each LLM's network-specific peak layer for Model B (15 files).
- `results/model_predictions/ModelC_peaks/result_<MODEL>_Layer<L>_<NET>.csv`: 128-item out-of-fold predictions at each LLM's network-specific peak layer for Model C (15 files).
- `results/model_predictions/Efficiency_peaks/result_<MODEL>_Layer<L>_efficiency.csv`: 128-item out-of-fold behavioral efficiency predictions at each LLM's peak layer (5 files).
- `results/model_predictions/refit_null_MDN_FoxBrain_L25.csv`: Observed partial *r* (`type = observed`) and 1,000 strict refit-permutation null correlations (`type = null`, seed = 42) for FoxBrain-70B Layer 25 MDN predictions vs. behavioral efficiency.
- `results/summaries/`: Aggregated peak tables (`ABC_peak_r.csv`, `ABC_peak_comparisons.csv`, `ModelA_summary.csv`, `ModelB_peak_layers.csv`, `ModelC_peak_layers.csv`, `Efficiency_peak_layers.csv`), Figure 3 centered split-half summary (`fig3_reliability.csv`, seed = 42, with `display_order`), Figure 4 source data (`fig4_source_data.csv`), plotted Figure 5 data tables (`fig5a–5c`), `run_config_sanitized.json`, and `reproduction_report.md`.
- `results/figures/`: Publication figures matching `code/figures/*.R` and `code/04_plot_all_figures.py` (`fig2_combined`, `fig3_reliability`, `fig4_model_comparison`, `fig5_behaviour`, and `Fig_S1`–`Fig_S3` in PDF and 300-DPI PNG).

---

## 3. `supp_data/`

- `Supplementary_Data_1_ModelB_876layers.csv`: Complete out-of-fold encoding statistics across all 876 model × layer × network tests for Model B (LLM embeddings only), including Benjamini–Yekutieli adjusted *p* values (`Overall_P_BY`).
- `Supplementary_Data_2_ModelC_876layers.csv`: Complete out-of-fold encoding statistics across all 876 model × layer × network tests for Model C (surface features + LLM embeddings).
- `Supplementary_Data_3_Efficiency_292layers.csv`: Complete out-of-fold behavioral efficiency prediction statistics across all 292 model × layer tests.
- `supp_data/tables/Table_S1_*.csv` through `Table_S13b_*.csv`: Machine-readable CSV versions of all 13 Supplementary Tables (14 files, with Table S10 = observed brain–behavior sensitivity, Table S11 = LLM efficiency prediction peaks, Table S12 = predicted brain–behavior sensitivity, and Table S13 split into `Table_S13a` and `Table_S13b`).
