# Automated Reproduction & Verification Report

## 0. Behavioral Descriptives

- Out-of-scanner AWP: ACC = 96.5% (SD = 3.8%), RT = 5.07 s (SD = 1.67 s)
- Out-of-scanner NWP: ACC = 96.3% (SD = 4.6%), RT = 4.77 s (SD = 1.67 s)

## Verification Checks

| Check | Status | Details |
|---|---|---|
| Table S1 (Stimulus matching, 6 features) | **PASS** | max |dt| = 5.55e-17 |
| Main R1 & Table S4 (Model B 876-layer BY & peaks) | **PASS** | sig=114+/48-, thr=0.283, max_err=1.11e-16 |
| Main R2/R3 & Table S5 (Condition, graded, Time-on-Task) | **PASS** | max_err=2.50e-16 |
| Main R4 & Table S6 (Network split-half reliability) | **PASS** | max_err=7.81e-17 |
| Table S7 (26-ROI split-half reliability) | **PASS** | max_err=2.22e-16 |
| Table S8 (Item-level variance & Brown-Forsythe) | **PASS** | max_err=2.13e-14 |
| Main R5 & Table S9 (Model A/B/C peaks & 45 deltas) | **PASS** | ModelC BY thr=0.293, max_delta_err=3.33e-16 |
| Main R6a (Efficiency split-half & AWP vs NWP) | **PASS** | r=0.610, SB=0.758, ceil=0.871, t=-0.471, p=0.639 |
| Table S11 (292-layer LLM efficiency prediction) | **PASS** | sig=202/292, thr=0.256, max_err=5.29e-23 |
| Table S10 (Observed brain-behavior & sensitivity) | **PASS** | MDN=-0.262 (BY=0.017), RT=0.327, LOIO=[-0.282,-0.167], max_err=6.29e-14 |
| Main R6d & Table S12 (Predicted MDN vs efficiency & refit null) | **PASS** | partial_r=-0.304, refit_p=0.0360 (n=1000) |
| Tables S13a & S13b (Mask sensitivity: noPrecuneus & noCalcarine) | **PASS** | err_rel=9.61e-08, err_beh=9.93e-08 |
