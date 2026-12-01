# Ours vs TAP (same setting: TAP configs b0, TAP splits/class order, laion400m_e32 ViT-B/16, seed 1993)

TAP reproduced with released code (tap/tap.py, tap/data.py unchanged; offline open_clip shim, tap_local/):
CIFAR-100 84.16 / 89.84 (paper 84.15 / 89.84); ImageNet-R 83.07 / 88.06 (paper 83.05 / 88.06).

Ours = first-task VPT (10 tokens, 3 ep, lr 1e-2, then frozen) + compressed per-class Gaussian
(8-bit mean, rank-r 3/4-bit factor, quantisation rotation) + fp16 low-rank shared covariance
+ Gaussian/text posterior fusion. Hyper-parameters selected on a 10% held-out TRAIN split only
(results/ours_tap/selection*_frozen_before_test.json), then one test run per selection.

Test final / avg (b0, 10 tasks):
| Storage/class | CIFAR-100 ours | Δ vs TAP | ImageNet-R ours | Δ vs TAP |
|---|---|---|---|---|
| 3.2 / 2.5 KB | 82.53 / 89.13 | -1.63 | 82.82 / 87.83 | -0.25 |
| 5.3 / 4.7 KB | 82.92 / 89.35 | -1.24 | 83.03 / 88.06 | -0.04 |
| 9.4 / 8.7 KB | 83.26 / 89.59 | -0.90 | 83.23 / 88.13 | +0.16 |
| 17.2 / 16.5 KB | **84.31 / 90.19** | **+0.15** | **83.18 / 88.05** | **+0.11** |
| 33.3 / 32.4 KB | 83.85 / 89.88 | -0.31 | 83.55 / 88.50 | +0.48 |
| full (516 KB) | 84.33 / 90.03 | +0.17 | 83.42 / 88.47 | +0.35 |
TAP stores a full FP32 per-class covariance (~1 MB/class).

Caveats: single seed; margins 0.1-0.5 are within run-to-run noise (CIFAR 16KB>32KB is non-monotonic);
two test runs were made (the second, at 16/32 KB, was launched after seeing the first test result).

## Test run 3 (2026-11-27): final method, selection frozen before test
Selection file: results/ours_tap/selection_v9_frozen_before_test.json (chosen on 10% held-out train split).
- CIFAR-100: deep VPT (10 tok/layer, 5 ep, lr 1e-2) + whitened (shared-cov-relative, KL-optimal) compression + rank-32 shared cov + text expert on un-prompted features.
- ImageNet-R: shallow VPT (10 tok, 3 ep) + PCA low-rank + TAP template weighting + rank-32 shared cov + text expert on un-prompted features.

| KB/class | CIFAR-100 final (Δ TAP 84.16) | avg (Δ 89.84) | ImageNet-R final (Δ TAP 83.07) | avg (Δ 88.06) |
|---|---|---|---|---|
| ~1 | 82.52 (−1.64) | 89.18 (−0.66) | 83.28 (+0.21) | 88.18 (+0.12) |
| ~2 | 83.47 (−0.69) | 89.71 (−0.13) | 83.53 (+0.46) | 88.60 (+0.53) |
| ~4 | 84.35 (+0.19) | 90.38 (+0.54) | 83.83 (+0.76) | 88.76 (+0.70) |
| ~8 | 84.78 (+0.62) | 90.51 (+0.67) | 83.92 (+0.85) | 88.90 (+0.84) |
| ~16 | 85.12 (+0.96) | 90.78 (+0.94) | 84.17 (+1.10) | 89.19 (+1.13) |
| ~32 | 85.42 (+1.26) | 90.87 (+1.03) | 83.95 (+0.88) | 88.90 (+0.84) |
| full | 85.44 (+1.28) | 90.84 (+1.00) | 84.23 (+1.16) | 89.20 (+1.14) |
Test set has now been used 3 times (runs 1-3); report all three. Validation over-estimated the test margin on ImageNet-R by ~1.0-1.6 and on CIFAR ≤2KB by ~0.9-1.6.

## Test run 4 (2026-11-28): unified method = final method + Module 1 + Module 2, selection frozen before test
Same config on both datasets: deep VPT (5 tok/layer, 3 ep, lr 1e-2, task 0 only) + text expert on un-prompted features + TAP template weighting
+ PCA low-bit/high-rank factor (Module 1) + centred 6-bit mean + shared-shape residual (Module 2), shared_rank chosen in {32,16} on val.
Val and test ran in one job (tasks/1904277); code/final_v4_eval.py froze the selection on val (results/final_v4/selection_frozen_before_test.json)
before reading test. Hidden fp64 scatter storage for the shared-cov update is NOT fixed (not counted in bytes).

| Budget | CIFAR-100 B/cls | final (Δ TAP 84.16) | avg (Δ 89.84) | ImageNet-R B/cls | final (Δ TAP 83.07) | avg (Δ 88.06) |
|---|---|---|---|---|---|---|
| 1 KB | 1158 | 82.85 (−1.31) | 89.42 (−0.42) | 1148 | 83.93 (+0.86) | 88.46 (+0.40) |
| 1.5 KB | 1547 | 83.43 (−0.73) | 89.74 (−0.10) | 1537 | 84.05 (+0.98) | 88.52 (+0.46) |
| 2 KB | 2128 | 83.70 (−0.46) | 90.03 (+0.19) | 2118 | 84.45 (+1.38) | 88.67 (+0.61) |
| 4 KB | 4262 | 84.16 (+0.00) | 90.19 (+0.35) | 4170 | 84.27 (+1.20) | 88.77 (+0.71) |
| 8 KB | 8324 | 85.03 (+0.87) | 90.66 (+0.82) | 8237 | 84.12 (+1.05) | 88.68 (+0.62) |
| 16 KB | 16316 | 85.22 (+1.06) | 90.70 (+0.86) | 16227 | 84.38 (+1.31) | 88.86 (+0.80) |
| 32 KB | 32990 | 85.54 (+1.38) | 91.03 (+1.19) | 32689 | 84.43 (+1.36) | 88.82 (+0.76) |
| full | 527708 | 85.64 (+1.48) | 91.16 (+1.32) | 527534 | 84.48 (+1.41) | 88.92 (+0.86) |
Test set has now been used 4 times; report all four.
