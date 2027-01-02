# SAR-Optical Image Registration via Cross-Modal Phase Coherence and Progressive Descriptor Refinement

MATLAB implementation and evaluation code for the paper

> I. Hosen, X. Shi, Z. U. Rehman, "SAR-Optical Image Registration via Cross-Modal Phase Coherence and
> Progressive Descriptor Refinement", *Multimedia Tools and Applications* (under review).

The method is training-free and runs on a CPU. It estimates a global affine transformation between a SAR and an
optical image in five stages:

1. log-Gabor decomposition, stability-weighted phase coherence within each image, Harris keypoints;
2. hybrid MIM + spectral-graph descriptor and matching (plus the three nearest optical descriptors per SAR keypoint);
3. degeneracy-guarded one-to-one rough consensus, guided expansion and confidence-guided RANSAC;
4. progressive descriptor refinement (shrinking gates of 8, 5 and 3 px);
5. fine alignment: every correspondence is moved to the maximum of the **cross-modal phase coherence** between
   the log-Gabor phases of the SAR and the optical image (33 x 33 window, search +-3 px, sub-pixel parabola),
   and the affine transformation is re-estimated (RANSAC, 1.5 px, at least 20 inliers).

## Requirements
- MATLAB R2024a (also runs on R2023b)
- Image Processing Toolbox, Computer Vision Toolbox, Statistics and Machine Learning Toolbox
- No GPU and no training data are needed

## Quick start
```matlab
addpath(genpath('functions'));
Is = imread('sar.png');  Io = imread('optical.png');
r = registerSAROptical(Is, Io);      % final method, parameters of Table 2
disp(r.tform.A)                      % estimated affine transformation (SAR -> optical)
```
or run `demo_register_pair.m`.

## Repository structure
```
functions/            the method. Entry point: registerSAROptical.m (final method, Stages 1-5),
                      which calls phaseCoherenceRegistrationE11.m; fineSimilarity.m and
                      crossModalCoherence.m compute the cross-modal phase coherence (Eqns. 15-17)
evaluation/           first-round evaluation: Evaluate_GT.m (test pairs, baselines), Evaluate_Val2.m,
                      E2_ransac_iterations.m, run_dl_matchers.py
evaluation/revision2/ experiments of the second revision (E3-E25), see the table below
evaluation/E26_recheck_baselines.m, evaluation/E27_final_experiments.m
                      final evaluation of the third revision (E26-E28), see below
evaluation/deep_learning/
                      Colab scripts of the deep-learning baselines used in E26-E28
figures/              figure scripts and the figures of the paper
pairlists/            the exact pairs used in the paper with their ground-truth affine transformations
paper_results/        summary tables (xlsx) of the experiments reported in the paper;
                      paper_results/revision3/ holds the final results (E26-E28)
baselines/            wrappers only - the baseline codes must be downloaded from their authors (see below)
demo_register_pair.m  register one image pair
```

## Pair lists (pairlists/)
| File | Pairs | Use in the paper |
|---|---|---|
| `PairList.mat` | 30 validation + 120 test (seed 2026) | parameter selection; Tables 4, 5, 7, 9, 10 |
| `PairList2.mat` | 100 (seed 2027) | second validation set, Table 8; refinement test of E23 |
| `PairListSEN.mat` | 150 SEN1-2 pairs (seed 2030), disjoint from the above | development set of Stage 5, Table 11; choice of the Stage 5 window |
| `PairListFresh.mat` | 150 further SEN1-2 pairs, disjoint from all others | confirmation set of Stage 5, Table 11; used for no design decision |
| `PairListOS.mat` | 424 OSdataset test-split pairs (seed 2028) | held-out evaluation, Table 12 |
| `E27_pairs_3MOS.csv` | 300 3MOS pairs: 15 from the official test split of each of the 20 satellite/scene groups, fixed seed, no pair used before | evaluation on new sensors and scenes, Sec. 3.8, Tables 14, 15 |

Each entry contains the image names and the random affine ground-truth transformation of the pair.

## Experiments of the second revision (evaluation/revision2/)
| Script | Content | Paper |
|---|---|---|
| `E8_guarded_rough_ransac.m` | guarded one-to-one rough consensus, top-3 candidates (decided on validation pairs) | Sec. 2.5, Table 10 |
| `E9_fine_alignment.m` | fine alignment, first version, on the test pairs | Table 10 |
| `E10_osdataset_heldout.m` | frozen method and all baselines on 424 OSdataset pairs; test-pair runs of the final method and of the deep-learning baselines | Tables 4, 5, 12 |
| `E11_phase_coherence_localization.m` | localization analysis on 100 OSdataset validation-split pairs (no change to the method) | Sec. 3.1.1 |
| `E12_localisation_aligned_data.m` | choice of the Stage 5 window and its adoption on 150 SEN1-2 pairs (rules fixed in advance) | Sec. 2.7.5 |
| `E18_phase_properties.m` | verification of Propositions 1 and 3 | Sec. 3.7, Table 13, Fig. 6 |
| `E19_ablation_phase.m` | five criteria of the fine alignment on the same Stage 4 estimates | Sec. 3.3.3, Table 11 |
| `E20_tables_test120.m` | collects all results on the 120 test pairs | Tables 4, 5, 10 |
| `E21_figures.m` | Fig. 3 | Fig. 3 |
| `E22_final_ablation.m` | single-variable ablation of the final method (A1-A9); \|NCC\| and mutual information as fine-alignment criteria | Sec. 3.3.1, Table 7, Table 11, Fig. 4 |
| `E23_cmpc_vs_mi.m` | four predictions fixed in advance (`E23_predictions.txt`): cross-modal coherence vs. mutual information at correspondence level and in the pipeline; progressive refinement on the second validation set | Sec. 3.3.1, 3.3.3, 3.7, Table 13, Fig. 6 |
| `E24_warp_magnitude.m` | success rate against the size of the synthetic warp (existing results only) | Sec. 4.3, Fig. 7 |
| `E25_final_checks.m` | confirmation of Stage 5 on 150 new SEN1-2 pairs; split variants A5a, A5b, A8a, A8b; parameter sweeps of the final method; misalignment of the original pairs; spatial overlap; checks of the propositions | Sec. 3.1.2, 3.3.1, 3.3.3, 3.4, 3.7; Tables 7, 11; Figs. 4, 5 |
| `fix_fig_E23_profiles.m`, `fix_fig_E24_warp.m` | Figs. 6 and 7 from the saved E23 and E24 results | Figs. 6, 7 |

E22 and E23 call `phaseCoherenceRegistrationE22.m` and `fineSimilarity2.m` (in `functions/`), which add the |NCC| and mutual-information criteria; the method itself is unchanged. `paper_results/revision2/E23_predictions.txt` records the E23 predictions with the time they were written, before any E23 result existed.

E3-E7 and E13-E16 are earlier diagnostic experiments of the revision (reliability of the per-image coherence,
hypothesis selection, OS-SIFT behaviour); they are included for completeness. All scripts start with a
configuration block: set the dataset folder (`cfg.baseDir`) and the working folder before running. Every script
saves each pair result separately and can be stopped and restarted.

## Final evaluation of the third revision (E26-E28)
| Script | Content | Paper |
|---|---|---|
| `evaluation/E26_recheck_baselines.m` | check of all baseline implementations on the 130 validation pairs only: order of the returned matches, self-test on an optical image and its warped copy, choice of the estimator of each baseline by a rule fixed before the run | Sec. 3.1.3 |
| `evaluation/E27_final_experiments.m` | frozen final method and the five conventional baselines (corrected code) on the 120 test pairs, the 300 3MOS pairs and the 424 OSdataset pairs; strict ablation of the guards; Stage 5 criteria on OSdataset | Sec. 3.1.3, 3.3.1, 3.3.3, 3.8; Tables 4, 5, 7, 11, 12, 14, 15 |
| `evaluation/deep_learning/run_redfeat_E26.py` | ReDFeat with the corrected branch order on the 120 test pairs and the 424 OSdataset pairs (Google Colab) | Tables 4, 5, 12 |
| `evaluation/deep_learning/run_redfeat_E27.py` | the same for the 300 3MOS pairs and the 130 validation pairs | Tables 14, 15 |
| `evaluation/deep_learning/run_dl_E27.py` | LoFTR, XoFTR and MINIMA-RoMa on the 300 3MOS pairs and the 130 validation pairs; uses the matcher functions of `run_dl_E10.py` (same folder) | Tables 14, 15 |

E27 uses `functions/phaseCoherenceRegistrationE27.m` (the final method with switches for the ablation only) and
`baselines/guardedRansac.m` (the guarded consensus of Stage 3, applied to the baselines when E26 selected it).
The protocol of E27 is written to `E27_protocol.txt` before any result is computed.
The results are in `paper_results/revision3/` (`E27_results.mat`, `E28_results.mat` and the text reports
`E26_report.txt`, `E27_report.txt`, `E28_report.txt`); every number of Tables 4, 5, 12, 14 and 15 can be
recomputed from the two `.mat` files.

**Corrections.** `baselines/runOSSIFTWrapper.m` was corrected in E26 (the order of the returned optical and
SAR matches), and ReDFeat is now run with the branch order of the authors' code (optical image to branch 1, SAR image
to branch 2) and the authors' evaluation settings.
All affected baseline results were recomputed (Sec. 3.1.3).

## Datasets
The benchmarks are public and are **not** redistributed here: sar2opt, SEN1-2, WHU-SEN-City, the GF3 and
Radarsat subsets of 3MOS (and 300 further 3MOS pairs, Sec. 3.8), and OSdataset (see Section 3.1.1 of the paper for the references).
The SEN1-2, WHU-SEN-City and OSdataset images were taken from the SOPatch collection
(Xu et al. 2023, https://doi.org/10.1016/j.jag.2023.103433).

## Baselines
RIFT, RIFT2, OS-SIFT, MS-HLMO and HOPC are run with the authors' public code (download from the original
repositories cited in the paper); `baselines/` contains only our wrappers and the common RANSAC estimator.
The deep-learning baselines (ReDFeat, LoFTR, XoFTR, MINIMA-RoMa) were run with the official pretrained weights
on Google Colab (NVIDIA Tesla T4). The OS-SIFT wrapper and the ReDFeat scripts in this repository are the
corrected versions used for the results of the revised paper. The Colab scripts write the raw
correspondences; MATLAB applies the estimator selected in E26 to them.

## Citation
Please cite the paper if you use this code (citation will be updated after publication).

## License
MIT License for our code (see `LICENSE`). Files adapted from other authors keep their original license and credits,
which are stated in the header of each such file.
