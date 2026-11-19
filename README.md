# SAR-Optical Image Registration with Phase-Coherence Weighting and Progressive Descriptor Refinement

MATLAB implementation and evaluation code for the paper

> I. Hosen, X. Shi, Z. U. Rehman, "SAR-Optical Image Registration via Stability Weighted Phase Coherence and
> Spectral Graph Matching", *Multimedia Tools and Applications* (under review).

The method is training-free and runs on a CPU. It estimates a global affine transformation between a SAR and an
optical image in four stages: (1) log-Gabor decomposition, stability-weighted phase coherence and Harris keypoints;
(2) hybrid MIM + spectral-graph descriptor and matching; (3) guided expansion and confidence-guided RANSAC;
(4) (4) progressive descriptor refinement, which re-estimates the final transformation from descriptor matches selected through shrinking gates (8, 5, 3 px).

## Requirements
- MATLAB R2023b or later (tested on R2023b)
- Image Processing Toolbox, Computer Vision Toolbox, Statistics and Machine Learning Toolbox
- No GPU and no training data are needed

## Repository structure
```
functions/        the proposed method (main entry point: phaseCoherenceRegistration.m)
evaluation/       ground-truth evaluation, second validation set, experiments E1/E2
figures/          script that produces Figs. 2-5 of the paper from the result files
pairlists/        the exact validation and test pairs with their ground-truth affine transformations
paper_results/    summary tables of the results reported in the paper (Tables 4-9)
baselines/        wrappers only - the baseline codes must be downloaded from their authors (see below)
demo_register_pair.m   register one image pair
```

## Quick start
```matlab
addpath(genpath('functions'));
Is = imread('sar.png');  Io = imread('optical.png');
prm = struct('useHarris', true, 'expandRadius', 2, 'alpha', 0.35, 'beta', 0.65, 'tauW', 0.30, 'inlierThresh', 3.0);
r = phaseCoherenceRegistration(Is, Io, prm);
disp(r.tform.A)          % estimated affine transformation (SAR -> optical)
```
or run `demo_register_pair.m`.

## Datasets
The five benchmarks are public and are **not** redistributed here:
sar2opt, SEN1-2, WHU-SEN-City, and the GF3 and Radarsat subsets of 3MOS (see the references in Section 3.1.1 of the paper).
`pairlists/PairList.mat` and `pairlists/PairList2.mat` list the pairs used in the paper together with the random affine
ground-truth transformation of each pair (seeds 2026 and 2027). Set the dataset root folder at the top of
`evaluation/Evaluate_GT.m` (variable `cfg.baseDir`) before running.

## Reproducing the results
1. Download the datasets and set `cfg.baseDir` in `evaluation/Evaluate_GT.m`.
2. Run `evaluation/Evaluate_GT.m` (test set, Tables 4, 5 and 7).
3. Run `evaluation/Evaluate_Val2.m` (second validation set, Table 8).
4. Run `evaluation/E2_ransac_iterations.m` (Table 9).
5. Run `figures/make_all_figures.m` (Figs. 2-5).
6. The numbers reported in the paper can be checked directly in `paper_results/` without rerunning the code.

## Baselines
RIFT, RIFT2, OS-SIFT, MS-HLMO and HOPC are run with the authors' public code (download from the original
repositories cited in the paper); `baselines/` contains only our wrappers and the common RANSAC estimator.
The deep-learning baselines (ReDFeat, LoFTR, XoFTR, MINIMA-RoMa) were run with the official pretrained weights
using `evaluation/run_dl_matchers.py` on Google Colab (NVIDIA Tesla T4).

## Citation
Please cite the paper if you use this code (citation will be updated after publication).

## License
MIT License for our code (see `LICENSE`). Files adapted from other authors keep their original license and credits,
which are stated in the header of each such file.
