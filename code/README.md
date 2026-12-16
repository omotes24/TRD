# TRD: code and data

Code and data of the paper "TRD: Transposition-Relative Distance for Out-of-Distribution Detection with Diffusion Models": a reference implementation of TRD, the image lists of every split, the stored results behind the tables and figures, the scripts that prepared the data and ran the prior detectors, and the scripts of the analyses of Section 6.6.

```
trd/                   reference implementation (Section 4; Algorithm 1 in Appendix B)
  models.py            the five ID denoisers as D(y, sigma)
  blocks.py            candidate blocks in forward order; the exit rule
  descriptors.py       one truncated forward pass -> f_1 (readout block b_1) and f_2 (blocks 1..b_2)
  score.py             the bank, d_j, log tau, the score s(x); AUROC, FPR95
scripts/run_trd.py     TRD for one ID dataset, one noise seed and one split
scripts/readout_rule.py  the readout block b_1 of each ID dataset from the stored discriminabilities
configs/models.json    checkpoint, training array, readout block b_1 and exit block b_2 of each ID dataset (table "Model and blocks for each ID dataset")
splits/                image lists of val1, val2, test and confirmation for each ID dataset
data/synthetic.npz     the synthetic OOD images (uniform noise, constant colour)
data_prep/             scripts that built the uint8 image arrays
fashionmnist_model/    architecture and training script of the FashionMNIST denoiser (trained by us)
prior_detectors/       re-implementations of DiffPath, GEPC and EigenScore, checks against the official code, and the CFS runs
analyses/              the scripts of Section 6.6 and Appendix L (other distances, simpler forms, size of the bank), as used
results/               the stored results from which the numbers of the paper were written
```

## What TRD computes

For an image x, one forward pass of a frozen denoiser at sigma_1 = 0.01, with one noise image shared by all images of a noise seed, stops at the exit block b_2. Two descriptors are read: f_1(x), the per-channel spatial mean and standard deviation of the output of the readout block b_1 (normalized to unit length), and f_2(x), the amplitude of every block 1..b_2 (standardized with the upright training images). For each descriptor f_j, the bank stores the descriptors of the training images and their reference distances, the transposition distances tau_j(i) = |f_j(x_i) - f_j(T x_i)|, T the swap of rows and columns. The distance r_j(x, i) from the input to the training image x_i is taken relative to tau_j(i), and the score is

    s(x) = d_1 B_1(x) + d_2 B_2(x),   B_j(x) = sum_k w_k log( tau_j(i_k) / r_j(x, i_k) ),   w_k = (1/k) / (1 + 1/2 + ... + 1/N),

with i_1, i_2, ... the training images sorted by the distance r_j (nearest first) and d_j the intrinsic dimension of f_j estimated from the bank. Higher means more in-distribution. Nothing is trained. With tau_j(i) = 1 for all i, the same formula is the no-reference score. `trd/score.py` and `trd/descriptors.py` state every detail (bounds before logarithms, standardization, the estimate of d_j).

## Requirements

Python 3 with PyTorch (CUDA), NumPy and SciPy. The paper used PyTorch 2.5.1 (CUDA 12.1, cuDNN 9.1) on one RTX 2080 Ti, with the denoisers under fp16 autocast (`--fp32` turns this off). The checkpoints need third-party code on `PYTHONPATH`, which is not included:

| kind | needed for | code |
|---|---|---|
| `edm` | CIFAR-10; also FashionMNIST (SongUNet) | the EDM code (`torch_utils`, `dnnlib`, `training`) |
| `edm2` | ImageNet-64 | the EDM2 code (`torch_utils`, `dnnlib`, `training`) |
| `iddpm` | CelebA | improved-diffusion (`improved_diffusion`) |
| `vpsde` | SVHN | `diffusers` (UNet2DModel) |

The EDM and EDM2 code both define `torch_utils` and `dnnlib`; load the two kinds in separate processes.

## Models

| ID dataset | key | checkpoint (file name in `configs/models.json`) | b_1 (block) | b_2 (block) |
|---|---|---|---|---|
| CIFAR-10 | `edmc10` | EDM, VP / DDPM++, unconditional (EDM release) | `model.dec.8x8_block3` (21) | `model.dec.16x16_block4` (28) |
| SVHN | `l6svhn` | VP-SDE model released with Kamkari et al. (2024) | `up_blocks.2` (10) | `up_blocks.3` (11) |
| CelebA | `dpceleba` | iDDPM model released with DiffPath (Heng et al., 2024) | `output_blocks.3` (21) | `output_blocks.10` (28) |
| ImageNet-64 | `in64` | unconditional EDM2-XS for ImageNet-64 (EDM2 code) | `unet.dec.8x8_block0` (19) | `unet.dec.16x16_block3` (27) |
| FashionMNIST | `fmnist` | trained by us (`fashionmnist_model/`) | `unet.enc.8x8_block1` (9) | `unet.dec.16x16_block2` (25) |

The public checkpoints are used unchanged; save them under the file names of `configs/models.json`. The block numbers count from the input, as in the paper. b_1 was chosen by the readout rule (Section 4.4; Appendix B, paragraph "Readout rule"; 5,000 training images against a bank of 10,000, noise seed 0) and is given here as configuration. `results/readout_rule/<key>.json` holds the discriminabilities A[b][R][symmetry] of every block, and `python scripts/readout_rule.py` recovers b_1 from them for all five ID datasets (and, with the transposition alone, the blocks stated in the appendix). b_2 follows from b_1 by the exit rule (`trd/blocks.py`); `scripts/run_trd.py` checks both block names and numbers against the configuration.

The weights of the FashionMNIST denoiser are not included because of their size. It was trained with

    python fashionmnist_model/train.py --data g32_fmnist_train --out models/fmnist_s --arch s --calib_n 5000 --bs 128 --lr 0.00025 \
           --warm 0.2 --mimg 10 --dropout 0.13 --ema_hl 0.5 --xflip 0 --fp16 1 --seed 0

and TRD uses its EMA weights (`final.pt`). A model retrained this way will not have identical weights.

## Data

Every image set is a uint8 array `<name>.npy` of shape [N, 32, 32, 3], [N, 64, 64, 3] or [N, 32, 32] (FashionMNIST tier). The splits refer to rows of these arrays.

| arrays | script |
|---|---|
| CIFAR-10, CIFAR-100, SVHN, CelebA, Textures, Tiny ImageNet, the LSUN and ImageNet sets of CSI, ImageNet 32x32, Places365, MNIST in three channels (32x32) | `data_prep/prep_data.py` |
| 28x28 FashionMNIST, MNIST, KMNIST, Omniglot (evaluation), notMNIST | `data_prep/prep_gray.py` |
| their 32x32 versions `g32_*` (zero-padded by 2 pixels) | `data_prep/make_g32.py` |
| ImageNet-64 (test, `in64_imagenet_train10`), SSB-hard, NINCO, iNaturalist, Textures, OpenImage-O (OpenOOD v1.5 lists), Places365, CelebA at 64x64 | `data_prep/prep_in64.py` |
| OOD datasets of val1 at 32x32, 64x64 and grey-scale (STL-10, GTSRB, Flowers-102, MNIST, EMNIST Letters, grey-scale CIFAR-10 / SVHN / GTSRB) | `data_prep/prep_newood.py`, `data_prep/prep_eurosat.py` |
| further OOD datasets of val1 (Pets, Caltech-101, Food-101, FGVC-Aircraft, Imagenette, Rendered SST2, Kuzushiji-49, Semeion) | `data_prep/prep_newood3.py` |
| synthetic sets `synth_noise`, `synth_const`, `g32_synth_noise`, `g32_synth_const` (5,000 images each) | `data/synthetic.npz` |

The scripts read and write under `$TRD_DATA_ROOT` (arrays in `$TRD_DATA_ROOT/npy`); some datasets must be downloaded beforehand (paths in the scripts). To unpack the synthetic sets:

    python -c "import numpy as np; z = np.load('data/synthetic.npz'); [np.save(f'{k}.npy', z[k]) for k in z]"

## Splits

`splits/<split>/<key>.json` is a list of rows `[set name, array name, row indices, transform]`; the first row is the ID set. The transform is `none`, or `vflip` / `hflip` for the vertically / horizontally flipped ID images. The set names keep the prefixes under which the splits were stored:

| split (paper) | prefix | images per set |
|---|---|---|
| val1 | `devall-` (ID), `sel-` (OOD) | 1,000 to 2,000 |
| val2 | `fresh-` | 1,000 (2,000 for FashionMNIST) |
| test | `test2-` | 500 |
| confirmation | `testd-` | 500, drawn after the method was fixed |

The natural OOD sets of the paper are the rows without `__` and without `synth`. The training images of the bank are fixed by `trd.descriptors.bank_indices` (all training images up to 50,000; 10,000 for ImageNet-64).

## Running TRD

    export PYTHONPATH=<EDM or EDM2 code>:<improved-diffusion>:$PYTHONPATH
    python scripts/run_trd.py --model edmc10 --seed 0 --split splits/test/edmc10.json \
           --data <directory of the arrays> --ckpt <directory of the checkpoints> --out runs

The script lists the blocks, extracts the descriptors of the bank (upright and transposed) and of every set, scores them, and writes `runs/edmc10_s0_test.json` with the AUROC and FPR95 of every pair, with the reference distance and without it (the no-reference score), and the means over the natural OOD sets. The paper averages noise seeds 0, 1 and 2.

## Agreement with the code that produced the paper's numbers

`trd/` is a rewrite of the scripts we ran, with the same computations. We checked it in two ways.

1. On a small network with the block names of the EDM code and random images, the descriptors of `trd/descriptors.py` (three-channel and grey-scale inputs, a readout block in the encoder and in the decoder, two noise seeds, four transforms) and the scores of `trd/score.py` (with and without the reference distance) are bit-for-bit identical to those of the original code.
2. On the five ID models, on the CPU in fp32 (the stored values were computed on the GPU under fp16 autocast):

| ID dataset | b_1, b_2 as stored | f_1: max abs. difference | f_2: max abs. difference | d_1 (stored) | d_2 (stored) | score: max abs. difference |
|---|---|---|---|---|---|---|
| CIFAR-10 | yes | 2.0e-3 | 3.7e-3 | 13.387 (13.387) | 11.608 (11.608) | 1.4e-3 |
| SVHN | yes | 2.8e-4 | 2.7e-3 | 17.933 (17.933) | 6.461 (6.461) | 9.0e-4 |
| CelebA | yes | 1.6e-4 | 9.8e-4 | 19.655 (19.653) | 11.159 (11.159) | 6.1e-3 |
| ImageNet-64 | yes | 1.2e-3 | 5.9e-3 | 14.447 (14.524) | 9.200 (9.200) | 2.4e-2 |
| FashionMNIST | yes | 4.0e-4 | 2.8e-3 | 11.915 (11.916) | 8.956 (8.956) | 3.1e-3 |

f_1 and f_2: the first 64 bank images (upright and transposed) and the first 64 images of every set of the confirmation split, against the stored descriptors (f_1 compared as unit vectors; the mean absolute value of f_2 per set lies between 0.2 and 13). Score: `trd.score.TRD` built from the stored bank descriptors, on the stored descriptors of the ID images of the test split, against the stored per-image scores (noise seed 0; mean absolute score 4.8 to 29). The same comparison on every set of the test split changes the AUROC of every pair (the 51 pairs of the paper and the five sets of mirrored ID images) by at most 0.014 points (ImageNet-64; at most 0.0012 for the other four), and the means over the natural OOD sets agree to three decimals (95.982, 98.874, 100.000, 87.648 and 99.733 for noise seed 0). The remaining differences come from bank images at almost equal distances, whose order can differ between the CPU and the GPU; with the reference distance, the order matters because their transposition distances differ.

The bank of ImageNet-64 contains two identical training images. Whether their computed distance is exactly zero (and then bounded below by 1e-12 before the logarithm) or a rounding residue depends on the floating-point arithmetic, and one of them is among the 5,000 bank rows of the estimate of d_j; this explains the difference of d_1 from the stored value.

The second check was run before the names in `trd/` were changed to those of the paper (see "Names in the stored files and in the scripts as used"); the first check was repeated after the change.

## Results behind the tables and figures

The numbers of the paper were written by scripts from these files. `results/main` and `results/more` hold the result files of the main experiments and of the further models; `results/addenda` holds those of the later analyses; `results/rv` holds those of Section 6.6 and Appendix L; `results/readout_rule` holds the input of the readout rule. Each file is listed under the tables it feeds; numbers in the text come from the same files. Split names inside the files: `test2` = test, `testd` = confirmation, `devall`/`sel` = val1, `fresh` = val2. In a few files, the machine name in the timing metadata was replaced by `gpu-server`.

| table or figure (caption) | files |
|---|---|
| Comparison with prior methods on five ID datasets | confirmation split: `main/testd.json`; test split: `main/sum_tra.json`; seconds per image: `main/t1time.json`, `main/t2time.json` |
| Other denoisers | `more/v_e1.json`, `more/w_eval.json`, `more/y3_e1.json`, `more/g256.json`, `more/ab_cat.json`, `more/ab_horse.json`, `more/ac_church.json`, `more/ac_bedroom.json`, `more/ac_cat.json`, `main/u256.json` |
| Discriminability and mean AUROC of each symmetry used as the reference distance | `main/mv2.json`, `main/devslim.json`, `main/sum_tra.json` |
| Mean AUROC with the reference distance made by a rotation, for each angle; the same against the angle (figure); reference distances made from several rotations, for each way of rotating | `more/rot.json`, `more/rot_checks.json` |
| Relative equivariance defect of the outputs of the trained denoisers | `main/eqsum.json` |
| Model and blocks for each ID dataset; discriminability of transformed training images, by block | `readout_rule/*.json`, `main/blkslim.json`, `main/blkrule.json`, `main/sum_tra.json` |
| Contributions of the descriptors and of the reference distance; effect of the reference distance per ID dataset on val1 and val2; mean AUROC when the transformation that defines the reference distance is replaced; reference distances made by geometric means over subsets of the symmetries | `main/devslim.json`, `main/sum_tra.json`, `main/sum_tra_pairs2.json`, `main/fullval.json`, `main/col_ids.json` |
| AUROC of the design candidates on val1 and val2 | `main/summary_m.json`, `more/summary_m.json` |
| From CFS-kNN to TRD in single steps | `addenda/chain.json` |
| The reference distance on the OOD sets of val1 | `addenda/valpairs.json` |
| AUROC on 20 pairs not used before | `addenda/af.json` |
| Mean amplitude of each block | `main/prof5.json` |
| AUROC and FPR95 for all 51 pairs on the confirmation split | `main/testd_pairs.json`, `main/testd_sets.json` |
| AUROC for all 51 pairs on the test split; FPR95 for all 51 pairs on the test split | `main/burst_pairs_test.json`, `main/prior_pairs_test.json`, `main/cfs_pairs_test.json` |
| AUROC on the benchmark of published tables, with a diffusion model shared across the ID datasets | `addenda/ag_eval.json`, `addenda/published.json` |
| The two readout rules on three earlier models | `addenda/ag_eval.json`, `addenda/bundle1.json`, `addenda/ah_cat.json` |
| AUROC and FPR95 on ImageNet-1K at 256x256; mean amplitude of each block for the ImageNet-1K model at 256x256 | `main/u256.json`, `main/u256_amp.json` |
| AUROC and FPR95 on LSUN bedroom, on LSUN cat and on LSUN horse; AUROC and FPR95 of three DDPM models with the transposition-only readout rule | `more/g256.json`, `more/ab_cat.json`, `more/ab_horse.json`, `more/ac_church.json`, `more/ac_bedroom.json`, `more/ac_cat.json` |
| AUROC on latent-space models and transformers; exits of the transformers, compared on images not used at that resolution; comparison with CFS on latent-space models | `more/v_e1.json`, `more/w_eval.json`, `more/y3_e1.json`, `more/y2_fresh_dit.json`, `more/y2_fresh_uvit.json`, `more/y2_rules.json`, `more/aa_dit.json`, `more/aa_edm2.json`, `more/y6_dit.json`, `more/y6_uvit.json`, `more/y6_e512.json` |
| Transposition distances and AUROC for models trained on distributions of varying symmetry | `more/y1_eval.json` |
| AUROC of separating covariate-shifted images from ID images | `more/y5.json`, `more/y5_c10.json` |
| Predicting the effect of the reference distance with Proposition A.3 | `more/y4_summary.json` |
| The score of TRD with other distances between images and other reference distances; moving the readout block | `rv/score_<key>.json` |
| TRD with shuffled weights | `rv/random_<key>.json` |
| Simpler forms of TRD | development images: `rv/score_<key>.json`; test split: `rv/test_forms.json` |
| Size of the bank | `rv/test_forms.json` (500 to 50,000 training images), `rv/test_bank_small.json` (50, 100 and 200) |
| Five redraws of the evaluation images | `rv/ai_eval.json` |
| EigenScore with 2 and with 20 repetitions (Appendix B, text) | `addenda/ad_eval.json` |
| Time of the truncated pass (Appendix B, text) | `main/bench.json`, `main/sum_pass.json` |

## Analyses of Section 6.6 and Appendix L

`analyses/` holds the scripts as used; they wrote the files of `results/rv`.

| script | what it computes | output |
|---|---|---|
| `rv_dev_extract.py` | development images (val1, val2; bank of 5,000 training images, noise seed 0), full forward passes: per block the channel means, standard deviations and amplitudes, and the denoiser outputs at sigma = 0.01, 0.1 and 0.5; for the bank images also those of their transposed and mirrored copies | descriptors under `runs/rv/dev/<key>/` |
| `rv_dev_score.py` | the score with the distance and the reference distance taken between pixels, between denoiser outputs and at every block; other reference distances for the pixel distance (the other symmetries, a change of contrast, a shuffled assignment, the distance to the 10th neighbor); simpler forms; the readout block moved | `rv/score_<key>.json` |
| `rv_dev_random.py` | the same score from a network whose weights are shuffled within each tensor | `rv/random_<key>.json` |
| `rv_dev_show.py` | prints `score_<key>.json` | |
| `rv_test_forms.py` | test split, noise seeds 0 to 2, from the stored descriptors of the test evaluation: one descriptor alone, both read up to b_1, the sum without the factors d_j, the larger of the two relative distances; nested random subsets of the bank | `rv/test_forms.json` |
| `rv_test_bank_small.py` | the same for banks of 50, 100 and 200 training images | `rv/test_bank_small.json` |
| `sx_m_burst_score.py` | the scoring functions these scripts import (the code `trd/score.py` was rewritten from) | |

They read the denoisers, the image arrays and the stored descriptors of the main experiments from the project directory `$TRD_ROOT` (layout below) and take `dgcore.py` and `ct_extract_defs.py` from `prior_detectors/`. The scripts behind `rv/ai_eval.json` (five redraws of the evaluation images) are not included.

## Prior detectors

`prior_detectors/baselines.py` re-implements DiffPath, GEPC and EigenScore on the denoiser interface of `dgcore.py`; `bl_check.py` compares it numerically with the official code. `e11_cfs_extract.py`, `cfs_extract_x.py` and `cfs_score.py` ran CFS (log-SNR 7, `--lam 7`, both heads) with its official hook selection. These files are the scripts as used, with the project directory read from `$TRD_ROOT`; they expect that directory's layout (`ckpt/`, `data/npy/`, `ext/` with the third-party code, `runs/`). The scripts of the other five prior detectors (NLL, IC with PNG and JPEG2000, TT, the MSMA-style detector) are not included; their per-pair values are in `results/main/prior_pairs_test.json`.

## Names in the stored files and in the scripts as used

The stored result files and the scripts of `prior_detectors/` and `analyses/` keep the names under which the experiments were run. They correspond to the names of the paper as follows.

| in the files | in the paper |
|---|---|
| `BURST`, `burst` | TRD |
| `unit`, `tau` (as a key) | with the reference distance |
| `none`, `no unit`, `nounit` | the no-reference score |
| `f`, `z` | the descriptors f_1, f_2 |
| `U`, `X` | the readout block b_1, the exit block b_2 |
| `d_f`, `d_z`, `d_g` | d_1, d_2, d_j |

In `rv/score_<key>.json` and `rv/random_<key>.json`, block indices count from 0 (`"U": 20` is block 21).
