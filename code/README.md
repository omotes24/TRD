# TRD: code and data

Code and data of the paper "TRD: Transposition-Relative Distance for Out-of-Distribution Detection with Diffusion Models". Sections, tables, and figures are numbered as in the paper.

| purpose | where |
|---|---|
| read the method as code | `trd/score.py` (Section 5.3), `trd/descriptors.py`, `trd/readout.py`, `trd/blocks.py` (Section 5.2) |
| compute TRD scores | `scripts/run_trd.py` ([Running TRD](#running-trd)) |
| repeat the experiments of Sections 6.2 to 6.5 | `analyses/` ([Experiments](#experiments)) |
| get the numbers, tables, and data figures of the paper (seconds, no GPU) | `python tables/make_tables.py --show` ([Numbers, tables, and figures](#numbers-tables-and-figures)) |
| see the scripts behind the main evaluation and Appendices A to L | `as_run/`, `prior_detectors/` |

```
trd/                     reference implementation (Section 5; Algorithm 1 in Appendix B)
  models.py              the five denoisers as D(y, sigma)
  blocks.py              the blocks of a denoiser in forward order; the exit rule
  descriptors.py         one truncated forward pass -> f_1 (readout block b_1) and f_2 (blocks 1..b_2); the eight symmetries
  readout.py             discriminability of the symmetries at every block; the readout rule
  score.py               the bank, d_j, the reference distances, the score s(x); AUROC, FPR95
scripts/run_trd.py       TRD for one ID dataset, one noise seed, and one split
scripts/readout_rule.py  the readout block b_1: from the stored discriminabilities, or measured anew
scripts/self_test.py     the pipeline on a toy network and made-up images (CPU, seconds)
analyses/                the experiments of Sections 6.2 to 6.5 and of Appendices A.4, I, and L to P
tables/                  every number, table, and data figure of the paper, written from results/
results/                 the stored results
splits/                  image lists of every split
configs/                 checkpoint, training array, b_1 and b_2 of each ID dataset; the blocks that CFS reads
denoisers/               architecture and training script of the denoisers trained by us (FashionMNIST, CIFAR-10)
data_prep/               scripts that built the image arrays
data/synthetic.npz       the synthetic OOD images (uniform noise, constant color)
prior_detectors/         the prior detectors, as used
as_run/                  the scripts of the main evaluation and of Appendices A to L, as used
```

## What TRD computes

An image passes once through a frozen denoiser, with a little noise (sigma_1 = 0.01, the same noise image for all images of a noise seed), and the pass stops at the exit block b_2. Two descriptors are read: f_1(x), the spatial mean and standard deviation of every channel at the readout block b_1, scaled to unit length, and f_2(x), the amplitude of every block 1..b_2, standardized over the training images. For the training images x_i,

    r_j(x, i) = |f_j(x) - f_j(x_i)|          distance from the input to the training image
    tau_j(i)  = |f_j(T x_i) - f_j(x_i)|      reference distance: from the training image to its transposed copy (T swaps rows and columns)

and r_j / tau_j is the transposition-relative distance. The score averages its logarithm over the training images i_1, i_2, ... in increasing order of r_j:

    s(x) = d_1 B_1(x) + d_2 B_2(x),    B_j(x) = - sum_k w_k log( r_j(x, i_k) / tau_j(i_k) ),    w_k = (1/k) / (1 + 1/2 + ... + 1/N)

d_j is the dimension in which the descriptors f_j of the training images spread, estimated from the bank. Higher means more in-distribution. No detector is trained, no OOD data are used, and the input is never transposed. "No reference" is the same formula with tau_j(i) = 1 for all i. `trd/score.py` and `trd/descriptors.py` state every detail (bounds before logarithms, standardization, the estimate of d_j).

With the descriptors at hand, only the score is needed:

```python
from trd.score import TRD
bank = TRD(F1b, F2b)                    # training images: F1b [N, 2, 2C], F2b [N, 2, b_2]; second axis: as they are, transposed
s = bank(F1q, F2q)                      # inputs; higher = more in-distribution
s0 = bank(F1q, F2q, reference=False)    # no reference
```

## Requirements

Python 3 with the packages of `requirements.txt`. The paper used PyTorch 2.5.1 (CUDA 12.1, cuDNN 9.1) on RTX 2080 Ti GPUs, with the denoisers under fp16 autocast (`--fp32` turns this off). The checkpoints need third-party code on `PYTHONPATH`, which is not included:

| kind | needed for | code |
|---|---|---|
| `edm` | CIFAR-10; the denoisers trained by us (SongUNet) | the EDM code (`torch_utils`, `dnnlib`, `training`) |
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
| FashionMNIST | `fmnist` | trained by us (`denoisers/`) | `unet.enc.8x8_block1` (9) | `unet.dec.16x16_block2` (25) |

The public checkpoints are used unchanged; save them under the file names of `configs/models.json`. The block numbers count from the input, as in the paper. b_1 was chosen by the readout rule (Section 5.2; Appendix B, "Readout rule": 5,000 training images against a bank of 10,000, noise seed 0) and is given here as configuration. `results/readout_rule/<key>.json` holds the discriminabilities A[b][R][symmetry] of every block; `python scripts/readout_rule.py` recovers b_1 from them for all five ID datasets, and with `--model` it measures them anew. b_2 follows from b_1 by the exit rule; `scripts/run_trd.py` checks both blocks against the configuration.

`denoisers/train.py` trains the FashionMNIST denoiser and the two CIFAR-10 denoisers of Section 6.4 and Appendix I.2; its header gives the commands. TRD uses the EMA weights (`final.pt`). The weights are not included because of their size, and a model trained anew will not have identical weights.

## Data

Every image set is a uint8 array `<name>.npy` of shape [N, 32, 32, 3], [N, 64, 64, 3], or [N, 32, 32] (FashionMNIST tier). The splits refer to rows of these arrays.

| arrays | script |
|---|---|
| CIFAR-10, CIFAR-100, SVHN, CelebA, Textures, Tiny ImageNet, the LSUN and ImageNet sets of CSI, ImageNet 32x32, Places365, MNIST in three channels (32x32) | `data_prep/prep_data.py` |
| 28x28 FashionMNIST, MNIST, KMNIST, Omniglot (evaluation), notMNIST | `data_prep/prep_gray.py` |
| their 32x32 versions `g32_*` (zero-padded by 2 pixels) | `data_prep/make_g32.py` |
| ImageNet-64 (test, `in64_imagenet_train10`), SSB-hard, NINCO, iNaturalist, Textures, OpenImage-O (OpenOOD v1.5 lists), Places365, CelebA at 64x64 | `data_prep/prep_in64.py` |
| OOD datasets of val1 at 32x32, 64x64, and grayscale (STL-10, GTSRB, Flowers-102, MNIST, EMNIST Letters, grayscale CIFAR-10 / SVHN / GTSRB) | `data_prep/prep_newood.py`, `data_prep/prep_eurosat.py` |
| further OOD datasets of val1 (Pets, Caltech-101, Food-101, FGVC-Aircraft, Imagenette, Rendered SST2, Kuzushiji-49, Semeion) | `data_prep/prep_newood3.py` |
| OOD datasets of the 20 unused pairs (`af32_*`, `af64_*`) | `as_run/sx_af_prep.py` |
| synthetic sets `synth_noise`, `synth_const`, `g32_synth_noise`, `g32_synth_const` (5,000 images each) | `data/synthetic.npz` |

The scripts read and write under `$TRD_DATA_ROOT` (arrays in `$TRD_DATA_ROOT/npy`); some datasets must be downloaded beforehand (paths in the scripts). To unpack the synthetic sets:

    python -c "import numpy as np; z = np.load('data/synthetic.npz'); [np.save(f'{k}.npy', z[k]) for k in z]"

## Splits

`splits/<split>/<key>.json` is a list of rows `[set name, array name, row indices, transform]`; the first row is the ID set. The transform is `none`, or `vflip` / `hflip` for the vertically / horizontally flipped ID images. The set names keep the prefixes under which the splits were stored:

| folder | in the paper | prefix | images per set |
|---|---|---|---|
| `val1` | val1: OOD datasets that are not evaluated with the same ID dataset | `devall-` (ID), `sel-` (OOD) | 1,000 to 2,000 |
| `val2` | val2: held-out images of the evaluation OOD datasets | `fresh-` | 1,000 (2,000 for FashionMNIST) |
| `test` | test | `test2-` | 500 |
| `confirmation` | confirmation: drawn after the method was fixed | `testd-` | 500 |
| `second_test` | the second draw of test images (Appendix N) | `testc-` | 500 (FashionMNIST: 391 to 500) |
| `unused_pairs` | the 20 pairs with OOD datasets not used before (Appendix B) | `test2-` (ID), `af-` (OOD) | 500 |

The natural OOD sets of the paper are the rows without `__` and without `synth`. The bank is fixed by `trd.descriptors.bank_indices` (all training images up to 50,000; 10,000 for ImageNet-64); experiments on val1 and val2 use the 5,000 images of `trd.descriptors.dev_bank_indices`.

## Running TRD

`python scripts/self_test.py` runs the pipeline on a small random network and made-up images and checks the score against the equations of Section 5.3; it needs no checkpoint, no data, and no GPU. For an ID dataset of the paper:

    export PYTHONPATH=<EDM or EDM2 code>:<improved-diffusion>:$PYTHONPATH
    python scripts/run_trd.py --model edmc10 --seed 0 --split splits/test/edmc10.json \
           --data <directory of the arrays> --ckpt <directory of the checkpoints> --out runs

The script lists the blocks, extracts the descriptors of the bank (as it is and transposed) and of every set, scores them, and writes `runs/edmc10_s0_test.json` with the AUROC and FPR95 of every pair, with the reference distance and without it, and the means over the natural OOD sets. The paper averages noise seeds 0, 1, and 2.

## Experiments

The scripts of `analyses/` stand on `trd/` and need the same arrays and checkpoints. Each takes `--data DIR --ckpt DIR --out DIR`; those marked with a star run once per ID dataset (`--model <key>`) and, where a summary is named, once more with `--summary` after all five. Most take one to six minutes per ID dataset on one RTX 2080 Ti; `denoiser_outputs.py` takes longer (40 complete passes per image). The header of each script says what it computes and what its output holds.

| script | experiment | output | in the paper |
|---|---|---|---|
| `relative_distance.py` * (summary) | where ID images, OOD images, and transformed ID images lie in units of the reference distance; size of the bank; the input's own transposition distance and the reference part | `reference/`: `per_pair.json`, `per_image.npz`, `score_parts.npz`, `transformed_id.npz`, `bank_size.json` | Sections 6.2 and 6.3; Figures 1, 4, and 14; Tables 52 to 57 |
| `other_references.py` * | reference distances made by other symmetries and by maps that are not symmetries of the square | `reference/maps_<key>.json` | Section 6.5; Tables 2 and 58 |
| `nearest_transposed.py` * | the nearest transposed training image as the reference, instead of the image's own copy | `reference/nearest_transposed_<key>.json` | Appendix A.4 |
| `interventions.py --what id-data` * | the ID data of the detector symmetrized | `interventions/id_data_<key>.json` | Section 6.4; Table 34 |
| `interventions.py --what training-data --checkpoint F --name N` | CIFAR-10 denoisers trained on upright or on symmetrized images, with both kinds of ID data (`p00`, `p50`: share of transposed training images 0 and 1/2; `snap_*M`: state after so many million images) | `interventions/training_data_<name>.json` | Section 6.4; Tables 35 and 36 |
| `interventions.py --what weights` * | the weights of the denoiser permuted | `interventions/weights_<key>.json` | Section 6.5; Tables 2 and 43 |
| `cfs_knn_reference.py` * | the distances of CFS-kNN divided by the reference distance | `reference/cfs_knn_<key>.json` | Section 6.5; Tables 2 and 59 |
| `encoders.py --encoder dinov2`, `clip`, or `vgg` `--what development`, `own`, or `test` | the reference distance in the features of public encoders | `reference/encoder*_<encoder>.json` | Section 7; Tables 60 and 61 |
| `denoiser_outputs.py` * (summary) | scores made from the outputs of the denoiser alone | `denoiser_outputs/denoiser_outputs.json` | Tables 48 and 49 |
| `orientation.py` * (summary) | the geometry of orientation in the space of f_1 | `orientation/` | Tables 14, 50, and 51; Figure 12 |
| `reference_examples.py` (CIFAR-10, ImageNet-64, then `--summary`) | training images with a short and with a long reference distance | `reference/examples.npz`, `reference/example_classes.json` | Figure 13 |
| `nearest_classes.py` (after `relative_distance.py`) | the training images nearest to the OOD images that show ID classes | `reference/classes.json` | Table 56 |

For example, the first row for CIFAR-10:

    python analyses/relative_distance.py --model edmc10 --data DIR --ckpt DIR --out runs/reference

## Numbers, tables, and figures

    python tables/make_tables.py --show

writes every number of the text (`numbers*.tex`, LaTeX macros), every table body (`tab_*.tex`, `supp_*.tex`), and the figures that show data (`figs/fig_*.tex`, pgfplots) from `results/` to `runs/tables/`, and prints Tables 1 to 3. `--compare DIR` compares the output with the LaTeX files in DIR. The schematics (Figures 3 and 5 to 7) are drawn by hand; the photographs in Figures 1 and 13 are not included (`reference/examples.npz` holds their row numbers).

| in the paper | table body or figure | results | experiments |
|---|---|---|---|
| Table 1; Tables 14 to 16 | `tab_ref`; `tab_unit`, `tab_ctrl`, `supp_unit_geo` | `main/mv2`, `main/devslim`, `main/sum_tra`, `main/col_ids`, `orientation/` | `as_run/` |
| Table 2 | `tab_space` | `rv/score_*`, `rv/random_*`, `interventions/weights_*`, `reference/maps_*`, `reference/cfs_knn_*` | `as_run/rv_*`, `analyses/` |
| Table 3; Tables 17 and 19 to 21 (all pairs) | `tab_det`; `tab_main`, `supp_pairs_*` | `main/sum_tra`, `main/testd*`, `main/*_pairs_test`, `main/t1time`, `main/t2time` | `as_run/`, `prior_detectors/` |
| Figure 1, Figure 4 | `fig_teaser`, `fig_unit` | `reference/` | `analyses/relative_distance.py`, `other_references.py` |
| Figure 2 | `fig_pull` | none: computed by `tables/two_pixel_figure.py` | |
| Tables 5 to 13; Figures 8 and 9 | `supp_eq`, `supp_models`, `supp_perid`, `supp_chain`, `supp_val1`, `supp_valpairs`, `supp_af`; `fig_blk`, `fig_prof5` | `main/`, `addenda/`, `readout_rule/` | `as_run/` |
| Tables 18 and 22 to 33; Figures 10 and 11 | `tab_gen`, `supp_ag`, `supp_ah`, `supp_u256`, `supp_lsun`, `supp_ab_*`, `supp_ac`, `supp_tf`, `supp_fresh`, `supp_aa`, `supp_rot`, `supp_rotgrp`; `fig_amp256`, `fig_rot` | `more/`, `addenda/`, `main/u256*` | `as_run/` |
| Tables 34 to 36 and 43 | `supp_sympub`, `supp_sym`, `supp_symtrend`, `supp_permref` | `interventions/` | `analyses/interventions.py` |
| Tables 37 to 39 | `supp_interv`, `supp_shift`, `supp_prop` | `more/y1_eval`, `more/y5*`, `more/y4_summary` | `as_run/` |
| Tables 40 to 42 and 44 to 47 | macros; `supp_rv_*` | `rv/` | `as_run/rv_*`, `as_run/sx_ai.py` |
| Tables 48 to 51; Figure 12 | `supp_dsform`, `supp_dsformsig`, `supp_geompos`, `supp_geom`; `fig_geom` | `denoiser_outputs/`, `orientation/` | `analyses/` |
| Tables 52 to 61; Figures 13 and 14 | `supp_unitval`, `supp_unitbank`, `supp_pool`, `supp_mech`, `supp_lose`, `supp_uses`, `supp_maps`, `supp_plug`, `supp_enc`, `supp_enctest`; `fig_tau`, `fig_mech` | `reference/` | `analyses/` |

`as_run/README.md` lists the script behind every file of `results/main`, `more`, `addenda`, and `rv`.

## Checks

`trd/` and `analyses/` are rewrites of the scripts that we ran. We ran them on the GPU for the five ID datasets and compared their output with the stored results. Differences are in AUROC points unless stated; a pair is one ID and one OOD set.

| script | compared | largest difference |
|---|---|---|
| `scripts/run_trd.py` | test split, with and without the reference distance: AUROC of every pair (noise seed 0; SVHN and FashionMNIST: seeds 0 to 2) | 0.021 |
| `scripts/readout_rule.py --model` | discriminability of every block, rank, and symmetry | 0.006 |
| `analyses/relative_distance.py` | AUROC of every pair with and without the reference distance | 0.002 |
| `analyses/other_references.py` | AUROC of every pair with each of the 14 reference distances | 0.023 |
| `analyses/nearest_transposed.py` | mean AUROC | 0.002 |
| `analyses/cfs_knn_reference.py` | AUROC of every pair | 0 |
| `analyses/interventions.py` | mean AUROC, and gains with their 95% intervals; for `training-data`, the two fully trained denoisers | 0.014 |
| `analyses/orientation.py` | AUROC of every pair with the transposition distance alone (SVHN, CelebA, FashionMNIST) | 0.003 |
| `analyses/encoders.py` | AUROC of every pair with each reference distance (DINOv2, `development` and `own`) | 0 |
| `analyses/reference_examples.py` | percentiles of the reference distances | 0.0001 |
| `analyses/denoiser_outputs.py --summary` | AUROC of every form of the score, from the stored outputs of the denoisers | 0 (intervals: 0.04) |

The differences have the size of rounding in half precision. Fed with the new output of `relative_distance.py`, `tables/make_tables.py` writes the same table bodies as from the stored results. From the stored results, it writes exactly the numbers, table bodies, and data figures of the paper.

The banks of CelebA and ImageNet-64 contain a few training images twice. Whether the computed distance of two identical images is exactly zero (and then bounded below by 1e-12 before the logarithm) or a rounding residue depends on the arithmetic. This moves d_2 of CelebA and d_1 of ImageNet-64 by up to 0.09 between runs; the differences above include it.

## Prior detectors

`prior_detectors/` holds the scripts as used; they read the project directory from `$TRD_ROOT` and expect its layout (`as_run/README.md`). All detectors use the denoiser interface of `dgcore.py`.

| script | detector |
|---|---|
| `baselines.py` | DiffPath, GEPC, and EigenScore; `bl_check.py` compares DiffPath and GEPC numerically with the official code |
| `e11_cfs_extract.py`, `cfs_extract_x.py`, `cfs_score.py` | CFS and CFS-kNN (log-SNR 7, `--lam 7`) with the official choice of the blocks (`ct_extract_defs.py`: block names, bank) |
| `nll.py` | NLL: log-likelihood of the probability-flow ODE (`--grid log --steps 64`) |
| `complexity.py` | code lengths for IC: lossless PNG and JPEG2000; IC is the NLL in bits minus the code length |
| `extract.py` | norms of the score estimates for the MSMA-style detector (`--K 20 --smin 0.004 --smax 10 --draws 2 --tfs id --nobands`), which a Gaussian mixture then scores |

TT compares the NLL with its mean over ID images. The script that turned the output of `nll.py`, `complexity.py`, and `extract.py` into the scores of NLL, IC, TT, and the MSMA-style detector is not included; the AUROC and FPR95 of every pair are in `results/main/prior_pairs_test.json`.

## Names in the stored files

The result files and the scripts of `as_run/` and `prior_detectors/` keep the names of the experiments.

| in the files | in the paper |
|---|---|
| `unit`, `tau` (as a key), `T` | with the reference distance made by the transposition |
| `none`, `no unit`, `nounit`, `no orbit` | no reference |
| `f`, `z` | the descriptors f_1, f_2 |
| `U`, `X` | the readout block b_1, the exit block b_2 |
| `d_f`, `d_z`, `d_g` | d_1, d_2, d_j |
| `id`, `hflip`, `vflip`, `transp`, `atransp`, `rot90`, `rot180`, `rot270` | the eight symmetries: identity, left-right flip, vertical flip, transposition, anti-transposition, rotations |
| `MSMA*`; `IC-png`, `IC-j2k`; `CFS (diag)`, `CFS (kNN head)` | MSMA-style; IC (PNG), IC (JPEG2000); CFS, CFS-kNN |
| `A trained`, `RotCls4` | classifiers trained on labelled transformations, which the paper does not use |
| `rshuf` | permuted weights |

Block indices in `results/rv` and `results/interventions` count from 0 (`"U": 20` is block 21). In a few files, the machine name in the timing metadata was replaced by `gpu-server`.
