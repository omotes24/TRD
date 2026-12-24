# Scripts as they were run

These scripts produced the stored results of the main evaluation and of Appendices A to L. They are kept as they were run, so that every number can be traced to the code behind it. They are not a tidy tool: they expect our project directory. For TRD itself, use `../trd/` and `../scripts/run_trd.py`; the experiments of Sections 6.2 to 6.5 and of Appendices I.1, I.2 and M to P have clean scripts in `../analyses/`.

Three things were changed for this repository: the project directory is read from `$TRD_ROOT`, the name of the server was removed, and the method is called by its present name.

## Layout

`$TRD_ROOT/code/` holds the files of this directory together with those of `../prior_detectors/` and `../denoisers/` (the scripts import each other by file name). Besides, the project directory holds `ckpt/` (checkpoints), `data/npy/` (uint8 arrays, `../data_prep/`), `ext/` (third-party code: `edm`, `edm2`, `improved-diffusion`, `guided-diffusion`, `gepc_repo`, DiT) and `runs/` (output). Most scripts take the number of the GPU as the first argument; the header of each script lists its stages.

Scripts that evaluate on test images were run once; they stop if their output exists. The headers cite our working notes (`PROTOCOL_*.md`, with addenda A, B, ...), which are not part of the repository.

## What each script computed

Results are named by their path under `../results/`. Tables and figures are those of the paper.

| scripts | experiment | results | in the paper |
|---|---|---|---|
| `sx_t_sets`, `sx_t_extract`, `sx_t_cfs`, `sx_t_eval` | the confirmation split: index lists, descriptors, CFS on the same images, evaluation | `main/testd.json`, `main/testd_pairs.json`, `main/testd_sets.json` | Tables 17 and 19 |
| `sx_r_sum` | the test split: all scores tabulated from the stored per-image values | `main/sum_tra.json`, `main/sum_tra_pairs2.json` | Tables 1, 3, 17, 20 and 21 |
| `sx_t1_time`, `sx_t2_time` | seconds per image of every detector on one GPU | `main/t1time.json`, `main/t2time.json` | Table 17; Appendix B |
| `sx_r_eq`, `sx_r_eqsum` | equivariance defect of the outputs of the denoisers | `main/eqsum.json` | Table 5 |
| `sx_r_mv` | discriminability and displacement of the seven symmetries | `main/mv2.json` | Tables 1 and 14 |
| `sx_r_blk`, `sx_r_blkslim` | discriminability of transformed training images, by block | `main/blkslim.json` | Figure 8 |
| `sx_s2_prof` | mean amplitude of every block | `main/prof5.json` | Figure 9 |
| `sx_r_dev`, `sx_r_devsum`, `sx_r_slim` | development images: every symmetry, group of symmetries and other transformation as the reference | `main/devslim.json` | Tables 1, 8, 9 and 14 to 16 |
| `sx_m_sig`, `sx_m_col`, `sx_m_enc`, `sx_m_sum` | design candidates: noise level of the pass, color transformations, a further descriptor | `main/summary_m.json`, `main/col_ids.json`, `more/summary_m.json` | Tables 11 and 15 |
| `sx_ae_chain` | from CFS-kNN to TRD in single steps | `addenda/chain.json` | Table 10 |
| `sx_ae_valpairs` | the development scores pair by pair | `addenda/valpairs.json` | Table 12 |
| `sx_af_prep`, `sx_af_run`, `sx_af_eval` | 20 pairs with OOD datasets that had not been used (image lists: `../splits/unused_pairs/`) | `addenda/af.json` | Table 13 |
| `sx_ad_eig` | EigenScore with 2 and with 20 repetitions | `addenda/ad_eval.json` | Appendix B, text |
| `sx_ag` | the benchmark and the shared diffusion models of published tables | `addenda/ag_eval.json` | Tables 22 and 28 |
| `sx_ah` | the transposition-only readout rule on two earlier models | `addenda/ah_cat.json`, `addenda/bundle1.json` | Table 28 |
| `sx_u_data`, `sx_u_extract`, `sx_u_cfs`, `sx_u_bl`, `sx_u_bl_eval`, `sx_u_eval`, `sx_u_time`, `sx_u_amp`, `sx_u_paper` | ImageNet-1K at 256x256 with ADM: arrays, descriptors, CFS, three more detectors, evaluation, time, amplitudes | `main/u256.json`, `main/u256_amp.json` | Table 23, Figure 10 |
| `sx_t_g256_data`, `sx_t_g256`, `sx_t_g256_cfs`, `sx_t_g256_eval` | LSUN bedroom at 256x256, with controls of the image history | `more/g256.json` | Table 24 |
| `sx_ab` | LSUN cat and LSUN horse at 256x256 | `more/ab_cat.json`, `more/ab_horse.json` | Tables 25 and 26 |
| `sx_ac` | three DDPM models at 256x256 with the transposition-only readout rule | `more/ac_*.json` | Table 27 |
| `sx_v_extract`, `sx_v_eval` | DiT-XL/2 on ImageNet-1K | `more/v_e1.json` | Tables 18 and 29 |
| `sx_w_make_net`, `sx_w_extract`, `sx_w_eval` | U-ViT-S/2 on CIFAR-10 (`sx_w_make_net` writes the network from the sources of its authors) | `more/w_eval.json` | Tables 18 and 29 |
| `sx_y3` | EDM2-XS on ImageNet-512 (latent space) | `more/y3_e1.json` | Tables 18 and 29 |
| `sx_y2` | exits of the transformers | `more/y2_*.json` | Table 30 |
| `sx_aa_cfs` | CFS on the latent-space models | `more/aa_*.json` | Table 31 |
| `sx_y6_time` | seconds per image of the transformers and of the latent U-Net | `more/y6_*.json` | Appendix G, text |
| `sx_z_rot`, `sx_z_rot2`, `sx_z_rot3`, `sx_z_rot4` and their `_eval`, `_sum` | rotations by any angle: bilinear, Fourier, masked by a disc, exact | `more/rot.json`, `more/rot_checks.json` | Tables 32 and 33, Figure 11 |
| `sx_y1` (training: `../denoisers/train.py --transp_frac`) | FashionMNIST denoisers trained with a share of transposed images | `more/y1_eval.json` | Table 37 |
| `sx_y5` | covariate shift: ImageNet-C, ImageNet-R, ImageNet-V2, CIFAR-10-C | `more/y5.json`, `more/y5_c10.json` | Table 38 |
| `sx_y4` | the proposition of Appendix A.8 as a predictor | `more/y4_summary.json` | Table 39 |
| `rv_dev_extract`, `rv_dev_score`, `rv_dev_show` | the distance and the reference distance between pixels, between denoiser outputs and at every block; simpler forms | `rv/score_<key>.json` | Tables 2, 40, 41, 44 and 46 |
| `rv_dev_random` | the same score with permuted weights | `rv/random_<key>.json` | Tables 2 and 42 |
| `rv_test_forms`, `rv_test_bank_small` | simpler forms and the size of the bank on the test split | `rv/test_forms.json`, `rv/test_bank_small.json` | Tables 44 and 45 |
| `sx_ai` | five redraws of the evaluation images | `rv/ai_eval.json` | Table 47 |

Further result files: `main/trd_pairs_test.json`, `main/cfs_pairs_test.json`, and `main/prior_pairs_test.json` (every pair of the test split), `main/fullval.json` (val1 and val2 with the full bank), `main/blkrule.json` (the readout rule with the transposition alone), `main/bench.json` and `main/sum_pass.json` (time of the truncated and of the whole pass), `main/fig_tra.json` (histograms of the scores), `addenda/published.json` (values copied from published tables).

Shared modules: `sx_m_trd_score.py` (the scoring functions; `../trd/score.py` is a rewrite of it), `sx_y_lib.py` (readout and exit rules, scores, bootstrap), `admwrap.py` (ADM), `hfwrap.py` (`diffusers` models), `hr_data.py` (images at 256x256).

## Names in these scripts

| here | in the paper |
|---|---|
| unit, unit of length, `tau` | reference distance |
| no unit, `none` | no reference |
| `f`, `z` | the descriptors f_1, f_2 |
| `U`, `X` | the readout block b_1, the exit block b_2 |
| `d_f`, `d_z`, `d_g` | d_1, d_2, d_j |
| `test2-`, `testd-`, `testc-`, `af-` | test split, confirmation split, second set of test images, the 20 unused pairs |
| `devall-`, `sel-`; `fresh-` | val1 (ID; OOD); val2 |
