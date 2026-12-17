# Generative Augmentation for Long-Tailed Medical Image Recognition

CSCI 2470 final project, Brown University. We study whether generated images help a classifier more than repeated real images at the same per-class quotas, and whether training dynamics can help select synthetic training images.

CODE LINK: https://github.com/22856226/cs2470-final-project

## Datasets

| Dataset | Task | Train | Validation | Test | Role |
| --- | --- | ---: | ---: | ---: | --- |
| PathMNIST-LT | Nine colorectal tissue classes | 11,358 | 10,004 | 7,180 | Matched-copy comparison, filtering, and ablations |
| DermaMNIST-C | Seven dermoscopic lesion classes | 8,215 | 573 | 1,227 | Matched-copy comparison and generation recipe ablation |
| DermaMNIST | Seven dermoscopic lesion classes | 7,007 | 1,003 | 2,005 | Early allocation, checkpoint, and recursive-generation ablations |

[MedMNIST](https://medmnist.com/) supplies the PathMNIST and original DermaMNIST splits. PathMNIST-LT subsamples the PathMNIST training split to create class counts of 5,000, 2,811, 1,581, 889, 500, 281, 158, 88, and 50. The 10,004 Path validation images are split by class into 5,000 development and 5,004 follow-up images. CRC-VAL-HE-7K provides the external Path test images. The [DermaMNIST-C release](https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets) provides lesion-disjoint splits. These dataset releases supply the source images and their usage terms.

## Methods

- **Generation.** Train a class-conditional DDPM on the real training split for 100,000 updates and sample from its EMA weights using 50 DDIM steps. The ordinary pool is sampled from noise with a target class label.
- **Matched augmentation.** Compare real-only training, real-only training with logit adjustment, matched copies of real images, and ordinary synthetic images. The two augmentation arms fill the same per-class quotas. They each add twice the number of real training images, with priority given to the smaller classes.
- **Trajectory-based filtering.** A ResNet-18 probe records target-class probabilities at ten checkpoints during training. Within each class, `drop_hard` removes candidates in both the lowest quarter of mean probability and the lowest half of probability variability. The final classifier trains on real images and a random draw from the remaining candidates. The random comparison uses the same candidate pool, class quotas, and training settings.

Final ResNet-18 classifiers are initialized from scratch and fitted for 6,000 updates. The composite score is the mean of balanced accuracy and the average F1 of the three least frequent training classes. Balanced accuracy is the mean of per-class recall.

## Main results

All values are percentages on real test images. Each cell averages three classifier seeds. The Path synthetic arm averages three classifier seeds for each of three generators.

| Training configuration | Path BA | Path tail F1 | Path score | Derma-C BA | Derma-C tail F1 | Derma-C score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real images only | 77.15 | 63.62 | 70.38 | 66.44 | 66.97 | 66.70 |
| Real images with logit adjustment | 78.49 | 69.28 | 73.89 | 69.44 | 60.84 | 65.14 |
| Matched copies of real images | 73.46 | 58.66 | 66.06 | 66.70 | 66.13 | 66.41 |
| Randomly selected synthetic images | **83.00** | **76.39** | **79.69** | **73.65** | **77.81** | **75.73** |

In the separate Path filtering experiment, each arm adds 20,000 synthetic patches. The mean external test score is **80.58%** with `drop_hard` and **79.39%** with random selection across three matched classifier seeds. The mean paired improvement is **1.18 percentage points**, calculated from unrounded scores. Both pathology validation subsets also show positive mean gains.

## Result files

Scores and score differences in the CSVs are fractions. Multiply by 100 for percentages or percentage-point changes. `added_by_class` records counts in dataset class order, separated by semicolons. A blank field indicates a value absent from the archived source rather than a measured zero.

| Paper comparison | Data files |
| --- | --- |
| Experiment 1, matched copies and generated images | [`matched_copy_fits.csv`](results/paper/matched_copy_fits.csv) |
| Experiment 2 and Appendix B.4, pathology candidate selection | [`filtering_paired.csv`](results/paper/filtering_paired.csv) |
| Appendix B.1, augmentation budgets and class allocation | [`allocation_fits.csv`](results/paper/allocation_fits.csv) |
| Appendix B.2, generator training steps and generations | [`generator_checkpoint_fits.csv`](results/paper/generator_checkpoint_fits.csv), [`recursive_generator_fits.csv`](results/paper/recursive_generator_fits.csv) |
| Appendix B.2, generator quality and sample checks | [`generator_quality_by_tail_class.csv`](results/paper/generator_quality_by_tail_class.csv), [`figure_2_sample_checks.csv`](results/paper/figure_2_sample_checks.csv) |
| Appendix B.3, generation recipes, pool composition, and paired anchor comparisons | [`generation_recipe_fits.csv`](results/paper/generation_recipe_fits.csv), [`generation_pool_backfill.csv`](results/paper/generation_pool_backfill.csv), [`anchor_validation_paired.csv`](results/paper/anchor_validation_paired.csv) |

The first Path validation block preserves paired score differences for the six selection rules. Figure 2 inspection summaries identify paper-reported values where the individual observations are unavailable. The DermaMNIST and DermaMNIST-C results use their respective evaluation splits.

## Reproduction

Run commands from the repository root with Python 3.11 and a CUDA-enabled PyTorch installation for GPU training.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=.

python scripts/prepare_data.py --dataset pathmnist --lt_n_max 5000 --lt_imbalance 100 --seed 0
python scripts/prepare_dermamnist_c.py --download
python scripts/prepare_data.py --dataset dermamnist
```

Train and sample a first-generation pool. The example uses PathMNIST-LT. Repeat on the intended training split with a separate output directory for each generator seed.

```bash
TAG=pathmnist_lt100
python scripts/train_generator.py --data "data/$TAG.npz" \
  --out "runs/$TAG/gen_r1" --steps 100000 --snapshot_every 25000 --seed 0
python scripts/sample_pool.py --gen "runs/$TAG/gen_r1" \
  --out "runs/$TAG/pool_r1.npz" --per_class 20000 --ddim_steps 50 --guidance 1
```

Run the allocation and generator ablations for `pathmnist_lt100` and `dermamnist`.

```bash
python scripts/run_experiment.py --data "data/$TAG.npz" --pool "runs/$TAG/pool_r1.npz" \
  --out "runs/$TAG/exp" --exp exp1 exp2 --seeds 0 1 2
sh scripts/check_steps.sh "$TAG"
sh scripts/round2.sh "$TAG"
```

The archived 100,000-step, twofold-budget, and recursive-comparison rows include additional seeds. Their identities are in the corresponding result CSVs. `scripts/evaluate_synthetic.py` evaluates generated pools against real patches. The recursive workflow trains second-generation models from real data plus selected first-generation images and compares all three pools at the same downstream augmentation budget.

| Workflow | Entry points and input requirements |
| --- | --- |
| Matched-copy comparisons and follow-up Path validation | `scripts/dec6_dynamics.py` prepares candidates, fits probes, and selects candidates. `scripts/dec6_final_trial.py` uses [`configs/dec6_final_protocol.json`](configs/dec6_final_protocol.json). Generate the specified pools and selections before `seal`. In the `lock` stage, enumerate `jobs`, run each `fit`, then `authorize-lock`, `score`, and `freeze-winner`. After `enroll-final`, enumerate and fit the `final` jobs, then run `authorize-test`, `score`, and `report`. |
| Smaller-budget generation recipes | `scripts/dec7_comparison_inputs.py` prepares each arm. `scripts/dec7_comparison_trial.py` fits each dataset, method, and seed, then seals and scores the models. See the [comparison settings](configs/dec7_followup_protocol.json). |
| Larger-budget generation recipes and external Path filtering | `scripts/dec8_full_inputs.py` prepares each candidate block or selected pool. `scripts/dec8_full_trial.py` fits the six recipes and runs `seal`, `score`, and `summarize`. The recipe inputs use the frozen generator, verifier, and pool files identified by checksums in the source. |
| Anchor comparisons and third-generation replay | `scripts/dec6_anchors.py` implements same-class, cross-class, and coverage-guided variants, including the matched anchor controls. `scripts/dec7_comparison_replay.py` prepares the targeted replay chain using `scripts/dec6_replay_weights.py` and `scripts/dec6_recursion.py`. |

Each trainer accepts `--help`. Prepared inputs, trained weights, image pools, and predictions are generated locally under `data/` and `runs/`. The CSVs support recomputing the paper's reported summaries directly. Exact reruns of the original frozen comparisons require the original weights and pools with the checksums specified in their scripts. Training new pools reproduces the procedure with new samples.

## Compute resources

We ran our experiments on NVIDIA GH200 and A100 GPUs.
