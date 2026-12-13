# Grokking in Modular Addition

Grokking is delayed generalization in neural networks. Training accuracy can reach a high level well before accuracy on held-out examples does. This research project studies how network width, weight decay, and training-label noise affect learning on modular addition. The experiments are motivated in part by Capacity Inversion, the possibility that narrower models can outperform wider ones. [Perceived Irreducibility](Perceived%20Irreducibility.pdf)

The model receives two integers, $a$ and $b$, each between 0 and 96 inclusive, and predicts the remainder of their sum modulo 97. The dataset contains all 9,409 ordered input pairs. Experiments 1 and 2 use a 70%/30% train/test split. Experiment 3 uses a separate validation set. All three experiments corrupt only training labels.

## Experiments Overview

**Experiment 1 — Mapping the Grokking Landscape**\
[**View Details**](#experiment-1)

A broad sweep varied network width, weight decay, and training-label noise on modular addition. It measured training behavior, generalization, and Grokking detection across 308 configurations.

**Experiment 2 — Multi-Seed Grokking and Generalization Analysis**\
[**View Details**](#experiment-2)

A focused sweep repeated selected widths and weight-decay strengths across five model seeds per configuration. It tracked Grokking and a separate generalization criterion, and measured how outcomes varied across seeds.

**Experiment 3 — Dynamic Network Expansion**\
[**View Details**](#experiment-3)

Compares fixed-width networks with scheduled expansion and adaptive expansion driven by clean validation accuracy. It measures how changing width during training affects generalization, convergence, and estimated computational cost.

## Repository Structure

```text
.
├── experiment1.ipynb                  # Broad hyperparameter sweep
├── experiment2.ipynb                  # Focused multi-seed sweep
├── experiment3.ipynb                  # Fixed and expanding networks
├── environment.yml                   # Conda/Mamba environment export
├── requirements.txt                  # Python dependency export
├── Perceived Irreducibility.pdf      # Research presentation
├── grokking_experiments1/
│   ├── configurations.json           # Indexed hyperparameter grid
│   ├── datasets/                      # CSVs by label-noise level
│   ├── results.csv                    # One summary row per configuration
│   ├── grokking_landscape.png
│   └── models/model_XXX/
│       ├── model.pt                   # Final PyTorch model weights
│       ├── history.csv                # Metrics by evaluated epoch
│       ├── summary.json               # Configuration, metrics, detection fields
│       └── learning_curves.png        # Full and zoomed accuracy and loss curves
├── grokking_experiments2/
│   ├── configurations.json
│   ├── datasets/
│   ├── results.csv                    # One aggregated row per configuration
│   ├── grokking_landscape.png
│   └── models/model_XXX/
│       ├── seeds/
│       │   ├── seed_42/
│       │   │   ├── model.pt
│       │   │   ├── history.csv
│       │   │   ├── summary.json
│       │   │   └── learning_curves.png
│       │   └── seed_43/ … seed_46/    # Same files for each seed
│       ├── averaged_history.csv       # Mean and sample SD at each evaluated epoch
│       ├── summary.json               # Aggregated metrics and detection counts
│       └── learning_curves.png        # Across-seed learning curves
└── grokking_experiments3/
    ├── configurations.json
    ├── datasets/                      # Fixed train, validation, and test splits
    ├── results.csv                    # One aggregated row per configuration
    ├── grokking_landscape.png
    ├── compute_matched_comparisons.csv # Matched pairs by seed
    ├── compute_matched_summary.csv    # Aggregated paired differences
    └── models/model_XXX/
        ├── seeds/seed_42/ … seed_46/   # Weights, history, summary, and curves per seed
        ├── averaged_history.csv       # Metrics aggregated by evaluation epoch
        ├── summary.json               # Aggregate metrics and per-seed expansion events
        └── learning_curves.png        # Across-seed learning curves
```

Experiments 2 and 3 store individual runs under `seeds/` and aggregates the five runs in each parent model directory.

## Environment Setup

The original setup used Python 3.12, Jupyter, NumPy, Pandas, Matplotlib, and PyTorch 2.10 with ROCm 7.1 on an AMD GPU. The Conda export pins platform-specific builds and an absolute installation prefix. The pip export contains local `file://` references to Conda build artifacts. Both exports include ROCm-specific packages. If adapting the Conda environment, remove the original prefix, resolve build pins for the target platform, and install the appropriate PyTorch build separately. [Conda export](environment.yml) · [Pip export](requirements.txt)

For a fresh setup, use a Python 3.12 virtual environment. The activation command below is for a POSIX shell.

```bash
git clone https://github.com/YuriMatyash/grokking-tests.git
cd grokking-tests
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas matplotlib tqdm jupyterlab ipykernel
```

Install PyTorch for your operating system and hardware. On Linux x86-64, the CPU build can be installed with the command below. For a supported AMD GPU, use the ROCm command that matches your platform and ROCm version. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```bash
python -m pip install 'torch==2.10.0+cpu' --index-url https://download.pytorch.org/whl/cpu
```

Verify the installation from the same environment, then launch JupyterLab and open the relevant notebook with that environment's Python kernel. [Experiment 1 notebook](experiment1.ipynb) · [Experiment 2 notebook](experiment2.ipynb) · [Experiment 3 notebook](experiment3.ipynb)

```bash
python -c "import torch; print(torch.__version__); print('HIP:', torch.version.hip); print('GPU available:', torch.cuda.is_available())"
jupyter lab
```

ROCm uses PyTorch's `torch.cuda` API. The notebooks select `cuda:0` when `torch.cuda.is_available()` is true and otherwise uses the CPU. For a fresh run, set `OUT_DIR` to a new path in the Hyper Parameters cell to preserve the committed outputs. Set `RUN_INDICES` to a list of configuration indices to run a subset. The default `None` selects the full grid.

## Shared Methods

### Dataset generation

In Experiments 1 and 2, each notebook randomly permutes the 9,409 pairs once, then takes the first 6,586 for training and the remaining 2,823 for testing. Every noise condition uses the same split. For a given noise percentage, the notebook rounds that fraction of the training-set size to the nearest integer and selects that many indices from a shared random ordering. It adds a pre-sampled offset from 1 to 96 modulo 97, so every selected label changes to an incorrect target. Higher noise levels include the corrupted examples from lower levels and reuse their replacement labels. The CSVs retain the original targets in `cleanLabel` for evaluation.

### Neural network architecture

`GrokkingMLP` uses one shared `Embedding(97, d)` table for both inputs. Each row is a learned representation of one residue, updated through backpropagation. The width $d$ controls the size of these embeddings and the hidden layers.

| Stage | Per-example shape or operation |
| --- | --- |
| Input | Two integer indices |
| Shared embedding | Two vectors of length $d$, shape $2 \times d$ |
| Concatenation | Flatten to a vector of length $2d$ |
| First hidden layer | Linear $2d \to 4d$, then ReLU |
| Second hidden layer | Linear $4d \to d$, then ReLU |
| Output layer | Linear $d \to 97$ |

The output contains one logit for each possible residue. The predicted class is the index of the largest logit. Including the embedding weights and linear biases, the trainable parameter count is $12d^2 + 199d + 97$. It grows quadratically with width and equals 1,085 at $d = 4$.


### Training methodology

Each epoch shuffles the training examples and processes them in mini-batches. For each batch, the optimizer clears the gradients, the model computes logits in a forward pass, and cross-entropy compares the logits with the training labels at the chosen noise level. Backpropagation computes the gradients, and AdamW updates the parameters. Weight decay is decoupled from the loss gradient in AdamW. The sweep varies its strength while holding the learning rate at 0.001.

At each scheduled evaluation, the notebooks measure performance on the full training and test sets. Experiment 3 also evaluates its separate validation set. Each notebook saves a checkpoint every 1,000 epochs with the model and optimizer states, epoch, configuration, history, and elapsed time. A matching checkpoint restores those values and resumes at the next epoch. Completed runs with matching saved settings are reused, and the resume checkpoint is removed after the final artifacts are saved.

### Evaluation metrics

Each run records six metrics in `history.csv` at each evaluated epoch.

| Metric | Definition |
| --- | --- |
| `trainAccuracy` | Fraction of training predictions matching the labels used for optimization, including corrupted targets. |
| `cleanTrainAccuracy` | Fraction of training predictions matching the original modular-addition targets. |
| `testAccuracy` | Fraction of predictions matching the clean targets on held-out test pairs. |
| `trainLoss` | Mean cross-entropy against the training labels used for optimization. |
| `cleanTrainLoss` | Mean cross-entropy against the original training targets. |
| `testLoss` | Mean cross-entropy against the clean held-out test targets. |

Accuracy records whether the highest-scoring class is correct. Cross-entropy penalizes low probability assigned to the target class, so it can change even when the predicted class stays the same. Together they track changes in both classification and confidence over training.

Each run’s `summary.json` stores the six last-evaluation values in fields with a `final` prefix, such as `finalCleanTrainAccuracy` and `finalTestLoss`. They also record the trainable parameter count (`parameters`) and accumulated elapsed wall-clock time for the run (`elapsedSeconds`), including periodic evaluation and checkpointing.

<a name="experiment-1"></a>

<a name="experiment-1"></a>

## Experiment 1 — Mapping the Grokking Landscape

### Experiment 1 configuration

The first experiment trained one model per configuration using the shared dataset generation, model, training procedure, and evaluation metrics. [Shared methods](#shared-methods)

| Setting | Value |
| --- | --- |
| Network width $d$ | 2, 4, 8, 12, 16, 20, 32, 64, 128, 256, 512 |
| Weight decay | 0 plus six logarithmically spaced values from 0.0001 to 0.2. The four interior values are approximately 0.000457305, 0.00209128, 0.00956352, and 0.0437345. |
| Training-label noise | 0%, 5%, 15%, 25% |
| Optimizer and learning rate | AdamW at 0.001 |
| Batch size | 512 |
| Epochs per model | 10,000 |
| Evaluation | Epoch 1, every 50 epochs, and the final epoch |
| Seeds | 42 for the split, 43 for label corruption (`DATA_SEED + 1`), 42 for model initialization, and `MODEL_SEED + epoch` for shuffling each epoch |

The grid contains 308 configurations, with one run per configuration under the fixed seeding scheme. [Configuration grid](grokking_experiments1/configurations.json)

### Grokking detection methodology

`detect_grokking()` sorts the evaluation history by epoch, discards measurements after $T_2 = 10{,}000$, and keeps the last record for any duplicate epoch. The function then computes the following fields from the remaining evaluations.

| Field | Definition |
| --- | --- |
| `trainConvergenceEpoch` ($t_{\mathrm{train}}$) | First evaluated epoch with `trainAccuracy` at least 0.99 (99%), measured against the labels used for training. |
| `testConvergenceEpoch` ($t_{\mathrm{val}}$) | First evaluated epoch with `testAccuracy` at least `1 - labelNoise / 100`. For example, 15% training-label noise sets the test-accuracy threshold to 85%. |
| `grokkingDelay` ($\Delta t$) | $t_{\mathrm{val}} - t_{\mathrm{train}}$, in epochs, when both convergence epochs are observed. |
| `grokked` | True when both convergence epochs are observed, the delay is at least $T_1 = 200$ epochs, and the validation convergence epoch is at most $T_2 = 10{,}000$. |

If either threshold is never reached within the evaluation window, its convergence epoch and the delay are `null` in JSON (blank in CSV), and `grokked` is false. If both thresholds are reached but the delay is shorter than 200 epochs, the delay is still recorded and `grokked` is false. The summaries also store `trainThreshold` and `testThreshold`.

The notebook uses the held-out test split for periodic validation. Convergence means the first observed threshold crossing in that periodic history. This is an operational definition of delayed generalization based on the chosen thresholds. Establishing an underlying learning mechanism would require separate evidence.

### Results and Grokking landscape

![Grokking Landscape](grokking_experiments1/grokking_landscape.png)

The four panels show 0% and 5% training-label noise on the top row and 15% and 25% on the bottom row. The horizontal axis shows network width $d$ on a base-2 logarithmic scale. The vertical axis shows weight decay on a symmetric logarithmic scale that includes zero. Each panel title gives the number of detections among its completed configurations.

- **Colored circles** mark configurations with `grokked = true`. The shared color bar encodes the delay $\Delta t$ in epochs, with green for shorter delays and red for longer delays.
- **Blank grid positions** indicate completed configurations where the detector returned false by $T_2$.
- **Gray crosses** mark configurations without a completed result. The saved image has none because the results CSV contains all 77 configurations in each panel. [Aggregated results](grokking_experiments1/results.csv)

Model #204 (0% label noise, width 64, weight decay approximately 0.00956) illustrates one detected run.

![Learning curves for Experiment 1 model 204](grokking_experiments1/models/model_204/learning_curves.png)


### Network Capacity vs. Generalization

To investigate the relationship between network capacity, noise memorization, and generalization, we analyzed the final accuracy of all 308 configurations from Experiment 1.

We generated **28 graphs**, covering every combination of 4 training-label noise levels (0%, 5%, 15%, 25%) and 7 weight-decay values.

Each graph compares three accuracy metrics across network widths:

- **Noisy Train Accuracy:** Accuracy against the potentially corrupted training labels, showing how well the model fits the training data, including noise.
- **Clean Train Accuracy:** Accuracy against the original, uncorrupted training labels, showing how well the model learns the underlying mathematical rule.
- **Test Accuracy:** Accuracy on unseen examples, measuring the model's ability to generalize.

A reference line at `100% - label noise` represents the expected noisy-training accuracy of a model that perfectly predicts the original labels without memorizing corrupted targets.

#### Complete Results — All 28 Combinations

![Network Capacity vs. Generalization — All Configurations](grokking_experiments1/capacity_vs_generalization/all_combinations.png)

[**View all 28 individual graphs**](grokking_experiments1/capacity_vs_generalization/) | [**View full-size overview**](grokking_experiments1/capacity_vs_generalization/all_combinations.png)

#### Research Motivation

The goal of this analysis is to investigate whether the relationship between network width and generalization is non-monotonic.

One possible explanation is that smaller networks may learn the underlying mathematical rule without fully memorizing noisy labels, while intermediate-width networks may begin fitting the noise and exhibit reduced generalization. Sufficiently wide networks may be capable of both memorizing noisy labels and learning the underlying rule.

Comparing the three accuracy curves allows us to examine whether changes in generalization coincide with changes in noise memorization.

These observations are exploratory rather than evidence of a causal mechanism. Experiment 1 uses a single model seed per configuration.

**Data source:** [Experiment 1 Results](grokking_experiments1/results.csv)


### Models That Exhibited Grokking

Total models: 48

[Model #12 : Label Noise: 0% | Network Width: 12 | Weight Decay: 0](grokking_experiments1/models/model_012/learning_curves.png)

[Model #20 : Label Noise: 0% | Network Width: 20 | Weight Decay: 0](grokking_experiments1/models/model_020/learning_curves.png)

[Model #56 : Label Noise: 0% | Network Width: 12 | Weight Decay: 0.0001](grokking_experiments1/models/model_056/learning_curves.png)

[Model #64 : Label Noise: 0% | Network Width: 20 | Weight Decay: 0.0001](grokking_experiments1/models/model_064/learning_curves.png)

[Model #100 : Label Noise: 0% | Network Width: 12 | Weight Decay: 0.00045731](grokking_experiments1/models/model_100/learning_curves.png)

[Model #108 : Label Noise: 0% | Network Width: 20 | Weight Decay: 0.00045731](grokking_experiments1/models/model_108/learning_curves.png)

[Model #152 : Label Noise: 0% | Network Width: 20 | Weight Decay: 0.0020913](grokking_experiments1/models/model_152/learning_curves.png)

[Model #188 : Label Noise: 0% | Network Width: 12 | Weight Decay: 0.0095635](grokking_experiments1/models/model_188/learning_curves.png)

[Model #192 : Label Noise: 0% | Network Width: 16 | Weight Decay: 0.0095635](grokking_experiments1/models/model_192/learning_curves.png)

[Model #196 : Label Noise: 0% | Network Width: 20 | Weight Decay: 0.0095635](grokking_experiments1/models/model_196/learning_curves.png)

[Model #200 : Label Noise: 0% | Network Width: 32 | Weight Decay: 0.0095635](grokking_experiments1/models/model_200/learning_curves.png)

[Model #204 : Label Noise: 0% | Network Width: 64 | Weight Decay: 0.0095635](grokking_experiments1/models/model_204/learning_curves.png)

[Model #209 : Label Noise: 5% | Network Width: 128 | Weight Decay: 0.0095635](grokking_experiments1/models/model_209/learning_curves.png)

[Model #212 : Label Noise: 0% | Network Width: 256 | Weight Decay: 0.0095635](grokking_experiments1/models/model_212/learning_curves.png)

[Model #213 : Label Noise: 5% | Network Width: 256 | Weight Decay: 0.0095635](grokking_experiments1/models/model_213/learning_curves.png)

[Model #216 : Label Noise: 0% | Network Width: 512 | Weight Decay: 0.0095635](grokking_experiments1/models/model_216/learning_curves.png)

[Model #217 : Label Noise: 5% | Network Width: 512 | Weight Decay: 0.0095635](grokking_experiments1/models/model_217/learning_curves.png)

[Model #228 : Label Noise: 0% | Network Width: 8 | Weight Decay: 0.043734](grokking_experiments1/models/model_228/learning_curves.png)

[Model #236 : Label Noise: 0% | Network Width: 16 | Weight Decay: 0.043734](grokking_experiments1/models/model_236/learning_curves.png)

[Model #244 : Label Noise: 0% | Network Width: 32 | Weight Decay: 0.043734](grokking_experiments1/models/model_244/learning_curves.png)

[Model #245 : Label Noise: 5% | Network Width: 32 | Weight Decay: 0.043734](grokking_experiments1/models/model_245/learning_curves.png)

[Model #248 : Label Noise: 0% | Network Width: 64 | Weight Decay: 0.043734](grokking_experiments1/models/model_248/learning_curves.png)

[Model #249 : Label Noise: 5% | Network Width: 64 | Weight Decay: 0.043734](grokking_experiments1/models/model_249/learning_curves.png)

[Model #252 : Label Noise: 0% | Network Width: 128 | Weight Decay: 0.043734](grokking_experiments1/models/model_252/learning_curves.png)

[Model #253 : Label Noise: 5% | Network Width: 128 | Weight Decay: 0.043734](grokking_experiments1/models/model_253/learning_curves.png)

[Model #254 : Label Noise: 15% | Network Width: 128 | Weight Decay: 0.043734](grokking_experiments1/models/model_254/learning_curves.png)

[Model #256 : Label Noise: 0% | Network Width: 256 | Weight Decay: 0.043734](grokking_experiments1/models/model_256/learning_curves.png)

[Model #257 : Label Noise: 5% | Network Width: 256 | Weight Decay: 0.043734](grokking_experiments1/models/model_257/learning_curves.png)

[Model #258 : Label Noise: 15% | Network Width: 256 | Weight Decay: 0.043734](grokking_experiments1/models/model_258/learning_curves.png)

[Model #260 : Label Noise: 0% | Network Width: 512 | Weight Decay: 0.043734](grokking_experiments1/models/model_260/learning_curves.png)

[Model #261 : Label Noise: 5% | Network Width: 512 | Weight Decay: 0.043734](grokking_experiments1/models/model_261/learning_curves.png)

[Model #262 : Label Noise: 15% | Network Width: 512 | Weight Decay: 0.043734](grokking_experiments1/models/model_262/learning_curves.png)

[Model #289 : Label Noise: 5% | Network Width: 32 | Weight Decay: 0.2](grokking_experiments1/models/model_289/learning_curves.png)

[Model #292 : Label Noise: 0% | Network Width: 64 | Weight Decay: 0.2](grokking_experiments1/models/model_292/learning_curves.png)

[Model #293 : Label Noise: 5% | Network Width: 64 | Weight Decay: 0.2](grokking_experiments1/models/model_293/learning_curves.png)

[Model #294 : Label Noise: 15% | Network Width: 64 | Weight Decay: 0.2](grokking_experiments1/models/model_294/learning_curves.png)

[Model #296 : Label Noise: 0% | Network Width: 128 | Weight Decay: 0.2](grokking_experiments1/models/model_296/learning_curves.png)

[Model #297 : Label Noise: 5% | Network Width: 128 | Weight Decay: 0.2](grokking_experiments1/models/model_297/learning_curves.png)

[Model #298 : Label Noise: 15% | Network Width: 128 | Weight Decay: 0.2](grokking_experiments1/models/model_298/learning_curves.png)

[Model #299 : Label Noise: 25% | Network Width: 128 | Weight Decay: 0.2](grokking_experiments1/models/model_299/learning_curves.png)

[Model #300 : Label Noise: 0% | Network Width: 256 | Weight Decay: 0.2](grokking_experiments1/models/model_300/learning_curves.png)

[Model #301 : Label Noise: 5% | Network Width: 256 | Weight Decay: 0.2](grokking_experiments1/models/model_301/learning_curves.png)

[Model #302 : Label Noise: 15% | Network Width: 256 | Weight Decay: 0.2](grokking_experiments1/models/model_302/learning_curves.png)

[Model #303 : Label Noise: 25% | Network Width: 256 | Weight Decay: 0.2](grokking_experiments1/models/model_303/learning_curves.png)

[Model #304 : Label Noise: 0% | Network Width: 512 | Weight Decay: 0.2](grokking_experiments1/models/model_304/learning_curves.png)

[Model #305 : Label Noise: 5% | Network Width: 512 | Weight Decay: 0.2](grokking_experiments1/models/model_305/learning_curves.png)

[Model #306 : Label Noise: 15% | Network Width: 512 | Weight Decay: 0.2](grokking_experiments1/models/model_306/learning_curves.png)

[Model #307 : Label Noise: 25% | Network Width: 512 | Weight Decay: 0.2](grokking_experiments1/models/model_307/learning_curves.png)

<a name="experiment-2"></a>

## Experiment 2 — Multi-Seed Grokking and Generalization Analysis

This experiment repeats a focused subset of the first sweep to measure how training and generalization vary across model seeds.

### Experiment 2 configuration

| Setting | Value |
| --- | --- |
| Task | Modular addition modulo 97 |
| Network widths | 12, 512 |
| Weight decay (approx.) | 0.0095635, 0.043734, 0.2 |
| Training-label noise | 15%, 25% |
| Model seeds | 42, 43, 44, 45, 46 |
| Configurations | 12 |
| Training runs | 60 |
| Epochs per run | 10,000 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Batch size | 512 |
| Evaluation | Epoch 1, every 50 epochs, and the final epoch |

The split and corrupted labels stay fixed across all five model seeds for a given noise level. The model seed sets the initialization, and `seed + epoch` sets the mini-batch order for each epoch. The repetitions measure variation from initialization and training order on fixed data. [Configuration grid](grokking_experiments2/configurations.json)

### Training and aggregation

Each configuration trains five models independently. Each seed directory saves the model weights, evaluation history, summary, and learning curves. The parent directory saves a summary and aggregate plot, along with `averaged_history.csv`, which aligns histories by evaluated epoch and records the mean and sample standard deviation for each metric. The parent summary also records the mean and sample standard deviation of each final accuracy and loss metric across all five seeds.

- **Grokking frequency.** `grokkingCount` counts seeds that meet the original rule, and `grokkingRate` divides this count by five.
- **Generalization frequency.** `generalizationCount` counts seeds that reach 95% clean test accuracy, and `generalizationRate` divides this count by five.
- **Convergence times.** For each epoch statistic, the mean and sample standard deviation use only seeds that reached its threshold. Grokking delay uses only seeds with `grokked = true`. Read the reported times alongside the number of seeds that contributed to them. A mean is available from one seed, and a sample standard deviation requires at least two.

### Grokking and generalization detection

Each seed is evaluated with the [original Grokking rule](#grokking-detection-methodology), which uses the 99% training-accuracy threshold, the noise-dependent test threshold, and a minimum delay of 200 epochs within 10,000 epochs.

The second criterion uses clean test accuracy alone, so a seed can qualify without memorizing corrupted training labels. `generalizationEpoch` is the first evaluated epoch with `testAccuracy` at or above 95%. If the threshold is never reached, the epoch is `null` and `generalized` is false. Separating the criteria lets the experiment measure delayed generalization and attainment of a fixed accuracy target independently.

### Experiment 2 Results

![Experiment 2 — Grokking and Generalization Landscape](grokking_experiments2/grokking_landscape.png)

The left and right columns show 15% and 25% training-label noise, respectively. Within each panel, the horizontal axis gives network width and the vertical axis lists the three weight-decay values. Each metric row shares one color scale across both noise conditions.

| Row | Cell value | Color scale |
| --- | --- | --- |
| Grokking Detection Rate | Fraction of seeds that met the original Grokking rule | Purple (0%) to yellow (100%) |
| Mean Grokking Delay | Mean delay in epochs among seeds that met that rule | Green for shorter delays, red for longer delays |
| Generalization Success Rate (95%) | Fraction of seeds that reached 95% clean test accuracy | Purple (0%) to yellow (100%) |
| Mean Generalization Epoch (95%) | Mean first threshold-crossing epoch among seeds that reached 95% | Green for earlier epochs, red for later epochs |
| Final Clean Test Accuracy | Mean final test accuracy across the five seeds, with sample standard deviation in percentage points | Pale yellow (0%) to dark green (100%), based on the mean |

`#N` is the configuration index. In the rate rows, `5/5` means all five seeds met that row’s criterion and `0/5` means none did. In the final-accuracy row, `±` gives the sample standard deviation in percentage points. A gray cell with a dash indicates that no seed qualified for that timing metric. A cross indicates an incomplete configuration. All 12 configurations are complete in the saved figure.

The following rows report the saved results for weight decay 0.2. [Aggregated results](grokking_experiments2/results.csv)

| Training-label noise | Width | Mean final test accuracy | Sample SD (percentage points) | Seeds reaching 95% |
| --- | ---: | ---: | ---: | ---: |
| 15% | 12 | 98.7% | 0.8 | 5/5 |
| 15% | 512 | 92.3% | 6.6 | 5/5 |
| 25% | 12 | 97.2% | 1.3 | 5/5 |
| 25% | 512 | 72.5% | 11.4 | 0/5 |

<a name="experiment-3"></a>

## Experiment 3 — Dynamic Network Expansion

This experiment tests whether increasing network width during training can improve generalization, convergence, or estimated computational efficiency relative to fixed-width training. [Experiment 3 notebook](experiment3.ipynb)

### Experimental methodology

| Method | Description |
| --- | --- |
| Fixed d=12 | Trains at width 12 throughout. |
| Fixed d=32 | Trains at width 32 throughout. |
| Fixed d=128 | Trains at width 128 throughout. |
| Fixed d=512 | Trains at width 512 throughout. |
| Scheduled | Expands along 12 → 32 → 128 → 512 after epochs 2,500, 5,000, and 7,500. |
| Adaptive | Starts at width 12 and advances along the same sequence when clean validation accuracy plateaus below 95%. |

Before the final epoch, Adaptive checks for expansion at each evaluation. It advances one step if the best clean validation accuracy recorded since the last expansion is below 95% and that running best has improved by less than 0.5 percentage points over the preceding 500 epochs. The rule requires a 500-epoch initial warmup, a 500-epoch cooldown after each expansion, and an evaluation at or before the start of the comparison window.

Expansion copies the learned weights and AdamW state into the wider model. The new connections that would otherwise change the existing output start at zero. The notebook verifies output equivalence within numerical tolerances on the clean validation set. Existing and newly introduced parameters continue training together.

### Experiment 3 configuration

| Setting | Value |
| --- | --- |
| Task | Modular addition modulo 97 |
| Weight decay (approx.) | 0.043734, 0.2 |
| Training-label noise | 15%, 25% |
| Model seeds | 42, 43, 44, 45, 46 |
| Epochs per run | 10,000 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Batch size | 512 |
| Data split | 60% training, 10% validation, 30% test |
| Evaluation | Epoch 1, every 50 epochs, and the final epoch |
| Configurations | 24 |
| Training runs | 120 |

The split is fixed across methods and seeds. Only training labels are corrupted. Validation and test labels remain clean. The adaptive trigger uses the separate validation set alone. [Configuration grid](grokking_experiments3/configurations.json)

### Metrics

Experiment 3 retains the [original Grokking rule](#grokking-detection-methodology), which uses the noise-dependent test threshold, and Experiment 2’s separate 95% clean test generalization criterion. It also records clean validation accuracy and loss, the first evaluated epoch at or above 95% on validation, and whether test accuracy is still at or above 95% at the final epoch.

Each run records the active width at each evaluation, the epoch and widths for each expansion, and the final width. The notebook estimates FLOPs from the width-dependent linear layers for training, evaluation, and expansion checks. These analytical counts support accuracy comparisons at equal epochs and approximately equal compute budgets. They exclude embeddings, activations, and optimizer operations.

### Experiment 3 Results

![Experiment 3 — Network Expansion Landscape](grokking_experiments3/grokking_landscape.png)

The heatmap compares six methods on the horizontal axis and two weight-decay settings on the vertical axis. The left and right panels show 15% and 25% training-label noise. The nine metric rows show Grokking frequency and mean delay, 95% validation and test success rates, final 95% test success, mean epoch to 95% test accuracy, final clean test accuracy, final width, and total estimated compute. Timing averages include only qualifying seeds. Each cell shows the configuration index, followed by a seed count or the relevant aggregate. A dash marks an unavailable value or a metric with no qualifying seeds. [Aggregated results](grokking_experiments3/results.csv)

### Observations

- **Computational cost.** Both expansion methods had lower mean estimated compute than Fixed d=512 in all four conditions. Scheduled used about 293 TFLOPs, and Fixed d=512 used about 1,094 TFLOPs. The three smaller fixed widths used less than either expansion method.
- **Grokking.** Scheduled and Adaptive had lower Grokking detection rates than Fixed d=512 in all four conditions.
- **Validation and test generalization.** The 95% success counts agreed in 23 of 24 configurations. At 15% noise and WD ≈ 0.043734, Fixed d=512 reached 95% on validation in 5/5 runs and on test in 4/5.
- **15% noise, WD = 0.2.** Mean final test accuracy was 98.2% for Fixed d=512, 96.3% for Scheduled, and 95.2% for Adaptive.
- **15% noise, WD ≈ 0.043734.** Mean final test accuracy was 95.6% for Fixed d=512, 44.7% for Scheduled, and 58.4% for Adaptive.
- **25% noise, WD = 0.2.** Mean final test accuracy was 89.4% for Fixed d=512, 77.8% for Scheduled, and 77.3% for Adaptive.
- **25% noise, WD ≈ 0.043734.** Mean final test accuracy was 69.0% for Fixed d=512, 3.3% for Scheduled, and 11.5% for Adaptive.
- **Overall final accuracy.** Fixed d=512 had the highest mean final clean test accuracy in each of the four tested noise and weight-decay conditions.
- **Equal-compute comparison.** At 15% noise and WD ≈ 0.043734, Scheduled led Fixed d=512 by about 22.6 percentage points at approximately matched estimated compute and trailed it by 50.9 points at 10,000 epochs.
- **Adaptive final width.** At 15% noise and WD = 0.2, seed 42 stayed at d=12 and the other four seeds reached d=512.

### Comparisons with fixed-width networks

Each expanding run is paired with a fixed-width run at its actual final width, using the same seed, label noise, and weight decay. Adaptive runs can therefore pair with different baselines within a configuration. Equal-epoch accuracy is measured at epoch 10,000. The compute comparison takes the smaller of the two total estimated FLOP budgets and uses each run’s latest evaluation within that budget. [Per-seed comparisons](grokking_experiments3/compute_matched_comparisons.csv) · [Comparison summary](grokking_experiments3/compute_matched_summary.csv)