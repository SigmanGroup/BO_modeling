# Nested Cross-Validation Workflows for Regression and Classification

Created by: Pauline Bianchi (May 1, 2026)  
Edited by: Samantha Sloane and Pauline Bianchi  
Last update: December 1, 2026  
Sigman Lab, University of Utah, Version 2.0

This repository contains two parallel data science workflows for chemical datasets:

- **Regression:** `bo_regression`
- **Classification:** `bo_classification`

Both workflows use repeated nested cross-validation, Bayesian hyperparameter optimization with Optuna, leakage-safe feature filtering, feature selection, model comparison, out-of-fold evaluation, full-training ensemble refitting, descriptor exploration, optional SHAP interpretation, virtual screening, and external validation.

The classification workflow additionally optimizes the thresholds used to convert a continuous response into ordered classes. Both workflows include optional predictive-performance diagnostics: dummy baselines, target permutation controls, and learning curves.

---

## 1. Repository structure

```text
.
├── bo_regression.ipynb
├── bo_regression_functions.py
├── bo_regression.py
├── bo_regression.slurm
├── bo_classification.ipynb
├── bo_classification_functions.py
├── bo_classification.py
├── bo_classification.slurm
├── bo_env.yml
└── README.md
```

### Main workflow modules

- `bo_regression_functions.py` contains the reusable regression functions.
- `bo_classification_functions.py` contains the reusable classification functions.

Each module is organized into 13 main sections covering data loading, preprocessing, nested cross-validation, result aggregation, plotting, external prediction, SHAP, descriptor exploration, and predictive-performance diagnostics.

### Notebook interfaces

- `bo_regression.ipynb`
- `bo_classification.ipynb`

The notebooks provide an interactive interface for configuration, training, plotting, descriptor exploration, SHAP analysis, virtual screening, and external validation. They also include an optional quick model check for preliminary model ranking and response-distribution inspection; this notebook-only check can be skipped without affecting the full workflow. Some interactive visualizations are notebook-only conveniences.

### Command-line interfaces

- `bo_regression.py`
- `bo_classification.py`

The scripts call the same workflow functions as the notebooks, but are designed for non-interactive execution on a high-performance computing cluster.

### SLURM examples

- `bo_regression.slurm`
- `bo_classification.slurm`

These files are templates and must be adapted to the local cluster configuration, conda installation, project directory, and dataset paths.

---

## 2. Installation

A common conda environment is provided for both workflows.

```bash
conda env create -f bo_env.yml
conda activate bo_env
```

The environment uses a Python 3.11 / NumPy 1.26-compatible stack for scikit-learn, XGBoost, Optuna, SHAP, pandas, and plotting libraries.

---

## 3. Core methodology

Both workflows follow the same general architecture:

1. Load and validate the descriptor dataset.
2. Create outer cross-validation splits.
3. Within each outer training fold:
   - remove highly correlated descriptors;
   - standardize descriptors;
   - optimize feature selection;
   - optimize model hyperparameters with Optuna;
   - evaluate candidate pipelines using inner cross-validation.
4. Refit the selected pipeline on the complete outer training fold.
5. Evaluate it on the untouched outer validation fold.
6. Aggregate out-of-fold predictions and metrics across all repeated outer folds.
7. Build an outer-fold ensemble for cross-validation diagnostics.
8. Refit the selected outer-fold pipelines on the complete training dataset to create a full-training ensemble.
9. Use the full-training ensemble for full-dataset visualization, SHAP interpretation, external validation, and virtual screening.
10. Export numerical results and diagnostic figures.

The workflows retain two distinct ensemble objects:

- `results["models_dict"]`: models fitted on the outer training folds. These are used for nested-CV evaluation and out-of-fold predictions.
- `results["full_models_dict"]`: corresponding pipelines refitted on the complete training dataset. These are used for deployment-oriented tasks such as SHAP, external prediction, and virtual screening.

This separation prevents the full-training refit from being confused with unbiased out-of-fold evaluation.

### Selection of the `best` model

The model selected through `best` follows the value of `optimize_metric`.

For regression:

- `r2`: highest out-of-fold R²;
- `rmse`: lowest out-of-fold RMSE;
- `mae`: lowest out-of-fold MAE.

For classification:

- `f1_macro`: highest macro F1 score;
- `balanced_accuracy`: highest balanced accuracy;
- `accuracy`: highest accuracy;
- `mcc`: highest Matthews correlation coefficient.

The same criterion is therefore used consistently for Optuna optimization and final model-family ranking.

---

## 4. Workflows

### 4.1. Regression

#### Supported models

- Multiple Linear Regression (`MLR`)
- Ridge regression (`Ridge`)
- Lasso regression (`Lasso`)
- Bayesian Ridge Regression (`BRR`)
- Kernel Ridge Regression (`KRR`)
- Support Vector Regression (`SVR`)
- K-Nearest Neighbors (`KNN`)
- Random Forest (`RF`)
- XGBoost (`XGB`)
- Neural network (`NN`)

#### Main regression metrics

- R²
- Root mean squared error (RMSE)
- Mean absolute error (MAE)

#### Supported outer split strategies

- random repeated K-fold
- stratification using response-value bins
- response-equidistant splitting
- group-based splitting
- leave-group-out validation
- predefined splitting
- Kennard–Stone holdout

### 4.2. Classification

The classification workflow starts from a continuous response and converts it into ordered classes.

#### Supported models

- Logistic Regression (`LogReg`)
- Support Vector Classifier (`SVC`)
- K-Nearest Neighbors (`KNN`)
- Random Forest (`RF`)
- Histogram Gradient Boosting (`HistGB`)
- XGBoost (`XGB`)
- Neural network (`NN`)

#### Main classification metrics

- accuracy
- balanced accuracy
- macro F1 score
- Matthews correlation coefficient
- ROC AUC, when available

#### Supported outer split strategies

- random repeated K-fold
- stratification using response-value bins
- response-equidistant splitting
- group-based splitting
- leave-group-out validation
- predefined splitting
- Kennard–Stone holdout

#### Threshold optimization

Thresholds are optimized exclusively within the inner cross-validation of each outer training fold.

Two modes are available:

- `quantiles`: candidate quantile positions are converted to numerical thresholds from the current inner-training fold;
- `fixed-grid`: numerical threshold candidates are supplied directly.

This avoids using outer validation observations to define class boundaries.

Each final full-training ensemble member retains the threshold configuration selected in its corresponding outer fold while its pipeline is refitted on the complete training dataset.

### 4.3. Predictive-performance diagnostics

These optional diagnostics are integrated into the main workflow and do not modify the ranking of the trained models.

**Dummy baseline.** A `DummyRegressor(strategy="mean")` or `DummyClassifier(strategy="prior")` is fitted on each original outer training fold and evaluated on its corresponding validation fold. The regression baseline predicts the training-target mean; the classification baseline uses the class frequencies defined by the selected model's fold-specific thresholds. Predictions are aggregated per sample using the out-of-fold convention of the workflow. The dummy reference is included in the model-comparison plots when enabled. With fold-dependent class thresholds, the classification reference is conditional on the selected model's thresholds and should not be interpreted as a universal chance score.

**Target permutation control.** The continuous response is shuffled and the selected model family is refitted through nested cross-validation, including feature selection, hyperparameter optimization and classification-threshold selection. The original outer split indices are retained. The observed score is compared with the permutation distribution, and an empirical tail probability is exported. This diagnostic is conditional on the selected model family; it does not correct for selecting the best model from several families. Unrestricted target shuffling requires exchangeable observations. Grouped or predefined splits are not supported by this control, and target-dependent split strategies require care when interpreting the fixed-split null distribution.

**Learning curves.** Each selected outer-fold pipeline is refitted on increasing fractions of its outer training set (20%, 40%, 60%, 80%, and 100% by default) and evaluated on the same untouched outer validation set. Hyperparameters and classification thresholds are held fixed after selection. The training and validation curves report the mean and standard deviation of the available fold scores. Requested fractions are retained even if fitting fails; failed fits have an explicit status in the exported table rather than an imputed score. Small datasets can yield repeated effective training sizes or unstable scores. These are post-selection diagnostics, not independent estimates of the performance of a workflow that is retuned at each training size.

Regression learning curves report R² and RMSE; classification curves report balanced accuracy and macro F1. When the dummy baseline is enabled, dashed lines indicate R² = 0, balanced-accuracy chance level (1 / number of classes), or the full-training outer-CV dummy score for RMSE and macro F1. The latter are aggregate out-of-fold reference scores, not dummy scores recalculated at each fraction, and are not identical to a mean of fold-level metrics. All diagnostic figures use the main workflow's plotting settings.

---

## 5. Use

### 5.1. Notebooks

Open one of the following:

```text
bo_regression.ipynb
bo_classification.ipynb
```

The optional quick model check may be run first for a lightweight preliminary assessment. For the full workflow, edit the main configuration cell and run the remaining notebook sequentially. The quick check can be skipped.

Typical parameters include:

- input workbook and sheet;
- target column;
- identifier, metadata, and dropped columns;
- model list;
- outer and inner cross-validation settings;
- Optuna trial count;
- Scoring metric for the optimization;
- feature-selection bounds;
- correlation threshold;
- output directory;
- plotting and SHAP options;
- optional predictive-performance diagnostics.

The diagnostic settings are part of the main notebook configuration:

```python
plot_baseline = True
plot_permutation_baseline = False
plot_learning_curve = True
n_permutations = 50
learning_fractions = (0.2, 0.4, 0.6, 0.8, 1.0)
diagnostic_model = "best"
```

`diagnostic_model` can also be set to a specific trained model name. Target permutation is disabled by default in the notebooks because each permutation requires a nested-CV run. Enable the model-comparison plots to display the dummy reference in them.

### 5.2. Command-line execution

The runner and its function module must be in the same directory (or importable through `PYTHONPATH`):

```text
bo_regression.py
bo_regression_functions.py
```

or:

```text
bo_classification.py
bo_classification_functions.py
```

The command blocks below are example configurations rather than a statement of every runner default. Adjust model lists, cross-validation settings, and optional analyses for the intended run.

The diagnostic options are available for both runners:

| Option | Description |
| --- | --- |
| `--plot-baseline` | Compute the dummy reference; include it in model-comparison plots when `--plot-model-comparisons` is enabled. |
| `--plot-learning-curve` | Generate training and validation learning curves. |
| `--plot-permutation-baseline` | Run the target permutation control. |
| `--n-permutations 50` | Number of shuffled-target runs. |
| `--learning-fractions 0.2 0.4 0.6 0.8 1.0` | Fractions of each outer training fold. |
| `--diagnostic-model best` | Model family used for the diagnostics (`best` or a trained model name). |

Unlike the notebook configuration, the CLI diagnostic flags are opt-in.

#### Recommended regression example

```bash
python bo_regression.py \
    --excel-file "$EXCEL_FILE" \
    --sheet-name Model \
    --target-column "ΔG‡ (kcal/mol)" \
    --id-columns Nitroso \
    --drop-columns Nitroso "G(Nu) (Ha)" "G(nitroso) (Ha)" "G(TS) (Ha)" "G(TS_true) (Ha)" \
    --results-dir Results/workflow_example_260727_regression \
    --output-prefix "$PREFIX" \
    --outer-n-splits 2 \
    --outer-n-repeats 2 \
    --inner-cv-splits 2 \
    --inner-cv-repeats 2 \
    --n-trials 5 \
    --outer-split-strategy random \
    --inner-split-strategy random \
    --min-features 4 \
    --max-features-cap 10 \
    --corr-threshold 0.75 \
    --overfit-penalty-weight 1.0 \
    --optimize-metric r2 \
    --random-state 42 \
    --models MLR Ridge Lasso \
    --plot-response-distribution \
    --response-distribution-bins 15 \
    --plot-correlation-matrix \
    --plot-split-distribution \
    --split-distribution-density \
    --plot-model-comparisons \
    --plot-baseline \
    --plot-learning-curve \
    --plot-train-test-gap \
    --plot-full-training-ensemble \
    --figure-format svg \
    --figure-dpi 300
```

#### Recommended classification example

```bash
python bo_classification.py \
    --excel-file "$EXCEL_FILE" \
    --sheet-name Model \
    --target-column "ΔG‡ (kcal/mol)" \
    --id-columns Nitroso \
    --drop-columns Nitroso "G(Nu) (Ha)" "G(nitroso) (Ha)" "G(TS) (Ha)" "G(TS_true) (Ha)" \
    --results-dir Results/workflow_example_260727_classification \
    --output-prefix "$PREFIX" \
    --n-classes 2 \
    --threshold-mode quantiles \
    --threshold-quantiles 0.25 0.50 0.75 \
    --min-class-count 2 \
    --min-quantile-gap 0.1 \
    --outer-n-splits 2 \
    --outer-n-repeats 2 \
    --inner-cv-splits 2 \
    --inner-cv-repeats 2 \
    --n-trials 5 \
    --outer-split-strategy random \
    --inner-split-strategy random \
    --min-features 4 \
    --max-features-cap 10 \
    --corr-threshold 0.75 \
    --overfit-penalty-weight 1.0 \
    --optimize-metric f1_macro \
    --random-state 42 \
    --models LogReg RF XGB \
    --plot-response-distribution \
    --response-distribution-bins 15 \
    --plot-correlation-matrix \
    --plot-split-distribution \
    --split-distribution-density \
    --plot-model-comparisons \
    --plot-baseline \
    --plot-learning-curve \
    --plot-train-test-gap \
    --plot-oof-feature-maps \
    --oof-feature-map-models best \
    --plot-confusion-matrix \
    --plot-thresholds \
    --feature-map-top-n 3 \
    --figure-format svg \
    --figure-dpi 300
```

Confusion matrices and threshold-distribution plots are optional in the classification runner and can be enabled with `--plot-confusion-matrix` and `--plot-thresholds`, respectively.

### 5.3. SLURM execution

Adapt the paths and cluster directives in the provided templates, then submit with:

```bash
sbatch bo_regression.slurm
sbatch bo_classification.slurm
```

The SLURM files do not need to list every parser option. Options that are omitted use their defaults. The templates should explicitly include the parameters that define the intended run and the analyses that should be enabled. Adjust the `#SBATCH --array` range to the number of lines in `excel_files.txt`; paths in that file are interpreted relative to the directory from which the job is submitted.

---

## 6. Outputs

Depending on the enabled options, each run can generate Excel workbooks containing:

- configuration;
- summary metrics;
- fold-level metrics;
- out-of-fold predictions;
- full-training ensemble predictions;
- optimized hyperparameters;
- selected features;
- feature-selection frequencies;
- split assignments;
- threshold summaries for classification;
- external predictions;
- SHAP values and global importance;
- dummy metrics and outer-fold predictions (`Diagnostic_Dummy`, `Dummy_outer_predictions`);
- learning-curve fold scores, actual training sizes and fit status (`Diagnostic_learning_curve`);
- shuffled-target scores and empirical tail probability (`Diagnostic_permutations`, `Permutation_summary`);
- diagnostic settings (`Diagnostic_configuration`).

Figures may include:

- response-variable distributions;
- correlation heatmaps;
- target split distributions;
- parity plots;
- model comparisons;
- train-validation gaps;
- full-training ensemble parity plots;
- feature-selection frequencies;
- feature-target relationships;
- feature-pair plots;
- confusion matrices;
- threshold stability plots;
- classification feature maps;
- SHAP beeswarm and importance plots;
- model-comparison plots including the dummy baseline;
- training and validation learning curves with reference lines;
- target-permutation score distributions with the observed score.

---

## 7. Specifications

### 7.1. Reproducibility

Random seeds are controlled through:

```bash
--random-state 42
```

Optuna uses seeded TPE samplers.

Exact results may still depend on:

- package versions;
- operating system;
- cluster hardware;
- the internal behavior of multithreaded numerical libraries.

### 7.2. Data requirements

The input workbook must contain:

- one continuous response column;
- numeric descriptor columns;
- optional identifier columns;
- optional metadata columns used for grouped or predefined splitting.

Rows containing missing values in the target or descriptor matrix are removed during loading.

For external and screening datasets, all training descriptor columns must be present and numeric.

---

## 8. License

The code in this repository is licensed under the MIT License. You are free to use, modify, and distribute the code under the terms of this license.
