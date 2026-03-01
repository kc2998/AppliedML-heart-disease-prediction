# Heart Disease Prediction

Predicting heart disease from clinical measurements using the Cleveland Clinic dataset (303 patients, 13 features). Built as part of COMS4995 Applied Machine Learning at Columbia University, Spring 2026.

## Dataset

The [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) contains clinical records from the Cleveland Clinic Foundation. Each patient is described by 13 diagnostic attributes including age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate achieved, exercise induced angina, ST depression, slope of peak exercise ST segment, number of vessels colored by fluoroscopy, and thalassemia type. The target encodes disease severity on a 0 to 4 scale, recoded here to binary: healthy (54.1%) versus disease present (45.9%).

## Key Findings

**A hand crafted exercise risk composite outperformed 11 of 13 original features.** Three derived features were constructed from the raw measurements: heart rate reserve, percent max heart rate achieved, and an exercise risk score that sums exercise induced angina, ST depression above 1 mm, and unfavorable ST slope. The exercise risk score emerged as the second strongest predictor overall (r = +0.51), behind only thalassemia type. LASSO regularization confirmed this by retaining exercise risk while pruning the two heart rate transformations, which were collinear with the variables they were built from.

**Variance smoothing matters more than expected for Naive Bayes.** GaussianNB with the sklearn default (var_smoothing = 1e-9) achieved test F1 of roughly 0.73. Tuning this single parameter to 0.1 raised F1 to 0.881, a larger gain than switching model families. BernoulliNB, by contrast, showed a broad plateau across several orders of magnitude, but its overall performance (F1 = 0.815) was the lowest among all models because binarizing continuous features discards information.

**Ridge regression achieved the best overall performance.** Ridge at alpha = 1.78 reached F1 = 0.897 and 92.9% recall, tying GaussianNB for the fewest missed disease cases. LASSO at alpha = 0.003 reached F1 = 0.893 while zeroing out 5 of 21 coefficients, offering a sparser and more interpretable model. Both regularized variants outperformed unregularized OLS (F1 = 0.877).

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| GaussianNB (var_smooth=0.1) | 0.885 | 0.839 | **0.929** | 0.881 |
| BernoulliNB (alpha=1e-4) | 0.836 | 0.846 | 0.786 | 0.815 |
| Linear Regression (OLS) | 0.885 | 0.862 | 0.893 | 0.877 |
| Ridge (alpha=1.78) | **0.902** | 0.867 | **0.929** | **0.897** |
| LASSO (alpha=0.003) | **0.902** | **0.893** | 0.893 | 0.893 |

## Figures

### Figure 1: Data Overview

Binary class distribution after recoding (54/46 split) with original severity grades visible, and a correlation heatmap showing all 16 features. Derived features are marked with asterisks. Orange indicates positive correlation with disease; purple indicates negative.

![Data Overview](figures/report_fig1_data_overview.png)

### Figure 2: Hyperparameter Tuning

Sensitivity curves for GaussianNB, BernoulliNB, Ridge, and LASSO across 25 log spaced candidates each. GaussianNB shows steep improvement with increasing var_smoothing; the sklearn default falls in the low performance region. BernoulliNB exhibits a broad plateau. LASSO collapses sharply at high alpha as all coefficients are zeroed out.

![Hyperparameter Tuning](figures/report_fig2_hyperparameter_tuning.png)

### Figure 3: Model Evaluation

Confusion matrices for the best generative (GaussianNB) and discriminative (Ridge) models, ROC curves with AUC for all five models, and prediction distributions for the three regression variants showing bimodal class separation and OLS predictions exceeding [0, 1].

![Model Evaluation](figures/report_fig3_model_evaluation.png)

### Figure 4: Coefficients

OLS, Ridge, and LASSO coefficient vectors side by side, showing how regularization progressively shrinks and sparsifies the model. LASSO drives five coefficients to exactly zero, including the two collinear derived features. The derived exercise risk score (marked with *) survives selection with one of the largest coefficients.

![Coefficients](figures/report_fig4_coefficients.png)

## Repository Structure

```
.
├── README.md
├── hw1_heart_disease.ipynb    # Complete pipeline (runnable)
├── heart_disease_data/        # UCI Cleveland dataset
│   └── processed.cleveland.data
└── figures/
    ├── fig01–fig05             # Exploratory plots from the notebook
    ├── report_fig1_data_overview.pdf
    ├── report_fig2_hyperparameter_tuning.pdf
    ├── report_fig3_model_evaluation.pdf
    └── report_fig4_coefficients.pdf
```

## Reproducing

Create the conda environment and run the notebook:

```bash
conda create -n coms4995_hw1 python=3.11 -y
conda activate coms4995_hw1
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook hw1_heart_disease.ipynb
```

All figures are regenerated on a full notebook run.
