# Diabetes Prediction and Statistical Analysis

**SOM Project** — Ana Petrović (2023/3104)

Machine learning project for predicting diabetes from health and lifestyle indicators. The work combines exploratory data analysis, dimensionality reduction, and comparison of several tree-based classifiers on a highly imbalanced dataset.

> For the full written report, see [`SOM-project-final.pdf`](SOM-project-final.pdf).

---

## Overview

This repository contains the complete analysis pipeline for binary diabetes classification using survey-based health data. The project covers:

- Statistical exploration and visualization of 253,680 patient records
- Outlier handling and correlation analysis
- PCA and LDA for dimensionality reduction
- Feature importance analysis
- Training and evaluation of multiple classifiers with hyperparameter tuning
- Handling class imbalance via `class_weight='balanced'` and SMOTE

The main implementation is in [`SOM_project.ipynb`](SOM_project.ipynb).

---

## Dataset

| Property | Value |
|----------|-------|
| File | `diabetes_dataset.csv` |
| Samples | 253,680 |
| Target | `Diabetes_binary` (0 = no diabetes, 1 = diabetes) |
| Class balance | ~86.1% negative / ~13.9% positive (imbalanced) |
| Features | 21 health and demographic variables |
| Missing values | None |

### Features

`HighBP`, `HighChol`, `CholCheck`, `BMI`, `Smoker`, `Stroke`, `HeartDiseaseorAttack`, `PhysActivity`, `Fruits`, `Veggies`, `HvyAlcoholConsump`, `AnyHealthcare`, `NoDocbcCost`, `GenHlth`, `MentHlth`, `PhysHlth`, `DiffWalk`, `Sex`, `Age`, `Education`, `Income`

Variables such as **GenHlth**, **HighBP**, **BMI**, **Income**, and **DiffWalk** show the strongest association with diabetes in correlation analysis.

---

## Methodology

### 1. Exploratory Data Analysis
- Descriptive statistics and missing-value checks
- BMI outlier removal using the IQR method
- Visual analysis of feature distributions and diabetes prevalence across categories
- Correlation heatmaps and clustered correlation matrix

### 2. Dimensionality Reduction
- **PCA** — 2D projection of standardized features
- **LDA** — 1D supervised projection (AUC ≈ **0.82**, class overlap ≈ **0.51**)

### 3. Modeling
Data split: **80% train / 20% test** (stratified, `random_state=42`).

Models evaluated:
| Model | Notes |
|-------|-------|
| Decision Tree | Baseline, balanced classes, tuned with `RandomizedSearchCV` |
| Random Forest | Ensemble baseline with class balancing and tuning |
| Gradient Boosting | Standard GB without class weights |
| HistGradientBoosting | Used for class imbalance; best overall performance |
| AdaBoost | With shallow decision stumps; also tested with SMOTE |

Hyperparameter search uses **RandomizedSearchCV** with **F1 score** as the optimization metric and 3-fold cross-validation.

For medical screening, **recall** (detecting true diabetes cases) is treated as more important than raw accuracy.

### 4. Best Results (test set, tuned models)

| Model | Accuracy | F1 | Recall | ROC AUC |
|-------|----------|-----|--------|---------|
| Decision Tree | 0.70 | 0.41 | **0.79** | 0.74 |
| Random Forest | 0.78 | **0.44** | 0.66 | 0.73 |
| HistGradientBoosting | 0.72 | 0.43 | **0.79** | **0.75** |
| AdaBoost | 0.73 | 0.43 | 0.77 | 0.75 |

Threshold tuning on HistGradientBoosting shows that lowering the decision threshold increases recall up to **0.96** (at the cost of precision).

---

## Project Structure

```
.
├── SOM_project.ipynb          # Main analysis notebook
├── SOM-project-final.pdf      # Final project report
├── diabetes_dataset.csv       # Dataset
├── README.md
└── html+slike/
    └── SOM_projekat.html      # Exported notebook (HTML)
```

---

## Requirements

```text
numpy
pandas
seaborn
matplotlib
scikit-learn
imbalanced-learn
jupyter
```

Install dependencies:

```bash
pip install numpy pandas seaborn matplotlib scikit-learn imbalanced-learn jupyter
```

---

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/petrovic-ana/Diabetes-prediction-and-Statistical-analysis.git
   cd Diabetes-prediction-and-Statistical-analysis
   ```

2. Place `diabetes_dataset.csv` in the project root (included in this repo).

3. Start Jupyter and open the notebook:
   ```bash
   jupyter notebook SOM_project.ipynb
   ```

4. Run all cells from top to bottom.

---

## Key Findings

- The dataset is **highly imbalanced**; default models favor the majority class and achieve high accuracy but low recall for diabetes cases.
- **Class balancing** and **hyperparameter tuning** significantly reduce overfitting and improve recall.
- **HistGradientBoosting** and **Decision Tree** achieve the best recall (~79%) after tuning, making them most suitable for screening scenarios where missing a positive case is costly.
- **LDA** confirms that classes are separable but with substantial overlap, which explains the moderate F1 scores despite reasonable AUC values.

---

## Author

**Ana Petrović** — index 2023/3104  
Course: **SOM** (Statistical Analysis and Machine Learning), ETF, University of Belgrade

---

## License

This project was created for academic purposes as part of the SOM course.
