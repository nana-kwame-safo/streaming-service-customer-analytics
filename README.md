# Streaming Service Customer Analytics

Applied machine learning portfolio project built around a 5,000-row subscription streaming-service dataset. The analysis focuses on three practical questions: what drives monthly spend, which customers are most likely to churn, and whether the customer base separates into meaningful segments.

Portfolio-ready project write-up: [SUMMARY.md](SUMMARY.md)

## Downloadable Artifacts

- [README.html](artifacts/README.html)
- [README.pdf](artifacts/README.pdf)
- [SUMMARY.html](artifacts/SUMMARY.html)
- [SUMMARY.pdf](artifacts/SUMMARY.pdf)

## Business Questions

1. Which customer attributes are most useful for predicting monthly spend?
2. Which classification models are strongest for identifying churn risk?
3. Does the customer base separate into meaningful segments?

## Visual Highlights

### Churn Risk Ranking

![ROC curves for churn classification models](figures/churn_classification/roc_curves.png)

Gradient boosting delivers the strongest modelling result in the repo with `AUC = 0.999859`. The cleaner ROC view keeps the full model comparison readable and shows that churn prioritization is the clearest operational use case in this project.

### Best Spend Prediction Fit

![Actual vs predicted monthly spend for the best multi-feature regression model](figures/spend_prediction/multifeature_regression_actual_vs_predicted.png)

The best classical spend model reaches about `RMSE = 3.20` and `R2 = 0.886`, showing that monthly spend is highly predictable from the available customer signals. The fit is strong across the target range, which makes the regression work one of the project's best business-facing results.

### Strongest Single Spend Driver

![R2 comparison of single-feature spend prediction models](figures/spend_prediction/single_feature_model_comparison_r2.png)

`Satisfaction_Score` is the strongest standalone spend predictor, with the top single-feature result reaching about `R2 = 0.534`. That makes customer experience the clearest individual commercial signal in the dataset.

### Spend Profile Context

![Monthly spend distribution](figures/spend_prediction/monthly_spend_distribution.png)

Monthly spend is centered around a stable mid-range rather than an extreme long tail. That target shape helps frame the spend-prediction task and supports the strong regression performance shown above.

### Segment Structure Check

![PCA projection of k-means customer clusters](figures/customer_segmentation/kmeans_pca_clusters.png)

The segmentation view suggests only modest separation between customer groups. Clustering is still useful for exploration, but it is materially weaker than the supervised modelling results in version one.

## Workflow

Run the notebooks in this order:

1. `notebooks/01_data_audit_and_preprocessing.ipynb`
2. `notebooks/02_spend_prediction_single_feature_baselines.ipynb`
3. `notebooks/03_spend_prediction_multifeature_models.ipynb`
4. `notebooks/04_ann_spend_prediction.ipynb`
5. `notebooks/05_churn_classification.ipynb`
6. `notebooks/06_customer_segmentation.ipynb`

## Repository Layout

```text
streaming-service-customer-analytics/
|-- README.md
|-- SUMMARY.md
|-- artifacts/
|   |-- README.html
|   |-- README.pdf
|   |-- SUMMARY.html
|   \-- SUMMARY.pdf
|-- config.py
|-- requirements.txt
|-- data/
|   \-- .gitkeep
|-- figures/
|   |-- spend_prediction/
|   |-- churn_classification/
|   \-- customer_segmentation/
|-- notebooks/
|   |-- 01_data_audit_and_preprocessing.ipynb
|   |-- 02_spend_prediction_single_feature_baselines.ipynb
|   |-- 03_spend_prediction_multifeature_models.ipynb
|   |-- 04_ann_spend_prediction.ipynb
|   |-- 05_churn_classification.ipynb
|   \-- 06_customer_segmentation.ipynb
\-- src/
    |-- preprocessing.py
    |-- regression.py
    |-- classification.py
    |-- clustering.py
    \-- plotting.py
```

## Run The Project

### Windows PowerShell

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

Then open the notebooks in numerical order.

Dataset note: the public repo keeps only `data/.gitkeep`. Download the dataset separately and place it at `data/Streaming_Dataset.csv` before running the notebooks.

## Scope

This first public version emphasizes clear notebooks, reusable helper modules, saved figures, and concise project documentation. Cross-validation, persisted model artifacts, and stronger reproducibility tooling are natural next steps for a later iteration.
