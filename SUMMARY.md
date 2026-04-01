# Project Summary

## Executive Overview

This project analyzes a subscription streaming-service customer dataset to answer three business-facing questions: what drives monthly spend, which customers are most at risk of churn, and whether the customer base separates into meaningful segments. The repository is designed as a portfolio-ready analytics project, with notebooks focused on decisions, results, and interpretation while repeated logic is kept in shared helper modules.

## Business Questions

1. Which customer attributes are most useful for predicting monthly spend?
2. Which models are most effective for identifying churn risk?
3. Does unsupervised segmentation reveal customer groups that look operationally useful?

## Dataset And Preprocessing

- 5,000 customer records
- 12 raw columns spanning profile, subscription, support, engagement, spend, and churn variables
- 11 modelling columns after removing `Customer_ID`
- 10 percent missingness in `Age`
- 10 percent missingness in `Satisfaction_Score`
- mean monthly spend of `46.62`
- observed churn rate of `44.80%`

The preprocessing choices stayed intentionally simple and defensible: median imputation for `Age` and `Satisfaction_Score`, missingness flags so models could still learn whether a value was absent, training-split-only fitting for supervised preprocessing steps, and removal of `Customer_ID` because it is not a behavioural feature.

### Monthly Spend Context

![Monthly spend distribution](figures/spend_prediction/monthly_spend_distribution.png)

Monthly spend is concentrated around a stable mid-range rather than a highly skewed tail. That makes the forecasting target well behaved and helps explain why the stronger regression models fit the data cleanly.

## Spend Prediction

Spend prediction moved from simple single-feature baselines to multi-feature classical regressors, followed by an ANN benchmark on the mixed feature set. The overall story is consistent: spend is predictable, but the best-performing approach is still a classical tabular model rather than the neural network.

### Single-Feature Baselines

![R2 comparison of single-feature spend prediction models](figures/spend_prediction/single_feature_model_comparison_r2.png)

`Satisfaction_Score` is the strongest standalone spend predictor, with the top single-feature result reaching about `R2 = 0.534`. That makes customer satisfaction the clearest individual signal for commercial value in the dataset.

### Best Multi-Feature Regression

![Actual vs predicted monthly spend for the best multi-feature regression model](figures/spend_prediction/multifeature_regression_actual_vs_predicted.png)

The strongest classical model reaches about `RMSE = 3.20` and `R2 = 0.886`. Ridge regression on the numerical feature block performed best overall, and adding categorical variables changed the result only marginally.

### ANN Benchmark

![ANN training history for spend prediction](figures/spend_prediction/ann_training_history.png)

The ANN remains competitive at about `RMSE = 3.22` and `R2 = 0.885`, but it does not clearly outperform the best classical model. For a portfolio audience, that is a useful result because it shows model comparison discipline rather than defaulting to a more complex approach.

## Churn Classification

Churn classification is the strongest modelling area in the repository. The same cleaned customer dataset supports consistently high-performing classifiers, with gradient boosting emerging as the most effective model on the holdout split.

### Model Comparison

![F1 score comparison across churn classification models](figures/churn_classification/model_comparison_f1.png)

Gradient boosting leads the benchmark table with `F1 = 0.996`. The gap is small because several models perform well, but the overall result shows that churn risk is highly learnable from the available features.

### Confusion Matrices

![Confusion matrices for churn classification models](figures/churn_classification/confusion_matrices.png)

The confusion matrices show very limited error across the evaluated models, especially for the strongest classifiers. That supports the case for using these predictions in retention prioritization or proactive outreach workflows.

### ROC Curves

![ROC curves for churn classification models](figures/churn_classification/roc_curves.png)

The cleaner ROC rendering keeps the full benchmark visible without obscuring the curves, while confirming the same result: gradient boosting reaches `AUC = 0.999859` and `Accuracy = 0.996`. From a business perspective, churn risk ranking is still the most deployment-ready outcome in the project.

## Customer Segmentation

Customer segmentation was treated as an exploratory unsupervised exercise rather than a guaranteed decision engine. The analysis tested k-Means across candidate values of `k` and compared it with agglomerative clustering and DBSCAN using the same scaled input space.

### k-Means Diagnostics

![Elbow and silhouette diagnostics for k-means clustering](figures/customer_segmentation/kmeans_elbow_and_silhouette.png)

The best k-Means solution used `k = 2`, but the silhouette score is only `0.165`. That indicates some structure is present, though it is much weaker than the supervised signal seen in the spend and churn tasks.

### PCA Cluster View

![PCA projection of k-means customer clusters](figures/customer_segmentation/kmeans_pca_clusters.png)

The PCA projection shows partial separation rather than clean, distinct segments. The main separating dimensions were `Monthly_Spend`, `Subscription_Length`, `Last_Activity`, and `Satisfaction_Score`, which makes the segment story useful for exploration but not definitive.

### Algorithm Comparison

![Comparison of customer segmentation algorithms](figures/customer_segmentation/clustering_algorithm_comparison.png)

The clustering comparison reinforces the same conclusion: segmentation adds exploratory value, but it does not match the reliability of the supervised tasks. In portfolio terms, this section demonstrates balanced interpretation rather than overstating a weak unsupervised result.

## Recommended Business Actions

- Use customer satisfaction as a leading commercial signal because it is the clearest standalone driver of monthly spend.
- Prioritize churn modelling for operational use because the classification results are strong enough to support targeted retention outreach and queue prioritization.
- Treat the ANN as a benchmark rather than a deployment winner because the best classical model is at least as strong and easier to explain.
- Use clustering as a hypothesis-generation tool for campaign ideas or persona work, not as the primary decision engine in version one.

## Limitations

- Results are based on a single holdout split rather than cross-validation.
- Hyperparameter tuning is intentionally limited; this version emphasizes clean baseline comparison over exhaustive search.
- Clustering quality is modest, so any segment narrative should be treated cautiously.
- Version one is analysis-first. A containerized workflow and heavier engineering polish can be added later for stronger reproducibility and collaborator onboarding.
