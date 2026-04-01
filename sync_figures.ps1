$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$docsAssets = Join-Path $repoRoot "docs\assets"
New-Item -ItemType Directory -Force -Path $docsAssets | Out-Null

$figureMap = @{
  "figures\churn_classification\roc_curves.png" = "roc_curves.png"
  "figures\spend_prediction\multifeature_regression_actual_vs_predicted.png" = "multifeature_regression_actual_vs_predicted.png"
  "figures\spend_prediction\single_feature_model_comparison_r2.png" = "single_feature_model_comparison_r2.png"
  "figures\customer_segmentation\kmeans_pca_clusters.png" = "kmeans_pca_clusters.png"
}

Write-Host "Syncing GitHub Pages figures..."
foreach ($sourceRelative in $figureMap.Keys) {
  $sourcePath = Join-Path $repoRoot $sourceRelative
  $targetPath = Join-Path $docsAssets $figureMap[$sourceRelative]

  if (Test-Path $sourcePath) {
    Copy-Item -Path $sourcePath -Destination $targetPath -Force
    Write-Host "Copied $sourceRelative -> docs\assets\$($figureMap[$sourceRelative])"
  }
  else {
    Write-Warning "Missing figure: $sourceRelative"
  }
}

Write-Host "Done. Review docs/assets/ before pushing."
