"""
* **Note:** DNE currently
* **Summary:** Centralized evaluation script for all classification and regression models using identical split definitions, thresholds, metrics, and reporting.
* **Expected Inputs**
* model prediction files from:
	* `data/reports/models/*/val_predictions.parquet`
	* `data/reports/models/*/test_predictions.parquet`
* climatology baseline metrics
* split metadata from:
	* `data/ml/metadata/split_config.json`
* **Expected Outputs**
* `data/reports/evaluation`
* `data/figures/evaluation`
* **Core Leakage Checks**
* train/validation/test periods do not overlap
* no random split used for temporal forecasting
* validation threshold selected before test evaluation
* calibration fitted without test data
* scaler/imputer/model preprocessing fitted on train only
* feature windows are past-only
* target is shifted forward by forecast horizon
* no rows where feature timestamp exceeds target timestamp
* **Classification Metrics**
* HSS
* ROC AUC
* PR AUC
* Brier Score
* Brier Skill Score versus climatology
* Precision
* Recall
* F1
* confusion matrix
* reliability curve
* **Regression Metrics**
* MAE
* RMSE
* bias
* Pearson/Spearman correlation
* tail-error metrics for high-disturbance periods
* **Stratified Evaluation**
* by station
* by month/year
* by magnetic latitude band
* by local time sector
* by event regime if Model 4 is available
* by source availability/missingness state
* **Script TODO**
* Step 1: Load model predictions
* Step 2: Validate prediction schema:
	* `timestamp`
	* `target_time`
	* `station`
	* `y_true`
	* `y_prob` or `y_pred`
* Step 3: Apply fixed validation-selected thresholds to test predictions
* Step 4: Compute global metrics
* Step 5: Compute stratified metrics
* Step 6: Compare models against persistence and climatology
* Step 7: Save summary tables:
	* `classification_metrics_summary.csv`
	* `regression_metrics_summary.csv`
	* `metrics_by_station.csv`
	* `metrics_by_month.csv`
	* `metrics_by_regime.csv`
	* `model_comparison.csv`
* Step 8: Save figures:
	* `roc_curves.png`
	* `precision_recall_curves.png`
	* `reliability_diagram.png`
	* `confusion_matrices.png`
	* `hss_by_station.png`
	* `event_timeline_predictions.png`
"""
