"""
* **Description:** Infer solar-wind or geomagnetic regime probabilities from OMNI-derived state features and output soft regime probabilities for use as additional context features.
* **Model:** Regime-context model
* candidate implementations: Gaussian Mixture Model or weakly supervised LightGBM regime classifier
* **Model Reasoning:** Encodes system state explicitly, such as quiet, CIR-driven, CME-driven, or recovery-like regimes, so downstream classifiers can condition on large-scale magnetospheric context instead of learning it only implicitly.
* **Expected Input**
* `data/ml/classification/{train,val,test}.parquet`
* OMNI-derived feature subset from engineered features
* **Expected Output**
* `data/models/regime_context`
* `data/features/regime_context`
* `data/reports/models/regime_context`
* **Evaluation Metric**
* Silhouette score or BIC for unsupervised clustering path
* Downstream delta in HSS, ROC AUC, and Brier Skill Score when appended to LightGBM or LSTM
* Stratified error analysis by inferred regime
* **Success Criteria**
* Improve downstream classifier HSS by about 0.02 or more, or provide scientifically meaningful error stratification by regime
* Produce stable regime probabilities across validation and test periods
* **Script TODO**
* Select OMNI/state features from train split only
* Fit regime model on the training period only
* Infer soft regime probabilities for train, val, and test
* Save regime-feature parquet files keyed by timestamp and station
* Save model artifact and regime diagnostics
* Optionally rebuild ML-ready datasets with regime probabilities appended
"""
