"""
* **Description:** Primary nonlinear classifier on fused Sun/L1/GEO/LEO/ground feature matrix.
* **Model:** `lightgbm.LGBMClassifier`
* **Expected Input**
* `data/ml/classification/{train,val,test}.parquet`
* optionally `data/features/regime_context`
* **Expected Output**
* `data/models/lightgbm_main`
* `data/reports/models/lightgbm_main`
* `data/figures/models/lightgbm_main`
* **Model Reasoning**
* Strong tabular model
* Handles mixed source availability
* Handles missing values natively
* Supports SHAP-based source attribution
* Computationally efficient for threshold tuning and ablations
* **False-positive Mitigation Strategy**
* tune `scale_pos_weight` in range `5–20`
* sweep decision threshold on validation PR curve
* select threshold by maximum HSS
* apply isotonic probability calibration
* tune against HSS rather than accuracy
* **Evaluation Metric**
* HSS, primary
* ROC AUC
* Brier Skill Score
* Precision/Recall at operational threshold
* reliability diagram
* confusion matrix
* **Success Criteria**
* `HSS > 0.35` on 2024 test set
* `BSS > 0.10` relative to climatology
* `Precision > 0.50` at HSS-optimal threshold
* outperforms Models 1–3
* **Script TODO**
* Load ML-ready classification splits
* Optionally append regime probabilities
* Tune hyperparameters on validation period
* Tune decision threshold on validation HSS
* Calibrate probabilities with validation/calibration split
* Evaluate on held-out test period
* Save model, predictions, metrics, threshold, feature importances
* Save SHAP outputs grouped by source:
	* OMNI
	* GOES XRS
	* GOES MAG
	* Swarm
	* SuperMAG/history
	* station/local-time features
"""
