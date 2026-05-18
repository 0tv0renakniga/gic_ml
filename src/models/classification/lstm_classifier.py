"""
* **Description:** Temporal sequence model trained on fixed-length lookback windows for one-hour-ahead binary classification.
* **Model:** LSTM with dropout/recurrent dropout and focal loss
* **Expected Input**
* `data/ml/classification/{train,val,test}.parquet`
* or sequence tensors from:
	* `data/ml/sequence`
* **Expected Output**
* `data/models/lstm_classifier`
* `data/reports/models/lstm_classifier`
* `data/figures/models/lstm_classifier`
* **Model Reasoning**
* Learns temporal structure end-to-end
* May capture higher-order evolution of:
	* southward Bz excursions
	* pressure impulses
	* rapid disturbance growth
* Provides comparison against tabular lag/rolling feature approach
* **Evaluation Metric**
* HSS
* ROC AUC
* Brier Skill Score
* Precision/Recall
* DeLong test on AUC versus LightGBM if implemented
* **Success Criteria**
* `HSS >= Model 5` on 2024 test set
* still informative if lower, because it characterizes whether temporal memory adds skill
* **Script TODO**
* Build sequence windows with past-only lookback
* Recommended lookbacks:
	* 60 minutes
	* 120 minutes
	* 180 minutes
* Ensure windows do not cross split boundaries
* Train LSTM with focal loss
* Tune threshold on validation HSS
* Evaluate on test set
* Save predictions, metrics, model weights, and training curves
"""
