"""
* **Description:** Linear probabilistic classifier on the engineered feature matrix with L2 regularization.
* **Model:** Logistic Regression
* `sklearn`
* `solver='saga'`
* `class_weight='balanced'`
* regularization strength tuned on validation HSS
* **Model Reasoning:** Establishes the linear ceiling and provides an interpretable coefficient-level view of which features contribute.
* **Expected Input**
* `data/ml/classification/{train,val,test}.parquet`
* **Expected Output**
* `data/models/logistic_regression`
* `data/reports/models/logistic_regression`
* **Evaluation Metric**
* HSS
* ROC AUC
* Brier Skill Score
* Precision/Recall at HSS-optimal threshold
* **Success Criteria**
* Outperform persistence
* Provide a stable linear comparison point for LightGBM and LSTM
* **Script TODO**
* Load ML-ready classification splits
* Build preprocessing pipeline:
	* imputation if needed
	* scaling
	* one-hot or categorical encoding for station if used
* Tune regularization strength on validation HSS
* Sweep decision threshold on validation set
* Save trained model
* Save predictions, coefficients, metrics, and selected threshold
"""
