"""
* **Note:** DNE currently
* **Summary:** Inspect engineered features for quality, leakage risk, feature availability, event rates, and train/validation/test split suitability.
* **Expected Input**
* `data/features/engineered`
* **Expected Output**
* `data/figures/features`
* **Role**
* half EDA
* half feature quality control
* half leakage inspection
* half train/test period selection
* **Script TODO**
* Step 1: Load engineered feature files
* Step 2: Verify no duplicate `station/timestamp` rows
* Step 3: Verify `target_time > timestamp`
* Step 4: Verify lag/rolling columns are past-only
* Step 5: Check target leakage suspects:
	* columns containing future target values
	* accidental use of shifted labels
	* centered rolling windows
	* post-event station disturbance features
* Step 6: Summarize feature missingness by:
	* source group
	* station
	* month
* Step 7: Summarize classification event rate by:
	* station
	* month
	* year
	* magnetic latitude band
* Step 8: Summarize regression target distribution
* Step 9: Identify candidate train/validation/test periods
	* train: earlier years
	* validation: recent pre-test year/period
	* test: final held-out period, e.g. 2024
* Step 10: Save inspection CSVs:
	* `feature_missingness_summary.csv`
	* `event_rate_by_station_month.csv`
	* `target_distribution_summary.csv`
	* `candidate_split_summary.csv`
	* `leakage_check_report.csv`
* Step 11: Save diagnostic figures:
	* `event_rate_by_month.png`
	* `event_rate_by_station.png`
	* `feature_missingness_heatmap.png`
	* `target_distribution.png`
	* `split_timeline.png`
"""
