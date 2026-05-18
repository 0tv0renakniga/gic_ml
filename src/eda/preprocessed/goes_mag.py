#!/usr/bin/env python3
"""
* **Note:** DNE currently
* **Expected Input:** `data/preprocessed/goes_mag`
* **Expected Output:** `data/figures/eda/preprocessed/goes_mag`
* **EDA TODO**
* Confirm complete 1-minute cadence after reindexing
* Check `mag_valid` fraction by satellite/month
* Summarize missingness in:
	* `b_total_nT`
	* `b_gsm_x`, `b_gsm_y`, `b_gsm_z`
	* `b_vdh_x`, `b_vdh_y`, `b_vdh_z`
* Validate orbit sanity filtering:
	* radius
	* longitude
	* latitude
* Plot magnetic field components and quality summaries
"""
