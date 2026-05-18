# Milestone 3: Second Progress Report

## Overview

* **Summary:** Project context + model details. Create slides and video presentation

### Context
* **Team id:** say group 6, working solo, and brief about me
* **Problem Statement:** polished from *Milestone 2* deliverable
* **Dataset:** description of dataset sources
* **Pipeline and EDA Summary:**

### Model
* **Model Structure**
* **Feature Identification**
* **Training data used**
* **Evaluation and intermediate results**
* **Tuning(to whatever extent done)**
* **Testing and test results**
* **Result interpretation**

### Progress Update
* Goals at start vs where you are now
* **Progress against goals**
* **Gap between where you wanted vs where you are**
* **Risk from gap**
* **Plan to mitigate risk**

## Video Recording
* **Summary:** Slides + Code walk through and demo

### Part A: Present you slides
* All parts of you presentation
* 10 to 12 minutes
* *Make sure to practice and make it a work of art*

### Part B: Code Walkthrough + Live demo
* Using git repo: *how well organized?*
* Live demo the tests: *have scripts to generate plots so they can be shown during live demo*
* 10 minutes max

## Rubric (20 pts total)

### EDA (10 pts)

* Details in your presentation
    * I am looking for the details of your effort with focus on post EDA activities. However you need to ensure the presentation is complete in that it sets context appropriately with the problem definition, dataset description, literature survey, pipeline and EDA activities you did. Most of the focus of the presentation should be on Model structure, feature selection and evaluation.
    * Missing one key element or context (-2 pts)
    * Missing more than 1 key element or context (-6 points)

### GIT Walk Through (7 pts)
* Walk through your GIT repository 
    * Walk through your notebooks and other code artifacts in your GIT repo. 
    * It's about the content the quality of presentation is being graded separately.
    * The repository is missing content, or key features are not covered in the presentation.(-2 pts)
    * The repository explanation is missing multiple content sources, and key features are not covered in the presentation. (-4 pts)

### Presentation Quality (3 pts)
* Quality of the presentation and Video
    * How good are the slides - brief but conveys all it needs to.
    * Well thought through and rehearsed presentation.
    * The slides are either too brief or contain too much information, which distracts the viewer from the project's key points. The timing of the presentation exceeds the required time or is not thoughtful or rehearsed. (-1 pt)
    * The presentation is missing key explanations required for understanding the content of the project. (-2 pts)

---

# Milestone 1 feedback
* You have to address this

* Your problem statement is very clear overall, but please specify whether the model is built separately for each target station or jointly across all stations. This would make the prediction setup even more precise.

* Your literature review is strong, but your novelty claim should be framed a bit more precisely. Please clarify which parts of the project are methodological contributions versus dataset, coverage, or evaluation extensions relative to prior work.

* The proposal introduces multiple model levels (persistence, climatology, logistic regression, LightGBM, LSTM), but the role of the logistic regression reference and the exact comparison plan could be stated a bit more explicitly.

* Explain more explicitly how persistence, climatology, logistic regression, LightGBM, and LSTM will each be used in the final evaluation.

---

# Milestone 2 feedback
* Add a final output schema table. List the target, timestamp, station ID, major solar/solar-wind/geospace features, lag features, rolling features, missingness flags, and train/test split columns. This would make the fused dataset much easier to verify.

* The biggest modeling issue is false alarms. ROC-AUC is high, but FAR above 0.82–0.91 means the model may not be operationally useful yet. Add a plan for threshold selection based on HSS, precision-recall tradeoff, and calibration. Report confusion matrices at chosen thresholds for each station.

* Probability calibration should be treated as a core modeling task, not just a side note. Add reliability diagrams, Brier score/BSS by station, and calibrated versus uncalibrated model comparisons. For hazard forecasting, a probability that is badly calibrated can be misleading even if ROC-AUC is high.

* Add a feature table with representative features from each category. Include feature name, formula, source data, lag/window, physical reason, and whether it is available at prediction time. This is especially important for physics-derived and lagged features.

* Clarify the forecast lead time and lag construction. State exactly what time the model predicts for and which past windows are allowed as input. For example, “to predict station event at time t, features may use data from t-60 to t, but not after t.” This prevents ambiguity about temporal leakage.
