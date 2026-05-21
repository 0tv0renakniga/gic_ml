# Sun-to-Ground GIC Prediction Project Plan

## 1. Project overview

### Mission
Build a scientifically rigorous, leakage-aware Sun-to-ground machine learning pipeline that forecasts harmful ground magnetic disturbances at selected SuperMAG stations using station-level $$dB/dt_H$$ as the primary proxy for GIC risk. Phase 1 is a retrospective proof-of-concept study that builds a full fused Sun $$\rightarrow$$ L1 $$\rightarrow$$ GEO $$\rightarrow$$ LEO $$\rightarrow$$ ground dataset while preserving strict time-order integrity and one-hour-ahead forecasting as the minimum target horizon. [1][2][3][4]

### Project motivation
To current knowledge, few studies have attempted a station-level, leakage-aware forecasting framework that fuses Sun, L1, GEO, LEO, and ground observations into a single end-to-end dataset. This project is motivated by system-level heliophysics priorities and growing interest in LEO-enabled space weather characterization. [5][6][7][4]

### End-to-end chain
- Sun: GOES XRS. [1][8]
- L1 / upstream boundary: OMNI HRO 1-minute solar wind and IMF data shifted to the bow shock nose. [2]
- GEO: GOES magnetometer. [1]
- LEO: Swarm A/B/C magnetic field data with CHAOS or ChaosMagPy support for residual/external-field-oriented processing. [4][9]
- Ground: SuperMAG station perturbation data and derived station-level targets. [10][3]

### Phase 1 scope
Phase 1 includes all five source families in the project data scope:
- SuperMAG
- OMNI HRO
- GOES XRS
- GOES magnetometer
- Swarm A/B/C

Phase 1 therefore has two linked but distinct objectives:
1. Build a leakage-aware, source-audited fused dataset spanning Sun, L1, GEO, LEO, and ground. [2][4][3]
2. Establish a credible benchmark forecasting ladder in which source groups are introduced incrementally so their value can be attributed scientifically rather than assumed. [1]

### Scope boundary
The only major upstream replacement explicitly outside current Phase 1 is replacing OMNI with real-time ACE / DSCOVR ingestion and propagation logic. OMNI remains acceptable for the current retrospective proof-of-concept, but it must be documented as a bow-shock-shifted retrospective product rather than a live operational feed. [2]

### Phase 1 target stations
The initial station set is fixed to four high-latitude / auroral-zone stations with good downloaded coverage:
- YKC
- MEA
- SOD
- ABK

This station set is treated as locked for the first modeling cycle unless coverage audits reveal major data insufficiency. [1][3]

### Core objective
Forecast station-level ground magnetic disturbance one hour ahead at each target station. The default forecast target is station-level $$dB/dt_H$$, not regional pooling, not global smoothing, and not a 20-minute-max target by default. SuperMAG provides the standardized perturbation components needed to derive the horizontal magnitude and its time derivative consistently across stations. [10][3]

### Scientific framing
The project is motivated by the physical propagation chain from solar forcing to upstream solar wind, magnetospheric response, low-Earth-orbit magnetic context, and ground perturbations. Even though the first benchmark model will not necessarily exploit every source family equally, Phase 1 dataset construction must preserve the full chain because that chain is part of the scientific contribution. [5][6][7][4]

### Forecasting goals
#### Goal 1: regression
Predict the continuous station-level value of $$dB/dt_H$$ at $$t+60$$ minutes. This is the primary task because it preserves amplitude information and supports later thresholding experiments.

#### Goal 2: event classification
Predict whether station-level $$dB/dt_H$$ at $$t+60$$ exceeds a fixed threshold derived from training-only statistics or externally justified engineering criteria. Thresholds will not be defined using the full record because that would leak future climatology.

#### Auxiliary target experiments
A secondary ablation will test whether 20-minute forward maxima of $$dB/dt_H$$ improve robustness or simply make the problem easier by smoothing impulsive structure. This is an experiment, not the default formulation.

## 2. Scientific decisions locked for Phase 1

### Decided
- Forecast target: station-level 1-minute $$dB/dt_H$$. [10][3]
- Forecast horizon: one hour ahead minimum, implemented as prediction at $$t+60$$ minutes.
- Target stations: YKC, MEA, SOD, ABK.
- Phase 1 data scope: SuperMAG, OMNI HRO, GOES XRS, GOES magnetometer, and Swarm A/B/C. [1][8][4]
- Evaluation design: strict chronological splits only; no random cross-validation.
- Missingness handling: missingness treated as informative where appropriate.
- Phase label: retrospective proof-of-concept, not operational real-time forecasting. [2]

### Clarified distinction
The project now distinguishes between:
- **Phase 1 data scope**, which includes all committed source families; and
- **Phase 1 benchmark model scope**, which introduces source groups through staged ablations rather than forcing all sources into the first benchmark.

This distinction is required to keep the full-chain scientific objective while preserving interpretable, leakage-audited evaluation.

### Explicitly outside current Phase 1
- Real-time ACE / DSCOVR replacement for OMNI. [2]
- Claims of live operational deployment.
- Claims that all source families improve forecast skill before ablations demonstrate that they do.

## 3. Data sources and source semantics

### SuperMAG ground data
SuperMAG provides standardized magnetometer perturbation data and metadata through a common processing framework, including baseline handling and coordinate standardization described by Gjerloev (2012). These data are the canonical ground source for both target construction and ground-history predictors. [10][3]

#### Phase 1 usage
- Retrieve 1-minute station perturbation components for YKC, MEA, SOD, and ABK. [3]
- Use the same coordinate convention for all stations throughout the project.
- Preserve original missing values and quality-relevant metadata where available. [3]
- Compute project targets from the downloaded perturbation components rather than relying on undocumented pre-derived labels.

### OMNI HRO upstream data
OMNI HRO 1-minute data provide combined solar-wind plasma and IMF quantities shifted to the bow shock nose. These timestamps are not raw spacecraft observation times; they represent a propagated upstream boundary condition product suitable for retrospective coupling studies. [2]

#### Phase 1 usage semantics
- Treat OMNI as a single upstream source family with its own fixed timing interpretation. [2]
- Do not re-propagate OMNI timestamps inside the fusion pipeline. [2]
- Preserve OMNI metadata such as timeshift, interpolation fraction, and observation spacing where available because these may help characterize reliability. [2]

### GOES XRS
GOES XRS is retained in Phase 1 because the project intends to preserve the solar-to-ground chain at the dataset level. XRS fields must still be treated with source-specific timestamp semantics and availability assumptions during fusion and feature engineering. [8][1]

#### Phase 1 usage semantics
- Ingest and standardize XRS data across the selected GOES spacecraft and years. [8]
- Document channel definitions, averaging semantics, and satellite coverage transitions. [8]
- Treat XRS as a Sun-side context source and evaluate its incremental forecasting value through ablation rather than assumption.

### GOES magnetometer
GOES magnetometer remains in Phase 1 because GEO magnetic measurements may capture near-Earth response context not present in upstream OMNI alone. Its scientific usefulness must be evaluated with spacecraft identity, sector geometry, and magnetic-local-time relevance in mind. [1]

#### Phase 1 usage semantics
- Ingest and standardize GOES magnetometer data across selected spacecraft and years.
- Preserve satellite identity and positional context needed for later sector-aware feature engineering.
- Do not assume GOES magnetometer helps uniformly across all stations or MLT sectors.

### Swarm A/B/C
Swarm A/B/C remain in Phase 1 because the project explicitly aims to include LEO context in a full-chain forecasting dataset. The relevant Swarm magnetic product family for this work is the low-rate Level-1b magnetic product `SW_MAGx_LR_1B`, which provides calibrated vector and scalar magnetic measurements with time, position, and quality flags suitable for later residual analysis and CHAOS-based subtraction workflows. [4][9]

#### Phase 1 usage semantics
- Ingest Swarm A/B/C LR1B magnetic data with time, position, vector field, scalar field, and quality flags preserved. [4]
- Treat LR1B as the raw magnetic starting point, not as a ready-made FAC proxy. [4]
- Plan for later subtraction of internal and crustal field contributions with CHAOS or ChaosMagPy before generating station-relevant LEO features. [9][4]
- Evaluate Swarm contribution through controlled ablations after baseline dataset and target construction are stable.

## 4. Target definition

### Primary target
For each station $$s$$ and issue time $$t$$, define the prediction target as the station-level horizontal magnetic perturbation time derivative at $$t+60$$ minutes:
$$
y_{s,t} = (dB/dt_H)_{s,t+60}
$$

This is the default Phase 1 target because it aligns with the project objective of forecasting harmful ground disturbance rates rather than only total perturbation amplitude.

### Ground-field construction
For each station and minute:
$$
dB_H(t) = \sqrt{dB_N(t)^2 + dB_E(t)^2}
$$

Then derive $$dB/dt_H$$ causally from the minute-resolved $$dB_H$$ series using a backward-looking finite difference or another explicitly causal method documented in the target specification.

### Auxiliary targets
The following are retained for ablation only:
- 20-minute forward maximum of $$dB/dt_H$$.
- 20-minute forward maximum of $$dB_H$$.
- Threshold-exceedance labels on top of either of the above.

These auxiliary targets may help compare against literature choices, but they are not the default project objective.

## 5. Timing and leakage doctrine

### Core rule
All features used to predict $$y_{s,t}$$ must be strictly past-facing relative to the issue time. Time-order correctness is a hard requirement across source-specific preprocessing, fusion, feature engineering, scaling, thresholding, and model evaluation.

### Required timestamp fields
Every processed table should preserve, where meaningful:
- `physical_time`
- `source_time`
- `available_time`

Phase 1 may use simplified availability semantics for some retrospective products, but the schema must reserve these fields for every source family because the fused dataset spans very different timing semantics across Sun, L1, GEO, LEO, and ground. [2][8][4]

### Leakage prohibitions
- No random train/test splitting.
- No normalization using future periods.
- No threshold selection using the full dataset.
- No target aggregation that accidentally looks into the future without being explicitly defined as the label.
- No use of future station values when creating rolling features.
- No symmetric smoothing or interpolation that borrows from future timestamps.
- No inadvertent double propagation of OMNI data. [2]
- No GEO or LEO feature construction that uses future orbital context.

### Evaluation split doctrine
Use chronological blocks only. Final test years must remain untouched during feature design, hyperparameter tuning, and threshold selection.

## 6. Phase 1 source strategy

### Principle
The project needs a large, end-to-end fused dataset in Phase 1, but scientific attribution still requires a staged modeling ladder. Therefore, Phase 1 separates dataset construction from source-value claims.

### Phase 1 dataset track
Build source-native interim products and a fused issue-time table spanning:
- SuperMAG
- OMNI HRO
- GOES XRS
- GOES magnetometer
- Swarm A/B/C

### Phase 1 benchmark modeling track
Introduce source families in controlled ablations:
1. Ground only
2. Ground + OMNI
3. Ground + OMNI + GOES XRS
4. Ground + OMNI + GOES XRS + GOES magnetometer
5. Ground + OMNI + GOES XRS + GOES magnetometer + Swarm

This is the minimum structure required to support claims about incremental source value.

## 7. OMNI variable policy

### Principle
Variable selection must balance physical relevance, redundancy control, and leakage safety. The Phase 1 OMNI export should emphasize upstream plasma and IMF drivers plus metadata needed for reliability auditing. [2]

### Safe core OMNI predictors for Phase 1
- IMF magnitude $$|B|$$. [2]
- IMF components $$B_x$$, $$B_y$$, $$B_z$$ in GSM coordinates. [2]
- Solar-wind speed and velocity components $$V$$, $$V_x$$, $$V_y$$, $$V_z$$. [2]
- Proton density. [2]
- Proton temperature. [2]
- Flow pressure. [2]
- Optional secondary variables such as plasma beta or $$E_y$$, with clear documentation if retained. [2]

### OMNI metadata and quality fields to download
- Percent interpolated. [2]
- Timeshift, sec. [2]
- Time between observations, sec. [2]
- IMF spacecraft ID and plasma spacecraft ID. [2]
- Fine-scale points in IMF averages and plasma averages where available. [2]

### OMNI variables to exclude from Phase 1 predictors
- AE, AL, AU. [2]
- SYM/H, SYM/D, ASY/H, ASY/D. [2]

These indices may still be downloaded for analysis or documentation, but they should not be used as core predictors in the first forecasting ladder because they are too close to terrestrial response variables.

## 8. Data pipeline plan

### Existing repository structure
The current project structure is a workable starting point:

```text
├── data
│   ├── fused
│   ├── interim
│   │   ├── goes_mag
│   │   ├── goes_xrs
│   │   ├── omni
│   │   ├── substorms
│   │   ├── supermag
│   │   └── swarm
│   ├── ml_ready
│   └── raw
│       ├── goes_mag
│       ├── goes_xrs
│       ├── omni
│       ├── substorms
│       ├── supermag
│       └── swarm
├── docs
│   ├── architecture
│   │   └── sun_to_groud_gic_project_plan.md
│   ├── milestones
│   ├── research
│   └── tutorials
└── src
│   ├── download
│   └── eda
```

### Required source-code expansion
To support the full-chain Phase 1 plan, the `src` tree should be expanded to separate ingestion, preprocessing, targets, features, fusion, and split logic:

```text
src
├── download
├── preprocess
├── targets
├── features
├── fuse
├── splits
├── modeling
└── eda
```

### Responsibilities by module
- `src/download/`: source-specific raw data acquisition only.
- `src/preprocess/`: convert raw source files into cleaned, source-native interim tables.
- `src/targets/`: derive SuperMAG station targets only.
- `src/features/`: build source-family features with explicit causal windows.
- `src/fuse/`: assemble issue-time master tables.
- `src/splits/`: create chronological train/validation/test splits.
- `src/modeling/`: baselines, ablations, calibration, and evaluation.
- `src/eda/`: source-specific and fused-data diagnostics.

## 9. Phase 1 implementation order

### Step 1: refine download scripts and source contracts
Before generating `target_and_timing_spec.md`, harden all download and source-ingestion scripts so the raw dataset is stable, reproducible, and well documented. This is the immediate next step requested for the project.

#### Required source-script focus
- SuperMAG download script and export conventions. [3]
- OMNI HRO export selection and parser. [2]
- GOES XRS download and normalization logic. [8]
- GOES magnetometer download and satellite-year bookkeeping.
- Swarm LR1B download / conversion audit with required field preservation. [4]

### Step 2: freeze documentation contracts
Create and maintain the following architecture documents:
- `docs/architecture/sun_to_ground_gic_project_plan.md`
- `docs/architecture/target_and_timing_spec.md`
- `docs/architecture/validation_protocol.md`
- `docs/architecture/data_contracts.md`

### Step 3: implement ground target pipeline
Build the SuperMAG target-construction module first because every later table, split, and metric depends on an unambiguous target definition. [3]

### Step 4: preprocess each source family
Build source-native preprocessing modules for OMNI, GOES XRS, GOES magnetometer, and Swarm before attempting full fusion.

### Step 5: build issue-time fused table
Fuse station history, station metadata, OMNI, GOES XRS, GOES magnetometer, and Swarm-derived features into a single issue-time master table for YKC, MEA, SOD, and ABK.

### Step 6: generate chronological splits and baselines
Implement splits and baseline ablations only after the fused table is reproducible and leakage-audited.

## 10. Source-specific processing requirements

### SuperMAG processing
- Download station data for YKC, MEA, SOD, and ABK. [3]
- Standardize columns and units.
- Audit coverage and gaps by station and year.
- Compute $$dB_H$$ and causal $$dB/dt_H$$.
- Materialize station-history features separately from the raw target table.

### OMNI processing
- Download OMNI HRO 1-minute data. [2]
- Convert ASCII exports to parquet or equivalent columnar storage.
- Preserve exact units, timestamps, source IDs, and reliability metadata. [2]
- Compute project-specific derived coupling features in code.

### GOES XRS processing
- Download selected GOES XRS records for the project period. [8]
- Standardize channel names and units.
- Audit spacecraft transitions, missingness, and cadence.
- Preserve satellite identity for later ablations.

### GOES magnetometer processing
- Download selected GOES magnetometer records.
- Standardize field components, coordinates, and satellite identity.
- Audit gaps, discontinuities, and sector coverage.
- Preserve positional metadata needed for station-relevance logic.

### Swarm processing
- Use Swarm A/B/C LR1B magnetic products as the raw magnetic input. [4]
- Preserve time, position, `B_NEC`, scalar field, and relevant quality flags. [4]
- Plan for CHAOS-based internal/crustal field subtraction before generating residual-based features. [9][4]
- Audit local-time coverage, orbit sampling, and gaps by spacecraft.

## 11. EDA plan

### Source-specific EDA before fusion
Each source family must be analyzed independently before multimodal joins are trusted.

#### SuperMAG EDA
- Coverage by station and year.
- Missingness and outage periods.
- Distributions of $$dB_H$$ and $$dB/dt_H$$ by station.
- Stratification by season, UT, and MLT where available. [3]
- Event rarity under candidate thresholds.

#### OMNI EDA
- Coverage and missingness by year.
- Distribution and extremes of $$B_z$$, speed, pressure, density, and derived coupling terms. [2]
- Timeshift and interpolation diagnostics. [2]

#### GOES XRS EDA
- Coverage by satellite and year. [8]
- Flare spikes, dynamic range, and missingness.
- Cross-satellite continuity checks. [8]

#### GOES magnetometer EDA
- Coverage by satellite and year.
- Noise, discontinuities, and sector-dependent behavior.
- Availability relative to station MLT sectors.

#### Swarm EDA
- Coverage by spacecraft and year. [4]
- Orbit and local-time sampling patterns.
- Quality-flag failure rates. [4]
- Residual-field processing readiness.

### Fused-data EDA
After issue-time fusion, audit:
- Joined row counts by station and year.
- Missingness rates after fusion by source family.
- Feature freshness and lag-window completeness.
- Event prevalence by station.
- Potential leakage in rolling features and joins.
- Source-group contribution diagnostics through ablations.

## 12. Modeling plan for Phase 1

### Baseline ladder
1. Ground only.
2. Ground + OMNI.
3. Ground + OMNI + GOES XRS.
4. Ground + OMNI + GOES XRS + GOES magnetometer.
5. Ground + OMNI + GOES XRS + GOES magnetometer + Swarm.

### Models in initial scope
- Persistence rule.
- Climatology baseline for event-rate reference.
- Regularized linear model.
- Tree-based gradient boosting model with native missing-value handling.

### Models deferred
- Sequence models such as LSTM.
- Regime-context models.
- Global graph or diffusion architectures.

These are deferred because the primary uncertainty remains data construction, target integrity, and source-specific causal validity.

## 13. Validation protocol

### Split design
Use chronological train / validation / test blocks only. Final held-out test periods must remain untouched during feature design, threshold selection, and hyperparameter tuning.

### Threshold discipline
Event thresholds must be derived only from training periods or from externally justified engineering definitions. Using the full 2015–2024 record to define thresholds would leak future climatology.

### Metrics
#### Regression
- MAE
- RMSE
- Event-weighted error
- Correlation

#### Classification
- Precision-recall AUC
- Recall at fixed false-alarm rate
- Brier score
- Reliability diagnostics
- Heidke Skill Score if event framing is adopted

### Required reporting slices
- By station
- By season
- By MLT sector where feasible
- By event severity band
- By source-group ablation stage

## 14. What remains unresolved

These items are intentionally reserved for later architecture documents and source-specific contracts:
- Exact formula and implementation details for causal $$dB/dt_H$$ computation.
- Final event-threshold values.
- Exact train / validation / test year boundaries.
- Exact GOES spacecraft lists.
- Exact GOES magnetometer feature semantics.
- Exact Swarm residual feature construction and station-relevance mapping.
- Criteria for later migration from OMNI to true real-time ACE / DSCOVR inputs.

## 15. Immediate next actions

1. Finalize this revised project-plan document as the Phase 1 architecture contract.
2. Refine and audit all download scripts so raw data acquisition is rock solid across SuperMAG, OMNI, GOES XRS, GOES magnetometer, and Swarm. [3][2][8][4]
3. Only after download-script refinement, generate `docs/architecture/target_and_timing_spec.md`.
4. Implement source-native preprocessing modules.
5. Build the target pipeline and issue-time fused table.

The project should not proceed to strong claims about forecast skill contributions from GEO or LEO sources until the full-chain dataset, download logic, and timing semantics are stable and leakage-audited. [2][4][3]
