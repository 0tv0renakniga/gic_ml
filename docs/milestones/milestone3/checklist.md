# Sun-to-Ground GIC Prediction Project

## Project overview

### End-to-end chain
- Sun: GOES XRS
- L1: OMNI solar wind
- GEO: GOES magnetometer
- LEO: Swarm A/B/C + ChaosMagPy
- Ground: GIC proxy from SuperMAG \(dB/dt_H\)

### Core objective
Build an end-to-end Sun-to-ground machine learning pipeline that predicts harmful ground magnetic disturbances using satellite and ground observations across the full propagation chain. The target is ground \(dB/dt_H\) at selected SuperMAG stations, likely a small set of high-latitude stations, using \(dB/dt_H\) as a proxy for harmful GICs as outlined in Chen 2025.

### Physical story
Energetic particles released from the Sun, especially during solar flares and CMEs, are carried toward Earth by the solar wind. OMNI provides L1 upstream solar-wind quantities such as velocity and density. If particles are injected toward Earth, GOES magnetometer data helps characterize solar-wind plus magnetosphere coupling. As energy moves closer to Earth, field-aligned currents (FACs) act as a path that channels energy into the ionosphere. This transfer excites ionospheric particles, which later emit photons as they relax, producing aurora borealis and aurora australis. This same coupled Sun–solar-wind–magnetosphere–ionosphere process can also drive geomagnetic disturbances that induce harmful ground effects; insert the project’s explicit explanation of how ionospheric and geoelectric variability leads to GIC risk.

### Forecasting goals
#### Goal 1: classification
Predict whether ground \(dB/dt_H\) will exceed a threshold at least 1 hour prior. This is a binary classification task.

#### Goal 2: regression
Predict the float value of \(dB/dt_H\) at each station at least 1 hour prior, with an emphasis on pushing useful forecasting beyond 1 hour.

### Target stations
- [INSERT STATIONS SELECTED]
- Likely high-latitude stations, consistent with Chen 2025 and the practical difficulty of the task.

---

## Data sources and processing plan

### 1) Sun processing
#### Data source
- Download GOES XRS data
- [INSERT SCRIPT NAME/LOC]

#### Required documentation
- Detail all GOES birds used
- Detail instrument data, including what it is and legacy vs. modern distinctions
- [INSERT DOC NAME/LOC]

#### Processing tasks
- Convert [INSERT FILE TYPE (MAYBE netCDF)] to parquet
- [INSERT SCRIPT NAME/LOC]
- Perform EDA on raw and cleaned data over 2015 to 2024
- [INSERT SCRIPT NAME/LOC]
- Feature engineering
- [INSERT SCRIPT NAME/LOC]

### 2) L1 processing
#### Data source
- Download OMNI data
- Note: OMNI product selection is currently unresolved; ACE/DSCOVR integration may be deferred or omitted for now.

#### Required documentation
- Explain what OMNI data is

#### Processing tasks
- Convert ASCII to parquet
- Perform EDA on raw data
- Feature engineering, including Newell coupling and related derived variables

### 3) GEO processing
#### Data source
- Download GOES magnetometer data
- [INSERT SCRIPT NAME/LOC]

#### Required documentation
- Detail all GOES birds used
- Detail instrument data, including what it is and legacy vs. modern distinctions
- [INSERT DOC NAME/LOC]

#### Processing tasks
- Convert [INSERT FILE TYPE (MAYBE netCDF)] to parquet
- [INSERT SCRIPT NAME/LOC]
- Perform EDA on raw and cleaned data over 2015 to 2024
- [INSERT SCRIPT NAME/LOC]
- Feature engineering
- [INSERT SCRIPT NAME/LOC]

### 4) LEO processing
#### Data source
- Download Swarm A/B/C magnetometer data
- [INSERT SCRIPT NAME/LOC]

#### Required documentation
- Detail all birds used
- Detail process
- Detail instrument data, including what it is and legacy vs. modern distinctions
- [INSERT DOC NAME/LOC]

#### Processing tasks
- Convert zip to cdf to parquet
- [INSERT SCRIPT NAME/LOC]
- Perform EDA on raw and cleaned data over 2015 to 2024
- [INSERT SCRIPT NAME/LOC]
- Feature engineering
- [INSERT SCRIPT NAME/LOC]

#### Important note
Magnetometer data by itself has not been strong enough in previous model attempts, so a proxy for FACs is needed. This is non-trivial and requires the detailed steps listed below.

### 5) SuperMAG processing
#### Data sources
- Download substorm data via the SuperMAG website, currently described as manual click-and-point downloads by multiple people
- Download challenge data; current format details are unresolved, noted as zip/challenge date/IDL-related files
- Download SuperMAG station data
- [INSERT SCRIPT NAME/LOC]

#### Required documentation
- Detail all stations used, likely high-latitude stations from Chen 2025, both because the task is hard and because poor results are easier to explain there
- Detail the different people contributing substorm data and how their methods differ
- [INSERT DOC NAME/LOC]

#### Processing tasks
- Convert individual files
- [INSERT SCRIPT NAME/LOC]
- Perform EDA on raw and cleaned data over 2015 to 2024
- [INSERT SCRIPT NAME/LOC]
- Feature engineering
- [INSERT SCRIPT NAME/LOC]

### 6) Data fusion resources
#### HelioML
Primary resource:
- [https://helioml.org](https://helioml.org)

Primary recommendations:
- Chapter 7: Automated Detection Of Magnetopause Crossings
  - File: `book/08/Automated_Detection_Of_Magnetopause_Crossings.md`
  - Notebook: `book/08/notebook.ipynb`
  - Context: focuses on the magnetopause, where the solar wind meets Earth’s magnetic field; this is a primary site of energy transfer and coupling.
- Chapter 8: Forecasting Relativistic Electrons in the Outer Radiation Belt
  - File: `book/09/Forecasting_Relativistic_Electrons_Outer_Radiation_Belt.md`
  - Notebook: `book/09/notebook.ipynb`
  - Context: directly relevant to GEO/LEO coupling because it addresses the impact of solar activity on high-energy particles in the magnetosphere.

Additional relevant content:
- Chapter 4: Scintillation Prediction
  - File: `book/05/Scintillation_Prediction.md`
  - Notebook: `book/05/notebook.ipynb`
  - Context: machine learning methods for predicting high-latitude ionospheric phase scintillation, a specific effect of magnetosphere–ionosphere coupling driven by solar-wind conditions.
- Chapter 9: Unsupervised Classification of Solar Wind Source Regions
  - File: `book/10/Unsupervised_Classification_of_Solar_Wind_Source_Regions.md`
  - Notebook: `book/10/notebook.ipynb`
  - Context: useful for characterizing the solar wind at L1 before it interacts with the magnetosphere.

Additional references:
- Leakage-aware multimodal data fusion inspiration:
  - “A Leakage-Aware Multimodal Machine Learning Framework for Nutrition Supply–Demand Forecasting Using Temporal and Spatial Data Fusion”
  - [https://www.mdpi.com/2073-431X/15/3/156](https://www.mdpi.com/2073-431X/15/3/156)
- “Machine Learning for Space Weather” (Camporeale et al., Elsevier)
  - Focus: transition from L1 solar-wind observations to impacts at LEO and GEO, including case studies on predicting indices like Dst or Kp using SuperMAG-like inputs.
- “Deep Learning for the Earth Sciences” (Gustau Camps-Valls et al.)
  - Focus: causal time-series modeling and non-leaky lag construction in systems with physical propagation delays, noted here with reference to Bloch, 2023.

---

## LEO feature engineering steps

### 1. Data acquisition and preparation
- Download multi-mission data from:
  - Swarm constellation, launched 2013
  - CHAMP, 2000–2010
  - Ørsted, launched 1999
- These missions provide continuous, high-resolution global monitoring required for modern field models.
- Target absolute measurements from dedicated satellite missions and geomagnetic observatories rather than variometer stations.
- Observatories measure the absolute magnetic field, which is necessary for studying slow variations such as those from Earth’s core.

### 2. Isolate external field components
- Use ChaosMagPy to evaluate the CHAOS model series.
- Compute and subtract:
  - Internal core field, including secular variation
  - Static crustal field
- The residual signal is the external field contribution caused by electric currents in the ionosphere and magnetosphere, which are the primary regional GIC drivers.

### 3. Coordinate system alignment
- Convert satellite data to the North-East-Center (NEC) local Cartesian frame.
- Use Quasidipole (QD) coordinates through ChaosMagPy to organize processes along Earth’s main field morphology.
- QD coordinates are important for ionospheric studies because conductivity is highly anisotropic along magnetic field lines.
- Because QD is nonorthogonal, compute smooth basis vectors using efficient algorithms such as those available in ChaosMagPy.
- Use those basis vectors to rotate magnetic field components correctly into the QD frame.

### 4. Construct the FAC proxy
- Solve the current continuity relation instead of using a simple curl-based approach.
- Use:
  \[
  J_{||} = \hat{b} \cdot \nabla V \times \nabla P
  \]
  where \(\hat{b}\) is the unit vector along the magnetic field at ionospheric altitude.
- Map FACs to the ionosphere by solving for electrostatic potential on the ionospheric shell:
  \[
  \nabla \cdot (-\Sigma \cdot \nabla \Phi) = J_{||} \sin I
  \]
- Integrate time variation across 2015–2024 and account for regular updates to IGRF or CHAOS to capture secular variation and geomagnetic jerks.

---

## Data fusion and joining strategy

### Spatiotemporal synchronization problem
Joining these datasets is fundamentally a spatiotemporal synchronization problem across four different physical “clocks” defined by distance and propagation to Earth.

### Hierarchy of latency
| Source | Physics | Lead time (approx.) | Data role |
|---|---|---:|---|
| GOES XRS | Photons (X-rays) | 0 mins | Instantaneous state of the Sun |
| L1 (ACE/DSCOVR or OMNI) | Particles (solar wind) | 30–90 mins | Upstream boundary conditions |
| GEO/LEO | Magnetospheric | Real-time | In-situ plasma/field response |
| SuperMAG | Ground-based | Real-time | Global ionospheric/ground impact |

### Synchronization protocol
#### Resample to a common cadence
- Most SuperMAG and OMNI data are 1-minute or 5-minute.
- GOES XRS may be higher cadence, such as 1-second or 1-minute.
- Resample all sources to a common target resolution.
- Use mean aggregation, not interpolation, to avoid smearing future information into the past.

#### Shift L1 before joining
- Do not join raw L1 timestamps directly.
- Use shifted L1 data.
- Physical delay:
  \[
  \Delta t = \frac{X_{L1}}{V_x}
  \]
- If raw DSCOVR is used, perform this propagation shift manually before joining.
- If OMNI is used, note that OMNI already provides a shifted version.

#### Align coordinate systems
- Convert GEO and LEO positions to a consistent coordinate system such as GSM or SM before joining.
- Measurement meaning depends on position relative to structures such as the magnetotail.

---

## Non-leaky feature design and validation

### Constructing the feature vector
For a prediction at time \(t\), the feature vector \(X_t\) must be a snapshot of the past.

#### GOES XRS lags
- Focus on the derivative:
  \[
  \frac{dF}{dt}
  \]
- A rapidly rising X-ray flux is more predictive than a high but stable flux.
- Include lags at:
  - \(t-5\) minutes
  - \(t-10\) minutes
  - \(t-30\) minutes

#### L1 lags
- L1 is upstream, so its current value can become a future indicator for Earth if used incorrectly.
- To remain non-leaky, ensure \(L1_t\) corresponds to the value physically measured at L1 at \(t-\Delta t\).

#### GEO/LEO persistence
- Include history features such as rolling means of electron flux over the last 3 hours to capture magnetospheric priming.

### Operational leakage prevention
#### Data availability latency
- Real-time availability matters, not just event timing.
- Example: if GOES XRS requires 5 minutes to process and publish, then using \(XRS_t\) to predict \(Event_t\) is operationally leaky.

#### Buffer rule
Introduce a mandatory real-time availability buffer, for example 5–10 minutes, for all streams.

#### Example implementation
\[
X_{features} = [XRS_{t-10}, L1_{t-60}, GEO_{t-5}, SuperMAG_{t-1}]
\]

### Advanced XRS + L1 features
- Newell coupling index:
  \[
  V^{4/3} B_t^{2/3} \sin^{8/3}(\theta/2)
  \]
- X-ray integrated flux over a 1-hour sliding window
- Purpose: represent total energy input and ionospheric conductivity response that SuperMAG may detect later

### Validation strategy
#### Strict walk-forward validation
Never use random K-fold cross-validation.

Use time-ordered splits such as:
- Train: 2020–2022 | Test: 2023
- Train: 2020–2023 | Test: 2024

Reason:
- Prevent leakage across time
- Prevent learning solar-cycle-specific structure and applying it backward

#### Gap validation
- Leave a 2-hour gap between training and validation periods.
- Space-weather events are highly correlated, so a 1-minute separation is not sufficient.

---

## Goal-specific modeling design

### Unified dataset architecture
Build a master table indexed on standardized universal time \(t_{UTC}\). Since SuperMAG is the target source, every other dataset is shifted or aggregated relative to the ground magnetometer clock.

#### Join keys
- Primary key: `Timestamp_UTC` at 1-minute or 5-minute resolution
- Secondary key: `Station_ID` for station-specific prediction, especially Goal 2, with lat/long and MLAT/MLT support

### Detailed joining strategy

#### A. GOES XRS: the T-minus 8 minute signal
- X-rays travel at the speed of light.
- Their effect on ionospheric conductivity, and therefore on \(dB/dt\), is nearly instantaneous.
- Join logic: use raw \(t_{UTC}\)
- Feature role: “state of the Sun”
- If a major flare occurs at \(t-60\), it is a strong precursor for ionospheric conditions at \(t\), especially for Goal 2

#### B. L1 solar wind: the T-minus 45 to 60 minute signal
- Solar-wind speed is sub-relativistic, roughly 300–800 km/s.
- Use ballistic propagation:
  \[
  t_{Earth} = t_{L1} + \frac{X_{L1}}{V_{sw}}
  \]
- Do not join \(V_{sw}\) at raw \(t\).
- Join the value that was at L1 at \(t-\Delta t\).
- If using OMNI, prefer the 1-minute OMNI product that is already shifted to the Earth’s bow nose.
- Feature role: primary driver for the 1-hour forecast
- If \(V_{sw}\) or \(B_z\) spikes at L1, it is the most reliable predictor of \(dB/dt\) spikes about 60 minutes later

#### C. GEO/LEO in-situ data
- Join based on magnetic local time (MLT)
- A GOES GEO satellite is only useful for a SuperMAG station when both are on the same side of Earth, such as the midnight sector
- Example feature:
  - `dist_to_station = distance between satellite MLT and station MLT`

### Feature matrix for Goals 1 and 2
| Feature group | Specific features | Rationale |
|---|---|---|
| Solar flux | \(XRS_{long}(t)\), \(XRS_{short}(t)\) | Captures flare magnitude and ionization potential |
| Interplanetary | \(V_{sw}\), \(B_z\), \(P_{dyn}\) at shifted \(t\) | Represents what is hitting Earth now |
| Rate of change | \(\Delta XRS / \Delta t\) | High change indicates impulsive flare/CME behavior |
| History (lags) | \(dB/dt\) at \(t, t-5, t-15, t-30, t-60\) | Captures persistence and current volatility |
| Coupling | \(V^2 B_z\) | Akasofu-style energy transfer proxy |

### Goal 1: binary label definition
Define labels as:
\[
y_t = 1 \text{ if } \max(dB/dt_H[t, t+60]) > \text{Threshold}
\]

Threshold options:
- 1.5 nT/s, citing Pulkkinen/Chen-style values
- 5 nT/s for extreme events

Non-leaky check:
- Ensure the model never uses \(dB/dt\) values between \(t\) and \(t+60\) as inputs for that sample during training.

### Goal 2: pushing beyond 1 hour
To extend prediction lead time beyond 1 hour, rely less on short-term ground persistence and more on L1-to-ground coupling and system preconditioning.

#### Features to emphasize
- Phase-lead features:
  - rolling mean of \(V_{sw}\) over the last 2 hours
- MLT-dependent weighting:
  - \(dB/dt\) spikes are most common in the nightside/substorm sector, approximately 21:00 to 03:00 MLT
  - include station MLT as cyclic features using sine/cosine encoding

#### Target transformation
Because \(dB/dt\) is spiky and non-Gaussian, consider:
\[
\log(1 + dB/dt)
\]
This may help regression models converge more effectively than raw values.

---

## Consolidated task list

### Project definition
- [ ] Select and document target SuperMAG stations
- [ ] Insert explicit explanation of how the Sun-to-ionosphere process induces harmful GICs
- [ ] Confirm threshold definition source: Chen, SuperMAG benchmark, or both
- [ ] Decide final cadence: 1-minute vs 5-minute
- [ ] Decide final forecast lead(s): 60 minutes minimum, plus beyond-1-hour experiments

### Sun / GOES XRS
- [ ] Download GOES XRS data
- [ ] Document all GOES birds used
- [ ] Document XRS instruments, including legacy vs modern
- [ ] Confirm source file type
- [ ] Convert source files to parquet
- [ ] Run EDA for 2015–2024
- [ ] Engineer features, including flux, derivatives, and integrated flux
- [ ] Fill in all script names and locations
- [ ] Fill in document names and locations

### L1 / OMNI
- [ ] Select OMNI product(s)
- [ ] Explain OMNI product choice
- [ ] Convert ASCII to parquet
- [ ] Run EDA
- [ ] Engineer features such as \(V_{sw}\), \(B_z\), \(P_{dyn}\), Newell coupling, and shifted alignment
- [ ] Resolve ACE/DSCOVR integration decision

### GEO / GOES magnetometer
- [ ] Download GOES magnetometer data
- [ ] Document all GOES birds used
- [ ] Document instrument details and legacy vs modern distinctions
- [ ] Confirm source file type
- [ ] Convert source files to parquet
- [ ] Run EDA for 2015–2024
- [ ] Engineer features
- [ ] Fill in all script names and locations
- [ ] Fill in document names and locations

### LEO / Swarm + CHAOS
- [ ] Download Swarm A/B/C magnetometer data
- [ ] Document spacecraft used
- [ ] Document end-to-end processing steps
- [ ] Document instruments and any legacy/modern distinctions
- [ ] Convert zip to cdf to parquet
- [ ] Run EDA for 2015–2024
- [ ] Implement external-field isolation with ChaosMagPy / CHAOS
- [ ] Convert to NEC coordinates
- [ ] Implement QD coordinates and basis vectors
- [ ] Build FAC proxy workflow
- [ ] Evaluate whether CHAMP and Ørsted should be included for model-building support or background modeling support
- [ ] Fill in all script names and locations
- [ ] Fill in document names and locations

### SuperMAG
- [ ] Download substorm data
- [ ] Document substorm contributors and method differences
- [ ] Download challenge data and resolve file-format details
- [ ] Download station data
- [ ] Convert individual files
- [ ] Run EDA for 2015–2024
- [ ] Engineer station-level features, including history and MLT context
- [ ] Fill in all script names and locations
- [ ] Fill in document names and locations

### Data fusion and ML
- [ ] Build a master table indexed by `Timestamp_UTC`
- [ ] Add `Station_ID` as a secondary key
- [ ] Resample all sources to a common cadence using mean aggregation
- [ ] Shift L1 data using ballistic propagation or OMNI shifted timestamps
- [ ] Align GEO/LEO coordinates to GSM or SM
- [ ] Create non-leaky lag features
- [ ] Add operational latency buffers
- [ ] Build Goal 1 labels
- [ ] Build Goal 2 regression targets
- [ ] Use walk-forward validation only
- [ ] Add a 2-hour train/validation gap
- [ ] Test target transforms such as \(\log(1 + dB/dt)\)
- [ ] Compare models with and without GEO/LEO MLT matching features

---

## Processing tips and cautions

### Critical modeling cautions
- Do not join raw L1 timestamps directly to ground targets.
- Do not interpolate high-cadence data in a way that smears future information backward.
- Do not use random K-fold validation.
- Do not ignore operational data-availability latency.
- Do not let the model see any target-period \(dB/dt\) values when constructing features for that same prediction window.

### Practical heuristics
- Start with a small number of high-latitude SuperMAG stations because the physics is easier to justify and failures are easier to explain.
- Treat OMNI shifted data as the baseline L1 source unless there is a specific reason to use raw ACE/DSCOVR.
- Use GOES XRS mostly as flare-state and derivative information, not as a standalone driver of ground disturbance.
- Expect LEO magnetometer data to need strong physics-informed preprocessing before it adds model value.
- For Goal 2, expect regression to be harder than classification because \(dB/dt\) is highly spiky.

### Missing information that still needs explicit decisions
- Exact SuperMAG stations
- Exact threshold definition source and value
- Exact GOES spacecraft list for XRS and magnetometer products
- Exact OMNI product(s)
- Exact file formats for each source
- Exact script names/paths
- Exact documentation filenames/paths
- Exact explanation text for the GIC induction mechanism

