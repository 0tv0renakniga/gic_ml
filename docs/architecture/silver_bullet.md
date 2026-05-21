Yes — here is a concrete plan you can execute without having to keep re-deciding the whole project. The key change is to split the work into a **driver-only scientific track** and a **hybrid operational track**, because your current feature behavior shows that ground-history features can dominate even when they are temporally legal, which muddies the scientific question you actually care about. Your pipeline design already supports time-safe fusion, past-only features, source freshness, and separate classification/regression labels, so this plan stays aligned with the structure you’ve already built. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

## Project goal

Your primary scientific question should be: can upstream space-weather observations from Sun, L1, GEO, and LEO predict future ground disturbance at \(t+60\) without relying on current ground disturbance magnitude. Your project artifacts already define a leakage-safe station-time master table, engineered features at time \(t\), and forecast labels at \(t+60\), which is the right base for answering that question cleanly. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

Use these three model families:
- **Persistence baseline**: uses only current/past ground state; this is the operational shortcut benchmark. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- **Driver-only model**: Sun + L1 + GEO + LEO + station/time context, but no dynamic ground-history predictors. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- **Hybrid model**: driver-only plus past ground-history features, explicitly labeled as an operational rather than purely driver-based forecast. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

## Feature views

You need a fixed whitelist strategy instead of one giant mixed feature pool. Your feature engineering spec already includes local time, OMNI coupling terms, lag features, rolling windows, freshness features, and station metadata, so the main change is deciding which families belong in which view. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

### View A: persistence baseline
Purpose: establish how much of the problem is just autoregressive memory.

Keep:
- `gic_proxy` current and lagged values, if available. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- `abs_dbdt_nt_per_min` current and lagged values. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Short rolling summaries of ground variables, such as 10m, 30m, 60m mean/std/max. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Station ID, MLT, UT, DOY, latitude-related station context. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

Drop:
- Sun, L1, GEO, LEO features. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

### View B: driver-only scientific model
Purpose: answer the actual physics question.

Keep:
- Sun: `xrsaflux`, `xrsbflux`, `xrayfluxratio`, validity flags, selected recent lags/rollups. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- L1: `bzgsm`, `bt`, `speed`, `protondensity`, `flowpressure`, `percentinterpolation`, `timeshiftsec`, plus engineered `bzsouth`, `ey`, `newell`, `epsilon`. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- GEO: `btotal`, `bgsmx/y/z`, `bvdhx/y/z`, `magvalid`, quality fields, orbit sanity/freshness indicators. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- LEO: Swarm residual or field features, pass recency, `timesinceobservation`, `hasrecentpass`, completeness metrics. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Static/station context: station code, magnetic latitude/colatitude, MLT, UT, DOY, seasonality terms. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

Drop:
- Any dynamic ground disturbance history: `gic_proxy*`, `abs_dbdt*`, `db*` lags/rolling stats tied to target-proxy behavior. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

### View C: hybrid operational model
Purpose: show best achievable practical skill with all temporally legal inputs.

Keep:
- Everything in driver-only. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Add a pruned set of past-only ground-history terms. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

Rule:
- Limit ground-history features to a small curated set, not every lag and window, because your screening already showed these dominate and are highly redundant. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/images/159433465/a83af9f9-dc36-409d-9d05-eb70b1dc2070/image.jpg)

## Feature engineering details

The current plan is too broad; you need a smaller, physically structured set. Your existing feature spec already recommends lag windows of 1, 5, 10, 30, 60, and 120 minutes and rolling windows of 5, 10, 30, and 60 minutes, but you should not apply every transformation to every source variable. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

### Sun features
Create:
- Raw fluxes: `xrsaflux`, `xrsbflux`, `xrayfluxratio`. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Log transforms for fluxes if distributions are heavy-tailed. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Recent deltas/slopes over 5m, 10m, 30m. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Rolling max and rolling mean over 10m and 30m. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Validity/electron-correction indicators. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

Do not create huge lag bundles here unless the signal justifies it. Start with 5m, 10m, 30m summaries only. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

### L1 features
This is likely your most important upstream source. Your spec already names the right physics-derived terms, so make these first-class rather than optional. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

Create:
- Raw: `bzgsm`, `bt`, `speed`, `protondensity`, `flowpressure`. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Derived:
  - `bzsouth = max(0, -bzgsm)` [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
  - `ey` solar wind electric field proxy [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
  - `newellphi` [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
  - `epsilon` [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
  - pressure jump indicators and short-window deltas. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Temporal summaries:
  - 5m, 10m, 30m, 60m rolling mean/std/min/max. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
  - 5m and 10m rate-of-change for `bzgsm`, `speed`, `flowpressure`. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
  - 30–120m integrals or cumulative burden features for southward IMF and coupling strength. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Data-quality/freshness:
  - missing flags, percent interpolation, time-shift metadata, time since last valid sample. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

### GEO features
Use a narrow set first.

Create:
- `btotal`, `bgsmx/y/z`, `bvdhx/y/z`. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Rolling mean/std over 10m and 30m. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Absolute magnitude and variability summaries. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- `magvalid`, `dqf` or `qualitysummary`. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Orbit freshness/sanity flags only if stable. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

Do not explode GEO into every coordinate and every lag/window combination on the first pass. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

### LEO features
LEO is sparse and recency-sensitive, so engineering should focus on **availability and recency** more than brute-force lags. Your fusion design already emphasizes past-nearest joins and freshness fields, which is exactly right. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

Create:
- Latest available residual or field components. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- `timesinceobservation`, `lastseenmin`, `hasrecentpass`. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Rolling summaries only when coverage exists. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Missingness and completeness metrics as explicit predictors. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

Treat LEO first as an event-context source, not a dense continuous stream. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

### Station/time context
Keep in all models except perhaps the pure persistence sanity check.

Create:
- Station ID. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Geographic and magnetic latitude/colatitude. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- `mlt_sin/cos`, `ut_sin/cos`, `doy_sin/cos`. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

These are legitimate contextual variables and not shortcut leakage. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

### Ground-history features
Only for the persistence and hybrid tracks.

Keep a **tiny curated set**:
- `gic_proxy_lag10m`, `gic_proxy_rollmean_30m`, `gic_proxy_rollstd_30m`, `gic_proxy_rollmax_60m`. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- `abs_dbdt_nt_per_min_lag10m`, `abs_dbdt_nt_per_min_rollmean_30m`, `abs_dbdt_nt_per_min_rollstd_30m`, `abs_dbdt_nt_per_min_rollabsmax_60m`. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

Do not include every lag from 1m to 120m plus every rolling statistic. Your screening view already showed heavy redundancy there. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/images/159433465/a83af9f9-dc36-409d-9d05-eb70b1dc2070/image.jpg)

## Feature selection rules

Do not let model training discover the feature space blindly. Use a deterministic selection procedure.

### Rule 1: source caps
For the driver-only model, cap the number of features per source:
- Sun: max 10 [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- L1: max 20 [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- GEO: max 10 [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- LEO: max 10 [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Station/time: max 10 [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

For the hybrid model, add:
- Ground-history: max 10 [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

### Rule 2: redundancy pruning
Within each source and base variable:
- Keep at most one short window, one medium window, one long window. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/images/159433465/a83af9f9-dc36-409d-9d05-eb70b1dc2070/image.jpg)
- Keep at most one central-tendency stat, one variability stat, one extreme-value stat. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/images/159433465/a83af9f9-dc36-409d-9d05-eb70b1dc2070/image.jpg)
- If two features are near-duplicates by name or correlation, keep the more interpretable one. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/images/159433465/a83af9f9-dc36-409d-9d05-eb70b1dc2070/image.jpg)

### Rule 3: screening sequence
Use the interactive screen only as a first pass:
1. Source-group summary. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/images/159433465/a83af9f9-dc36-409d-9d05-eb70b1dc2070/image.jpg)
2. Top features by combined score. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/images/159433465/a83af9f9-dc36-409d-9d05-eb70b1dc2070/image.jpg)
3. Manual whitelist review for scientific sense. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
4. Optional pairwise de-correlation filter inside retained sources. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/images/159433465/a83af9f9-dc36-409d-9d05-eb70b1dc2070/image.jpg)

## Modeling plan

You do not need many model types. You need a **small matrix of controlled experiments**.

### Baselines
1. **Climatology baseline**: predict base event rate / mean target. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
2. **Persistence baseline**:
   - classification: current/past ground-based predictors only. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
   - regression: same but predicting `y_gic_proxy_t_plus_60`. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

These baselines tell you how hard the problem is before adding upstream sources. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

### Main models
Run these for classification first:

1. **Logistic Regression, driver-only**
- Purpose: interpretable linear benchmark. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Use scaled numeric inputs, one-hot station if retained. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Train on reduced feature set only. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Subsample if needed for memory. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

2. **LightGBM, driver-only**
- Purpose: main nonlinear tabular benchmark. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Use a small curated feature set first. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Low-memory settings on first run. [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)

3. **LightGBM, hybrid**
- Purpose: best practical model with upstream plus ground history. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

4. Optional later: **LSTM or sequence model**
- Only if time remains and only after tabular baselines are stable. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

Do not train per-station models first. Your data summary shows all stations are present in all splits, which supports a pooled global model with per-station evaluation. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

## LightGBM settings

Because memory is already a problem, keep the first run small and controlled. LightGBM documentation recommends adjusting memory-related complexity and thread count when RAM is constrained. [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)

Start with:
- `n_estimators=200` [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)
- `learning_rate=0.05` [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)
- `num_leaves=31` [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)
- `max_depth=-1` [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)
- `min_child_samples=500` [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)
- `subsample=0.8` [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)
- `colsample_bytree=0.8` [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)
- `max_bin=63` [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)
- `n_jobs=1` [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)

Only after one model finishes should you test a tiny grid:
- `num_leaves`: 31, 63 [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)
- `min_child_samples`: 200, 500 [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)
- `max_bin`: 63, 127 [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)

That is enough. Do not run a wide search. [lightgbm.readthedocs](https://lightgbm.readthedocs.io/en/latest/FAQ.html)

## Logistic regression settings

Treat logistic regression as a constrained interpretability baseline.

Use:
- `solver="saga"` [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- `class_weight="balanced"` [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- `n_jobs=1` [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- very small `C` grid: `[0.1, 1.0]` [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- subsample if training rows exceed memory budget. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

The goal is not to beat LightGBM. It is to establish a linear benchmark and coefficient interpretation. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

## Evaluation design

Your script spec already emphasizes HSS, ROC AUC, Brier Skill Score, threshold tuning, and per-split outputs, so keep that and add a clearer experiment matrix. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

### Classification metrics
Report:
- HSS as the primary metric. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- ROC AUC. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Brier score and Brier Skill Score. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Precision and recall at the validation-selected threshold. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Event rate predicted vs actual. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

### Regression metrics
Report:
- MAE
- RMSE
- Correlation
- optional skill relative to mean baseline

### Breakdown tables
For every final model, report:
- overall validation and test metrics [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- per-station metrics [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- per-year or per-period metrics if feasible [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- event-rate calibration by probability bin for classification

## Concrete experiment matrix

Do these in order and stop when you have a defensible result.

1. **Persistence classification baseline** [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
2. **Driver-only logistic regression** [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
3. **Driver-only LightGBM** [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
4. **Hybrid LightGBM** [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
5. **Persistence regression baseline** [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
6. **Driver-only regression model** [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
7. **Hybrid regression model** [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

Interpretation:
- If driver-only beats climatology and is respectable vs persistence, that supports the scientific objective. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- If hybrid beats driver-only substantially, that quantifies the value of ground-memory terms. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- If GEO/LEO add little beyond L1, that is still a publishable or presentable negative result. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/images/159433465/a83af9f9-dc36-409d-9d05-eb70b1dc2070/image.jpg)

## Deliverables to produce

Make the output structure explicit so you stop improvising.

### Data products
- `feature_columns_driver_only.json`
- `feature_columns_hybrid.json`
- `feature_screening_source_summary.csv`
- `feature_screening_top_features.csv`

### Models
- `data/models/climatology/...`
- `data/models/persistence/...`
- `data/models/logistic_regression_driver/...`
- `data/models/lightgbm_driver/...`
- `data/models/lightgbm_hybrid/...`

### Reports
For each model:
- metrics JSON [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- predictions parquet/csv [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- feature importance or coefficients [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- per-station metrics CSV

### Figures
- source-group signal heatmap [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/images/159433465/a83af9f9-dc36-409d-9d05-eb70b1dc2070/image.jpg)
- top feature bar chart [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/images/159433465/a83af9f9-dc36-409d-9d05-eb70b1dc2070/image.jpg)
- calibration curve
- per-station skill bar chart
- ablation table or bar chart for persistence vs driver-only vs hybrid

## Immediate next actions

Here is the **bulletproof execution order** so you can just work the list:

1. Freeze the scientific framing:
- Define `driver-only` and `hybrid` feature families in writing. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

2. Update feature engineering:
- Remove dynamic ground-history terms from the driver-only whitelist. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Keep only a tiny curated ground-history subset for hybrid. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/images/159433465/a83af9f9-dc36-409d-9d05-eb70b1dc2070/image.jpg)
- Prioritize L1 coupling and transit-aware summaries. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

3. Build two feature-column JSON files:
- `driver_only`
- `hybrid` [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

4. Re-run the screening script on **driver-only only**:
- confirm top features are mostly L1 plus any useful Sun/GEO/LEO features. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/images/159433465/a83af9f9-dc36-409d-9d05-eb70b1dc2070/image.jpg)

5. Train the three core classification models:
- persistence
- logistic driver-only
- LightGBM driver-only [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

6. Train LightGBM hybrid:
- compare directly against driver-only and persistence. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

7. Create one final comparison table:
- rows = model families
- columns = HSS, ROC AUC, BSS, precision, recall, per-station notes. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

8. Only then do regression if required by your deliverable:
- same feature views, fewer experiments. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

## Time-saving rule

From here on, every new idea must answer one of these:
- Does it improve the driver-only scientific model? [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Does it provide a clear baseline comparison? [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Does it make the final writeup stronger? [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

If not, cut it. That rule matters because your current pipeline is already rich enough to support a solid capstone without more sprawling additions. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

## Final recommendation

Your best defensible story is:

- Build a time-safe forecasting pipeline from Sun, L1, GEO, and LEO to ground targets. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Compare **driver-only** vs **persistence** vs **hybrid** models. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)
- Show whether upstream sources add predictive value beyond ground persistence. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/159433465/4cce5753-71a5-4d0a-ac3b-55a485c7925f/hit_list_updated.md)

That is specific, scientifically clean, and realistic with the codebase you already have.
