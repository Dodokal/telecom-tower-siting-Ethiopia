# Telecommunication tower suitability, deployment priorities and digital-equity gaps in Ethiopia

Code, training data and result tables for:

> Yasin KH, Reja AA. *Machine learning and geospatial modelling of telecommunication tower suitability, deployment
> priorities and digital-equity gaps in Ethiopia.* Discover Applied Sciences (under review).

The model learns the environmental signature of the 342 telecommunication towers mapped in OpenStreetMap that have
complete predictor values, contrasted with population-weighted pseudo-absences, using Random Forest, XGBoost,
LightGBM, MaxEnt and a stacked ensemble under nested spatial block cross-validation. Suitability is combined with
demand and the distance to the nearest mapped tower into a deployment priority, and with an under-access index from
the 2024–25 Ethiopia Demographic and Health Survey (DHS) into an equity-adjusted priority. Outputs are **relative
scores at 1 km for regional screening**, not engineering-level site selection: greenfield cells mark areas without a
*mapped* tower nearby, not verified coverage gaps.

## Key results

| | |
|---|---|
| Discrimination (mean fold AUC, nested spatial CV) | 0.94–0.97 |
| Stacked ensemble vs LightGBM | equivalent within ±0.01 AUC; LightGBM used for mapping |
| Share of mean absolute SHAP: distance to road, built-up surface, TPI, distance to grid | 53% |
| Greenfield priority | 9.9% of the territory |
| Priority vs DHS 2024–25 under-access index (Spearman ρ) | −0.20 |
| Regional greenfield share vs mapped towers per inhabitant (ρ) | −0.67 |
| Greenfield cells with mobile speed tests in or next to the cell | 16% |

## Workflow

```mermaid
flowchart LR
  A["01 GEE export<br/>predictor rasters"] --> B["02 other<br/>predictor layers"]
  B --> C["03 pseudo-<br/>absences"] --> D["04 training<br/>table"]
  D --> E["05 model and 1 km<br/>LightGBM surface"] --> F["06 RF and XGBoost<br/>surfaces"]
  F --> H["08 main analysis<br/>S0–S4"]
  G["07 GEE Ookla<br/>test counts"] --> H
  H --> I["09 DHS 2024–25<br/>equity surfaces"] --> J["08 main analysis<br/>S5–S11 (resumes)"]
  J --> K["10 robustness<br/>refits"] --> L["11 grid<br/>analyses"] --> M["12 refit<br/>summaries"] --> N["13 figures"]
```

## Repository structure

```
telecom-tower-siting-Ethiopia/
├── code/
│   ├── 00_setup.R                    installs the R packages
│   ├── 01_gee_export_predictors.js   Google Earth Engine: predictor rasters (100 m, EPSG:32637)
│   ├── 02_prepare_predictors.R       distance layers (OSM, grid), DHS 2016 layers, flood zones, Ookla speed
│   ├── 03_pseudo_absences.R          population-weighted pseudo-absences (1:1, ≥ 1 km from presences)
│   ├── 04_build_training_table.R     predictor values at presences and pseudo-absences
│   ├── 05_model_and_suitability.R    nested CV, stacked ensemble, final fits, 1 km LightGBM surface
│   ├── 06_rf_xgb_surfaces.R          1 km Random Forest and XGBoost surfaces
│   ├── 07_gee_ookla_tests.js         Google Earth Engine: Ookla mobile-test counts 2019–2024 on the 1 km grid
│   ├── 08_main_analysis.R            all main results (sections S0–S11, checkpointed)
│   ├── 09_dhs2024_equity_surfaces.R  5 km DHS 2024–25 surfaces of internet use and electric lighting
│   ├── 10_robustness_refits.R        variant models, permutation importance, leave-one-region-out,
│   │                                 50 pseudo-absence draws, 100 m prediction, widened tuning, PDP/ICE, SHAP
│   ├── 11_grid_analyses.py           analyses on the 1 km grid (mapping intensity, baselines, equity, Ookla, tests)
│   ├── 12_refit_summaries.py         summaries of the refits of script 10
│   └── 13_figures.py                 Figs. 3, 4, 9, 10, S1 and S8
├── data/
│   ├── training_table.csv            699 records (342 presences, 357 pseudo-absences) with predictor values
│   └── predictor_metadata.csv        Table S1: predictors, sources, status, VIF
├── results/
│   ├── tables/                       result tables of script 08
│   │   ├── robustness/               script 10
│   │   ├── grid_analyses/            script 11
│   │   └── refit_summaries/          script 12
│   ├── figures/                      all figures of the paper and the Supplementary Material
│   └── summary_main_analysis.txt     every number printed by script 08
├── requirements.txt                  Python packages for scripts 11–13
├── CITATION.cff
└── LICENSE
```

## How to reproduce

**Software.** R ≥ 4.3 (developed with R 4.4 on Windows 11): run `code/00_setup.R` once. Python ≥ 3.9 for scripts
11–13: `pip install -r requirements.txt`. A Google Earth Engine account for scripts 01 and 07.

**Inputs.** The scripts read their inputs from one folder, `ROOT` (set in the CONFIG block at the top of each R
script; `ETH_ROOT` for the Python scripts). It holds the predictor rasters exported by script 01 (`ETH_towers/`),
the OSM tower presences (`towers_ethiopia_merged.gpkg`), the Geofabrik OSM extract, the gridfinder grid, the DHS 2016
layers from the ICPAC geoportal, the flood-zone layer, the Ookla tiles, the OCHA first-level boundaries
(`eth_admin_boundaries/`) and, for script 09 only, the 2024–25 Ethiopia DHS files (`DHS/`). Sources are listed in
`data/predictor_metadata.csv` and below. The R scripts are sourced from `ROOT` (copy the contents of `code/` there).

**Steps.**

1. In the Earth Engine Code Editor run `01_gee_export_predictors.js` and `07_gee_ookla_tests.js`; put the exported
   GeoTIFFs in `ROOT/ETH_towers/`.
2. In R, run `02` to `06` in order (`source("02_prepare_predictors.R")`, ...). Script 05 takes about 2–3 h.
3. `source("08_main_analysis.R")`. On a first run it stops before section S5 and asks for the DHS surfaces.
4. `source("09_dhs2024_equity_surfaces.R")` (needs the DHS 2024–25 files, which must stay on your computer).
5. `source("08_main_analysis.R")` again; it resumes from its checkpoints. A full run takes about 5 h
   (about 2.5 h with `FAST <- TRUE`).
6. `source("10_robustness_refits.R")` (about 2.5–3 h).
7. In Python:

   ```bash
   export ETH_ROOT="K:/ETH TOWERS/"
   python code/11_grid_analyses.py          # writes grid_analyses/
   python code/12_refit_summaries.py        # writes refit_summaries/ (runs script 11 first if needed)
   python code/13_figures.py "$ETH_ROOT/results/main_analysis/robustness" refit_summaries \
       "$ETH_ROOT/results/07_suitability_1km.tif" \
       "$ETH_ROOT/eth_admin_boundaries/eth_admin1_tigray_merged.shp" figures \
       "$ETH_ROOT/results/main_analysis" "$ETH_ROOT/results/main_analysis/rev_pred_stack_1km.tif"
   ```

Each R section writes a checkpoint (`ckpt/`), so an interrupted run can be resumed by sourcing the script again;
delete a checkpoint to redo that section. Seeds are fixed in the scripts. LightGBM and XGBoost are bit-for-bit
reproducible only with one thread; with several threads, differences in the fourth decimal are expected.

## Where the tables and figures of the paper come from

Figure files in `results/figures/` carry the number of the figure in the paper. Result tables keep the names written
by the scripts: the prefixes `S0_` to `S9_` give the **section of script 08** that wrote them (not a Supplementary
table number), and `RR`, `PP` and `RF` give the block of scripts 10, 11 and 12.

| Paper | Files (folders relative to `results/tables/`) |
|---|---|
| Table 1 | `S2_metrics_summary.csv`, `S2_metrics_per_fold.csv`, `S2_pooled_auc_delong.csv` |
| Table 2 | `grid_analyses/PP12_corrected_learner_comparisons.csv`, `grid_analyses/PP12_pooled_auc.csv` |
| Table 3 | `Table3_suitability_classes.csv`, `Table3_jenks_breaks.csv` |
| Table 4 | `Table6_regional_debt_lightgbm.csv`, `grid_analyses/PP01_mapping_intensity_by_region.csv` |
| Table 5 | `Table4_priority_classes_all_models.csv`, `grid_analyses/PP03_*.csv` |
| Table S1 | `../../data/predictor_metadata.csv`, `S0_feature_inventory.csv`, `S0_collinearity_log.csv`, `S0_final_VIF.csv` |
| Table S2 | `TableS2_threshold_sensitivity.csv`, `grid_analyses/PP16_threshold_overlap.csv`, `grid_analyses/PP04_priority_reference_set.csv` |
| Table S3 | `TableS3_equity_weights_all_pixels.csv`, `Table5_equity_classes.csv`, `S6_*.csv`, `grid_analyses/PP05`–`PP09_*.csv` |
| Table S4 | `TableS4_pseudoabsence_sensitivity.csv`, `S7_pseudoabsence_sensitivity_runs.csv`, `refit_summaries/RF04_*.csv` |
| Table S5 | `TableS5_presence_thinning.csv`, `S8_presence_thinning_runs.csv`, `robustness/RR1_*.csv`, `refit_summaries/RF01_*.csv`, `robustness/RR7_aspect_noise_*.csv` |
| Table S6 | `TableS6_leave_one_region_out.csv`, `robustness/RR3_loro_predictions.csv`, `refit_summaries/RF03_loro_bootstrap.csv` |
| Table S7 | `S1_hyperparameters_per_fold.csv`, `S4_final_hyperparameters.csv`, `robustness/RR6_widened_grid_check.csv` |
| Table S8 | `S2_metrics_per_fold.csv` (thresholds), `S1_stack_member_weights.csv` |
| Table S9 | `S3_*.csv`, `grid_analyses/PP13_nnd_greenfield.csv` |
| Table S10 | `S9_*.csv`, `grid_analyses/PP10_ookla_matched_comparison.csv`, `grid_analyses/PP11_ookla_auc_within_deciles.csv` |
| Table S12 | `grid_analyses/PP14_dropped_presences.csv` |
| Table S13 | `S2_paired_tests.csv` |
| Table S14 | `grid_analyses/PP18_common_quintile_agreement.csv` |
| Table S15 | `grid_analyses/PP15_covariate_shift_100m_1km.csv`, `refit_summaries/RF05_100m_vs_1km.csv`, `robustness/RR5_100m_vs_1km_surface.csv` |
| Table S16 | `grid_analyses/PP01_mapping_intensity_by_region.csv`, `grid_analyses/PP02_alternative_regional_rankings.csv` |
| Table S17 | `grid_analyses/PP17_*.csv`, `Table7_regional_greenfield_all_models.csv` |
| Fig. 3 | `robustness/RR2_oof_permutation_importance.csv` (summary: `refit_summaries/RF02_oof_permutation_importance.csv`), `robustness/RR8_*.csv` |
| Fig. 4 | `robustness/RR7_pdp_ice_lightgbm.csv`, `robustness/RR7_pdp_rug_values.csv` |
| Fig. 9 | `S5_surface_spearman.csv`, `S5_jenks_class_agreement.csv` |
| Fig. 10 | `Table7_regional_greenfield_all_models.csv`, `grid_analyses/PP17_regional_greenfield_four_surfaces.csv` |

Notes on the tables:

- `S1_oof_predictions.csv` holds the nested out-of-fold predictions of every learner for all 699 records.
- Threshold rules in `S2_*`: `inner_cv_TSSmax` (chosen on the inner folds; reported in the paper),
  `testfold_TSSmax` (chosen on the test fold, for comparison) and `fixed_0.5`. `MaxEnt_fixed` is MaxEnt with the
  fixed settings of script 05 (regularisation multiplier 1, linear-quadratic-hinge features), next to the tuned MaxEnt.
- `robustness/RR8_shap_values_lightgbm.csv`: LightGBM returns SHAP contributions for the second factor level
  (pseudo-absence); `13_figures.py` multiplies them by −1 so that Fig. 3c shows contributions to the log-odds of a
  presence. Shares of mean |SHAP| are unaffected.

## Data sources (not redistributed)

OpenStreetMap via Geofabrik (ODbL); WorldPop 2020; GHSL built-up surface and settlement model (EC JRC); VIIRS
night-time lights (NOAA); SRTM v3; CHIRPS v2.0; ESA WorldCover 2021; WDPA; JRC Global Surface Water; gridfinder
predictive grid (Arderne et al. 2020); DHS 2016 surfaces via the ICPAC geoportal (predictors); 2024–25 Ethiopia DHS
from The DHS Program (equity index; registration required); Ookla Speedtest open data; OCHA first-level
administrative boundaries (COD-AB version 4), Tigray with its extent in version 3 (2021).

**DHS data.** The DHS microdata and cluster coordinates are never included here and must not be shared (DHS terms of
use). Outputs derived from the DHS 2024–25 data are not included in this repository.

**Rasters.** The national 1 km output rasters (suitability, priority, equity-adjusted priority and the 50-draw
ensemble layers) and the 5 km DHS-derived surfaces are available from the corresponding author on reasonable request.

## Licence

Code (`code/`): MIT. Training table and results (`data/`, `results/`): CC BY 4.0. Input data remain under the
licences of their providers.

## Contact

Kalid Hassen Yasin, University of Salzburg kalidh84@gmail.com (ORCID [0000-0001-6231-1312](https://orcid.org/0000-0001-6231-1312))  
Amira Ahmed Reja, Adigrat University (corresponding author, amiraahm679@gmail.com)
