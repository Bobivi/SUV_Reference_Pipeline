# SUV_Reference_Pipeline

Post-processing and quantification code accompanying the article
*(article in review)*.

The pipeline derives SUV(bw) measurements for reference regions (aorta, liver,
third lumbar vertebra) from whole-body [18F]FDG PET/CT. CT segmentations are
produced with TotalSegmentator, then post-processed morphologically; the SUV
statistics are extracted from the interpolated PET image inside the
post-processed masks.

> **Status: version 1.0.0.** This repository contains the whole path
> from the DICOM series to the statistics tables of the article: the front end
> (DICOM series to NIfTI, the derived patient values, the call of TotalSegmentator),
> the SUV scaling, the mask post-processing, the per-case extraction, the joining
> with the reader measurements, the aggregation, the hyperparameter grid search and
> the figures, each with its tests, the figures of the τ decision (`results/tau_vergleich.json`) and the grid tables of the three searches with the steps of the selection rule marked (`results/figures_input/grid_*.csv`). It contains no patient data, no image data
> and no segmentation masks. The segmentation step is written and its version gate is
> tested, but TotalSegmentator itself has not been run for this release: the
> frozen masks of the study are the input of the stages after it (see "Front
> end").

## Contents

The rows follow the order in which the stages run; within a phase the script comes
first, then its modules, then the shipped results.

| Phase | Path | Purpose |
|---|---|---|
| 1 Conversion | `01_convert.py` | stage 1 driver: converts every visit of a cohort and writes `metadata.json` per visit and `metadata.csv` |
| 1 Conversion | `src/dicom_conversion.py` | DICOM series to NIfTI (CT as read, PET scaled to SUV(bw) through `suv_scaling.py`), the file names, and the four derived patient values |
| 1 Conversion | `src/suv_scaling.py` | conversion of PET activity concentration to SUV(bw), including decay correction |
| 2 Segmentation | `01b_segment.py` | stage 1b driver: segments the converted CT at the pinned version only |
| 2 Segmentation | `src/segmentation.py` | the call of TotalSegmentator, with a runtime check of the installed version against `segmentation.version` |
| 2 Segmentation | `Dockerfile`, `requirements-segmentation.txt` | the two environments (segmentation, analysis) written down; no image was built |
| 2 Segmentation | `Resources/TotalSegmentator/Label_Region_Table.xlsx` | label to region name mapping of TotalSegmentator 1.5.6 |
| 3 Extraction | `02_extract.py` | stage 2 driver: runs the extraction over a cohort and writes the case-wise table |
| 3 Extraction | `src/extraction.py` | per-case biomarker extraction from a frozen segmentation mask |
| 3 Extraction | `src/postprocessing.py` | mask post-processing: relative erosion, Hounsfield de-masking, aorta anatomy, PET statistics |
| 4 Join | `03_join_ground_truth.py` | stage 3 driver: puts the reader measurements next to the case-wise table of stage 2 |
| 4 Join | `src/reference_checks.py` | plausibility checks of the reader measurements |
| 5 Statistics | `04_aggregate.py` | stage 4 driver: writes the statistics tables and the paired-test tables, and `estimator_comparison_revision_<cohort>.csv`, the comparison of the three estimators (SUVmean, SUVmedian, SUVmax) on the case-wise absolute errors, with a Holm correction, 18 rows per file |
| 5 Statistics | `src/aggregation.py` | the agreement statistics and the paired tests of the case-wise table; pure functions, no file access |
| 5 Statistics | `src/icc.py` | ICC(2,1) with confidence interval, Lin's CCC, log-based wCV and RC, seeded bootstraps -- replaces `pingouin` |
| 6 Parameter search | `05_gridsearch.py` | driver of the grid search: one folder of result tables, the full grid table with the steps of the selection rule marked, and a plot per organ, an interim result per case; the aorta is searched on the mask the pipeline measures; `CONFIG["selection"]["metric"]` sets the estimator the selection rule reads, `"median"` is the rule of the manuscript, `"mean"` and `"max"` the sensitivity runs. In the study it ran before phase 3, on the development cohort, to choose τ and the Hounsfield threshold |
| 6 Parameter search | `src/gridsearch.py` | the grid search of the erosion target fraction (and the Hounsfield cutoff of L3): cases, five folds, erosion series, mask choice, cross-validation, selection of the best value |
| 7 Figures | `06_figures.py` | draws every figure of manuscript and supplement that needs only tables, from `results/figures_input/`: the Bland-Altman and scatter plots of Fig. 4 and Supplementary Fig. 1 to 9 in the layout of the printed figures, the comparison of the estimators, the interpolation comparison, the grid search, the sensitivity analysis of the aorta erosion, the SUVmax over the erosion target τ (Supplementary Fig. 12), hotspots and mask geometry; no image data needed |
| 7 Figures | `results/figures_input/` | the grid tables of the searches on the mask path of the pipeline (`grid_*.csv`) and `manifest.json`, which lists every input table of `06_figures.py` with its SHA-256; the other input tables (the stage 3 table of the pipeline, the geometry of the aorta mask, the hotspot tables, the interpolation comparison, the SUVmax over τ) are computed from the study data and are not part of this repository |
| Settings and checks | `config/final_parameters.yaml` | every final parameter value, and the conventions the manuscript leaves open |
| Settings and checks | `results/tau_vergleich.json` | the figures that `tau_decision` in `config/final_parameters.yaml` quotes (case-wise comparison of τ = 0.10 and 0.20 on the aorta, both cohorts; key `development`); `test_config_integrity` holds every figure of `tau_decision.measured` against it. Figures only |
| Settings and checks | `run_tests.py` | regression tests on synthetic data, the code and the tables shipped here; 76 of 76 pass (see "Running the tests") |
| Settings and checks | `requirements.txt` | curated dependency list, not a `pip freeze` |

The default output folder of every script is `output/` (of `06_figures.py`:
`figures_output/`), which is ignored by git. The paths in the `CONFIG` blocks that
point at image data (`training_cohort/...`, `test_cohort/...`) are placeholders; put
your own folders there.

## Recompute the tables from stage 2

Conversion, segmentation and extraction (phases 1 to 3) need the image data of the
study; the steps below need the output of stage 2 and the reader measurements of the
study. These are not part of this repository. Each step is started with F5, with the
`CONFIG` block as delivered.

1. `03_join_ground_truth.py` reads `results/stage2/biomarker_revision.csv` and
   `data/reference_measurements.csv` and writes the case-wise table with the reader
   measurements next to the pipeline values to `output/stage3/` (a few seconds).
2. `04_aggregate.py` reads `output/stage3/casewise_with_reference_revision.csv` and
   writes the statistics tables, the paired-test tables and the estimator comparison
   of both cohorts to `output/stage4/` (about 40 seconds). These are the agreement
   numbers of the article.
3. `06_figures.py` reads `results/figures_input/` and draws the figures to
   `figures_output/` (about 4 minutes).

## Final parameter settings

`config/final_parameters.yaml` is the answer to "what exactly was run". Besides
the parameter values it writes down five conventions that the manuscript does
not state and that change the result substantially:

| Convention | What the code does | What the alternative would give |
|---|---|---|
| Hounsfield comparison | a voxel at exactly the threshold is **removed** (`CT < 800` is kept) | 8000 instead of 5832 voxels on phantom V |
| reference volume of the erosion | V0 is the mask **after** de-masking | 1728 instead of 1000 voxels |
| order of operations for L3 | de-masking, then erosion | 1664 instead of 728 voxels |
| erosion stop rule | inclusive, a ratio exactly on the threshold is accepted | 1728 instead of 1000 voxels |
| erosion at the image border | `border_value=0`, the mask is eroded from the edge | 576 instead of 512 voxels |

Each row is locked in by a test in `run_tests.py`, and `test_config_integrity`
fails if the file and the code drift apart.

The pipeline has one path. Stages 2 to 4 read their settings from this file and
take no mode (`test_production_path_has_no_mode`).

The kernel that brings the PET image onto the CT grid is a setting,
`resampling.interpolator` (`bspline3`, `linear` or `nearest`); the
numbers of the article were produced with the default `bspline3`, the cubic B-spline
(`test_resampling_kernel_comes_from_the_parameter_file`).

## Front end: DICOM to NIfTI, patient values, segmentation

**Conversion.** `01_convert.py` finds the one CT and the one PT series folder of a
visit by the modality in the DICOM header, not by the folder name. The CT is read
with `sitk.ImageSeriesReader` and written as it is (`<pseudonym>_CT.nii.gz`, 16-bit
integer, native grid). The PET goes through `read_pet_series_as_suv` of
`src/suv_scaling.py` and is written as float32 SUV(bw) (`<pseudonym>_PT.nii.gz`).
The file names carry no date. There is no calculation in the conversion beyond the
SUV scaling. A visit with none or with more than one series folder of a modality is
refused and named in `failures.csv`: which of several series is the one is a
decision, and the code does not make it silently.

**Patient values.** The DICOM data set is open during the conversion anyway. Four
values are derived from it in memory and nothing else is kept: body height (m), sex,
scanner model, and the age in whole years (acquisition date minus birth date, both
only in memory). They are returned, and written to `metadata.json` per visit and to
`metadata.csv`. No birth date, name, identification number, institution, physician,
accession number, uid, date or time is returned or written. A value that is absent
in the header is `None`; a value that is there but unusable is `None` with a note, in
the log and in `metadata.csv`. Neither stops the conversion of the images. In the
DICOM headers of the study cohorts the birth date does not give a plausible age, so
the age is `None` there.

**Check against the frozen conversions.** Five visits (three of the development
cohort, two of the test cohort) were converted again from their DICOM series and
compared with the frozen conversions of the study: in every case the PET has 0
differing voxels (largest deviation 0.0), the CT has 0 differing voxels, data type,
shape, affine and geometry are equal, and the SUV image resampled to the
segmentation grid from the new PET equals the frozen one (largest deviation 0.0).
The file names differ, because the frozen ones carry the acquisition date. No
identifying header value is found in any written file.

**The segmentation was not recomputed.** That check covers the conversion, and the
SUV image derived from it, and nothing beyond. `01b_segment.py` and
`src/segmentation.py` are written and their version gate is tested, but
TotalSegmentator is not installed in the analysis environment and has not been run
for this release. The same masks on other hardware or with other drivers are not
guaranteed, so **the frozen `output.nii` files of the study remain the authoritative
input of stages 2 to 4**. A run of `01b_segment.py` makes masks with the installed
version on the installed hardware and does not replace them.

**Version gate.** `01b_segment.py` compares the installed TotalSegmentator with
`segmentation.version` in `config/final_parameters.yaml` (1.5.6) before it imports
anything of it, and stops the whole run on a different version or on none. Version 2
is refused: it changes the masks and moves the heart chambers, which the aorta
post-processing needs, into a licensed task.

**Two environments.** The environment in which the frozen segmentations were made
(TotalSegmentator 1.5.6, torch 2.3.1+cu118, SimpleITK 2.3.1, numpy 1.26.1, pydicom
2.2.0) and the environment in which everything downstream was verified (SimpleITK
2.5.6, numpy 2.2.6, pydicom 3.0.2) are not the same. `Dockerfile` and
`requirements-segmentation.txt` write both down as documentation; no image was built.
TotalSegmentator 1.5.6 reports a usage record (a random id, a counter, the options of
the run) to an external server unless `send_usage_stats` is `false` in its config
file; the Dockerfile switches it off.

## Installation

Analysis environment: Python 3.10 (verified with 3.10.11). In a new virtual
environment, from the folder of the repository:

```
pip install -r requirements.txt
```

This is all that `run_tests.py`, stages 1 to 4 and `06_figures.py` need. The
segmentation (`01b_segment.py`) needs its own environment with TotalSegmentator
1.5.6: `requirements-segmentation.txt` and `Dockerfile` (see "Front end").

## Running the tests

No command line arguments, no patient data, no network access:

```
python run_tests.py
```

Settings are in the `CONFIG` block at the top of the file, so the script can be
started with F5 from an IDE. Every script in this repository follows that
pattern: no command line arguments, a `CONFIG` block at the top.

The suite has three groups. **SUV scaling**: the reference scale factor, the
fallback path when (0018,1078) is absent, the across-midnight injection case,
the rejection of unsupported and unknown `Units`, the rejection of missing
header values, and the fact that Rescale Slope and Intercept are already
applied by SimpleITK's `ImageSeriesReader`.

**Phantoms.** Three synthetic volumes with analytically derived expected
values, all built in memory:

- *Phantom P* runs the whole deterministic chain end to end -- resampling,
  erosion, all three metrics. A 40 mm cube in a quadratic activity field:
  cubic B-splines reproduce polynomials of degree three exactly, so
  SUVmean 4.2660, SUVmedian 4.2020 and SUVmax 4.7220 on exactly 8000 voxels
  after exactly 10 erosion steps are closed-form results, not recorded output.
  The same phantom detects a switch to linear interpolation (deviation 0.004)
  and a one-voxel grid offset (0.032); an asymmetric variant with three
  pairwise different edge lengths detects an axis swap.
- *Phantom V* is a vertebral body with a shell at exactly the Hounsfield
  threshold and a sclerotic focus inside the marrow. It pins down all three
  open conventions of the L3 post-processing.
- *Phantom C* is a mask with a detached artefact and pins down that the
  component selection has to happen before the erosion.

**Metric conventions**: population standard deviation (ddof = 0) for the SD of the
PET values inside a mask, linearly interpolated median, the maximum as the maximum,
`NaN` for an empty mask, all metrics in float64. Every SD over patients in the
tables of stage 4 has ddof = 1 (`conventions.spread_over_patients`).

### What the tests cover

`python run_tests.py`, unchanged, ends with **76 of 76 tests passed, 0 failed, 0 skipped,
exit code 0**. No test reads patient data.

The tests, by group:

- **SUV scaling, DICOM conversion and the call of the segmentation** (14): `test_bqml_reference_factor`, `test_fallback_without_start_datetime`, `test_midnight_case`, `test_cnts_and_gml_are_not_implemented`, `test_unknown_units_raise`, `test_missing_values_raise`, `test_rescale_applied_by_simpleitk`, `test_ct_conversion_is_lossless_dateless_and_carries_no_identity`, `test_pet_conversion_is_the_verified_scaling_written_under_a_dateless_name`, `test_patient_metadata_is_derived_only`, `test_segmentation_call_requires_the_pinned_version`, `test_series_folders_are_found_by_modality_or_refused`, `test_convert_driver_on_a_synthetic_cohort`, `test_stage_2_finds_the_output_of_the_front_end`
- **Post-processing, metrics and phantoms** (24): `test_erosion_cube_table`, `test_erosion_tau_one_leaves_mask_untouched`, `test_erosion_threshold_is_inclusive`, `test_erosion_border_value`, `test_erosion_bounding_box_is_exact`, `test_erosion_of_empty_mask`, `test_phantom_V_hu_demasking`, `test_phantom_V_tau_reference`, `test_phantom_V_focus_order`, `test_phantom_V_constant_field_metrics`, `test_phantom_C_largest_component_before_erosion`, `test_phantom_C_single_component_unchanged`, `test_aorta_component_selection_is_on_the_heart_map`, `test_heart_crop_slice_convention`, `test_ventral_correction_uses_left_atrium`, `test_phantom_P_end_to_end`, `test_phantom_P_detects_linear_interpolation`, `test_phantom_P_detects_grid_offset`, `test_phantom_P_asymmetric_axes`, `test_metric_conventions`, `test_maximum_is_not_clipped`, `test_metrics_of_empty_mask`, `test_metrics_reject_mismatched_shapes`, `test_metrics_are_computed_in_float64`
- **Agreement statistics and aggregation** (10): `test_icc_matches_reference_values`, `test_icc_edge_cases`, `test_concordance_and_repeatability`, `test_bootstrap_is_seeded`, `test_anderson_darling_reproduces_known_values`, `test_paired_test_selection_follows_normality`, `test_aggregation_keeps_its_conventions`, `test_aggregation_bootstraps_are_seeded`, `test_holm_adjustment_on_a_known_example`, `test_estimator_comparison_table_on_a_synthetic_cohort`
- **Grid search on synthetic cohorts and the shipped tables** (11): `test_grid_search_selection_matches_pipeline`, `test_grid_search_folds_are_the_frozen_ones`, `test_grid_selection_reproduced_from_shipped_tables`, `test_grid_search_on_a_synthetic_cohort`, `test_grid_search_selection_of_the_best_alpha`, `test_grid_search_selection_metric`, `test_grid_table_marks_the_steps_of_the_rule`, `test_grid_tables_carry_only_the_columns_of_their_reference`, `test_grid_search_aorta_follows_the_pipeline`, `test_grid_search_organ_sections`, `test_grid_search_has_only_one_mask_variant`
- **Guards over the released files and the parameter file** (6): `test_config_integrity`, `test_no_pingouin_in_released_code`, `test_signature_defaults_agree_with_table_1`, `test_no_silent_exception_handling_in_released_code`, `test_no_trace_of_the_outlier_filter_in_released_files`, `test_no_undescribed_step_in_the_pipeline`
- **The join** (2): `test_reference_is_never_written_into_pipeline_output`, `test_reference_plausibility_checks_catch_the_known_error`
- **Other** (9): `test_readme_has_one_source`, `test_spread_convention_is_the_sample_sd`, `test_production_path_has_no_mode`, `test_reader_values_come_only_from_the_reference_table`, `test_pipeline_median_is_paired_with_the_reader_mean`, `test_component_selection_only_on_the_heart_map`, `test_parameters_reach_the_pipeline_from_the_parameter_file`, `test_resampling_kernel_comes_from_the_parameter_file`, `test_bland_altman_difference_and_limits`

A test whose input file is missing reports `SKIPPED`, names what is missing, and the
reasons are listed again at the end of the run; a file that is present but wrong still
fails it. `CONFIG["allow_skips"]` decides whether a run with skipped tests is a success.

**Analyses that need image data.** Some figures are drawn from tables that were computed
from the images and masks of the study by scripts that are not part of this repository: the
geometry of the aortic mask, the hotspot tables, the
interpolation comparison and the SUVmax over the erosion target τ. These tables are not part of
this repository. The figures of the τ decision are included
(`results/tau_vergleich.json`). The grid tables
of `results/figures_input/` (`grid_*.csv`) come from `05_gridsearch.py` of this
repository: the summary of each run with the steps of the selection rule marked
(`annotate_selection` of `src/gridsearch.py`). The runs used the development cohort
(74 cases), the reader values of `data/reference_measurements.csv`, and the defaults of
the `CONFIG` block for the grid (target fractions 1.0 to 0.1 in steps of 0.1; for L3 no
Hounsfield cutoff and 300 to 1000 HU in steps of 100) and for the selection rule
(`mae_tolerance` 0.01, slope 0.8 to 1.2, |intercept| at most 0.25); they differed in
`organs`, `selection.metric` and `reference_metric`: one run each for `"aorta"` (the
mask path of the pipeline), `"L3"` and `"liver"` with `"median"` and `"mean"` (the
tables `grid_*_suvmedian.csv` and `grid_aorta_suvmean.csv`), and one run of all three
organs with `"max"` and `"max"` (the tables `grid_*_suvmax.csv`).

## Limitations

**Only `Units == "BQML"` is implemented.** PET series stored as `CNTS` or `GML`
raise `UnsupportedUnitsError`. The cohort this pipeline was developed and
validated on is `BQML` throughout, and no `CNTS` or `GML` series was available
to test a vendor-specific implementation against. Shipping an untested
conversion path would be worse than declining one: for `CNTS` the scale factor
lives in a vendor-private element whose meaning differs between manufacturers,
and an error there is a silent, constant multiplicative bias on every reported
value. Both branches can be added once test data is available.

**No default values are substituted.** A missing patient weight, injected dose,
half life or time stamp raises. An uptake time that is negative or longer than
six hours raises. This is deliberate: a plausible-looking default scales every
value in a study by the same wrong factor and stays invisible in any
within-cohort comparison.

**Reproducibility is stated for a pinned TotalSegmentator version.** The
segmentation back end is deterministic only at a fixed version. Network
inference runs on a GPU and is not bit-reproducible across drivers and library
versions. The frozen segmentation masks of the study are therefore treated as the
input of everything after them: the stages downstream of the masks are
bit-for-bit reproducible and are tested as such, and that boundary is where the
reproducibility claim of this repository lies. The masks are not part of this
repository. TotalSegmentator 1.5.6 is named in the manuscript and in
`config/final_parameters.yaml`.

**Data protection.** This repository contains no patient data: no image, no DICOM header
value, no date of a patient or an examination and no path; the shipped tables are aggregated
over the cohorts. The one date in the shipped files is not a date of a patient or an
examination: the time at which `results/tau_vergleich.json` was computed. Figures that need
image data, or an assignment per case, are not drawn by this repository. That concerns Fig. 2
and Fig. 3 (the post-processing of the aortic and of the L3 mask, drawn on CT slices of one
case), the slice images through the aorta (CT and PET around the hottest voxel that the
setting τ = 0.20 adds to the mask) and Supplementary Fig. 10 and 11, which require a clinical
assignment per case. The other figures are drawn by `06_figures.py` from its input tables.

## License

Apache License 2.0, see `LICENSE`.

The licences of every package pinned in `requirements.txt` and `requirements-segmentation.txt` are listed in
`THIRD_PARTY_LICENSES.md`. The final parameter values are tabulated in `PARAMETERS.md`;
`config/final_parameters.yaml` is their source.
