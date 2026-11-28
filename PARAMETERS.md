# Final parameters

The values below are copied from `config/final_parameters.yaml`, which is the source: if the two differ, the YAML file
is right, and `test_config_integrity` holds the file against the code. Only the settings are listed. The
conventions the manuscript leaves open (`conventions`) and the decision on the aorta erosion target (`tau_decision`)
are explained in the YAML file and in the README.

Pipeline version: `1.0.0`.

| Parameter | Value |
|---|---|
| `segmentation.tool` | `TotalSegmentator` |
| `segmentation.version` | `1.5.6` |
| `segmentation.task` | `total` |
| `segmentation.labels.liver` | `5` |
| `segmentation.labels.aorta` | `7` |
| `segmentation.labels.vertebra_L3` | `20` |
| `segmentation.labels.heart` | `[44, 45, 46, 47, 48]` |
| `segmentation.labels.left_atrium` | `45` |
| `segmentation.label_table` | `Resources/TotalSegmentator/Label_Region_Table.xlsx` |
| `segmentation.frozen_masks_are_the_verification_input` | `true` |
| `resampling.library` | `SimpleITK` |
| `resampling.version` | `2.5.6` |
| `resampling.interpolator` | `bspline3` |
| `resampling.output_geometry` | `copied from the segmentation image (size, spacing, origin, direction)` |
| `resampling.output_pixel_type` | `float32` |
| `suv_scaling.units_supported` | `["BQML"]` |
| `suv_scaling.decay_reference` | `START` |
| `suv_scaling.half_life_source` | `(0018,1075) Radionuclide Half Life` |
| `suv_scaling.dose_source` | `(0018,1074) Radionuclide Total Dose` |
| `suv_scaling.weight_source` | `(0010,1030) Patient's Weight` |
| `suv_scaling.injection_time_source` | `(0018,1078) Radiopharmaceutical Start DateTime` |
| `suv_scaling.injection_time_fallback` | `SeriesDate + (0018,1072) Radiopharmaceutical Start Time` |
| `suv_scaling.acquisition_time_source` | `(0008,0021) Series Date + (0008,0031) Series Time` |
| `suv_scaling.rescale_slope_intercept_applied_here` | `false` |
| `suv_scaling.max_plausible_uptake_hours` | `6` |
| `suv_scaling.missing_header_values` | `raise` |
| `postprocessing.kernel_size` | `3` |
| `postprocessing.liver.tau` | `0.1` |
| `postprocessing.liver.hu_cutoff` | `null` |
| `postprocessing.liver.largest_component` | `false` |
| `postprocessing.liver.fill_holes` | `false` |
| `postprocessing.l3.tau` | `0.1` |
| `postprocessing.l3.hu_cutoff` | `800` |
| `postprocessing.l3.largest_component` | `false` |
| `postprocessing.l3.fill_holes` | `false` |
| `postprocessing.l3.order` | `["hu_demasking", "relative_erosion"]` |
| `postprocessing.aorta.tau` | `0.2` |
| `postprocessing.aorta.hu_cutoff` | `null` |
| `postprocessing.aorta.order` | `["crop_to_heart_height", "relative_erosion", "ventral_correction"]` |
| `postprocessing.aorta.largest_component_on` | `heart_map` |
| `postprocessing.aorta.largest_component_on_aorta` | `false` |
| `postprocessing.aorta.ventral_correction` | `true` |
| `postprocessing.aorta.ventral_reference` | `mean y position of TotalSegmentator label 45` |
| `determinism.seed` | `20260902` |
| `determinism.python_hash_seed` | `0` |
| `determinism.num_threads` | `1` |
| `determinism.file_listings_sorted` | `true` |
| `tolerances.stage1_suv_factor_relative` | `1e-12` |
| `tolerances.phantom_relative` | `1e-05` |
