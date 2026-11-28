"""Grid search for the erosion hyperparameters, and the selection of the best value.

The pipeline erodes a raw organ mask until a target fraction ``alpha`` of its
volume is left. The target fraction, and for the third lumbar vertebra also the
Hounsfield cutoff of the de-masking, were chosen by a grid search with five-fold
cross-validation against the reader measurements. This module is that search.
It is the common core of the three organ searches (liver, aorta, L3) and of the
selection script; the organ specifics are three small functions at the end.

What a search does, per organ:

1. ``prepare_data`` lists the cases, in sorted order, together with the paths of
   the segmentation, the PET image on the CT grid, for L3 also the CT, and the
   reader value of the case. The reader values are a parameter, not read from a
   file here.
2. ``split_data`` makes the five folds with scikit-learn's ``KFold`` (five
   splits, shuffled, ``random_state=0``). The folds refer to positions in the
   sorted case list, so the order of that list is part of the result.
3. ``precompute_relative_erosions`` erodes the raw mask step by step with a
   3 x 3 x 3 kernel until at most 10 percent of its volume is left.
   ``select_step_for_fraction`` picks, for a target fraction, the last step whose
   remaining fraction is at or above it.
4. ``cross_validate_relative`` does that for every case and every target
   fraction, measures the SUVmean, SUVmedian and SUVmax on the picked mask, and
   reports per fold and averaged over the folds the mean absolute error,
   correlation, slope and intercept against the reader values. Only the families that
   belong to the reader statistic of the search mean anything (``keep_reference_columns``):
   against the reader's mean the SUVmean and SUVmedian, against the reader's maximum the
   SUVmax.
5. ``select_best_alpha`` picks the configuration from the averaged table, on the
   SUVmedian (the rule of the manuscript), the SUVmean or the SUVmax;
   ``annotate_selection`` marks the steps of that rule in the table.

The aorta search takes the way of the pipeline: crop to the heart height after the
selection of the largest component of the heart map, erosion of that crop, ventral
correction behind the erosion, measurement on the corrected mask.

The statistics of the PET values inside each eroded mask (count, NaN flag, mean,
median, maximum) are computed as soon as the series of a case exists, and only they
are kept. That makes the per-case interim result small enough to store, which the
driver does.

The default target fractions are ``np.arange(1.0, 0.09, -0.10)``,
which ends at 0.1000000000000002 and not exactly at 0.1. A mask whose fraction is
exactly 0.1 is therefore not accepted at the last grid point, where the pipeline
(``postprocessing.relative_erosion``) accepts it.
"""

from __future__ import annotations

import glob
import json
import os
import re
from datetime import datetime
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
from scipy.stats import linregress
from sklearn.model_selection import KFold

from extraction import load_volume
from postprocessing import (
    LABEL_AORTA,
    LABEL_LIVER,
    LABEL_VERTEBRA_L3,
    apply_hu_demasking,
    crop_mask_to_heart_height,
    extract_organ_mask,
    remove_ventral_part_using_left_atrium,
)

__all__ = [
    "AORTA",
    "CT_FOLDERS",
    "L3",
    "LIVER",
    "ORGANS",
    "Organ",
    "annotate_selection",
    "cache_path",
    "cross_validate_relative",
    "interim_result_is_current",
    "keep_reference_columns",
    "log",
    "patient_key",
    "precompute_all_patients",
    "precompute_patient",
    "precompute_patient_cached",
    "precompute_relative_erosions",
    "prepare_data",
    "select_best_alpha",
    "select_mask_for_fraction",
    "select_step_for_fraction",
    "setting_label",
    "split_data",
    "summarize_steps",
]


# ============================================================
# HELPER
# ============================================================


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def patient_key(patient: dict) -> str:
    return f"{patient['PatientID']}_{patient['Visit']}"


# ============================================================
# DATA PREPARATION
# ============================================================

# Where the CT NIfTI of a case can live, in order of preference. The two runs are
# not laid out identically: the development cohort has "CT_niftii", the test cohort
# only the copy under "TMTV_Net_Conversions\\CT". Same list as in 02_extract.py, whose third
# entry, "CT", is where 01_convert.py writes the CT.
CT_FOLDERS = (
    "CT_niftii",
    os.path.join("TMTV_Net_Conversions", "CT"),
    "CT",
)


def _subfolders(path: str) -> List[str]:
    return sorted(name for name in os.listdir(path) if os.path.isdir(os.path.join(path, name)))


def prepare_data(
    conversions_root: str,
    cases_root: str,
    reference: Mapping[str, float],
    needs_ct: bool = False,
    only_cases: Sequence[str] = (),
) -> List[dict]:
    """The cases of a search, sorted by case name and visit.

    ``conversions_root`` holds one folder per case and visit with the PET image
    on the CT grid (``PET_SUV_interpolated``) and the CT; ``cases_root`` holds the
    segmentation (``TotalSegmentatorResults/output.nii``). ``reference`` maps a case
    name to the reader value the search is scored against.

    A case that lacks a file or a reference value is left out and named in the log,
    it does not stop the search. With ``needs_ct`` the CT has to be there as well,
    looked up in ``CT_FOLDERS``.
    """
    data = []
    log("Starting data preparation...")

    for patient_id in _subfolders(conversions_root):
        if only_cases and patient_id not in only_cases:
            continue
        for visit in _subfolders(os.path.join(conversions_root, patient_id)):
            visit_folder = os.path.join(conversions_root, patient_id, visit)

            pet_files = sorted(glob.glob(os.path.join(visit_folder, "PET_SUV_interpolated", "*.nii.gz")))
            ct_files = []
            if needs_ct:
                for folder in CT_FOLDERS:
                    ct_files = sorted(glob.glob(os.path.join(visit_folder, folder, "*.nii.gz")))
                    if ct_files:
                        break
            seg_path = os.path.join(
                cases_root, patient_id, visit, "TotalSegmentatorResults", "output.nii"
            )

            missing = []
            if not pet_files:
                missing.append("PET image")
            if needs_ct and not ct_files:
                missing.append("CT image")
            if not os.path.exists(seg_path):
                missing.append("segmentation")
            if patient_id not in reference:
                missing.append("reference value")
            if missing:
                log(f"Skipped {patient_id}_{visit}: no {', '.join(missing)}")
                continue

            patient = {
                "PatientID": patient_id,
                "Visit": visit,
                "PET_path": pet_files[0],
                "SEG_path": seg_path,
                "GroundTruth": float(reference[patient_id]),
            }
            if needs_ct:
                patient["CT_path"] = ct_files[0]
            data.append(patient)

    log(f"Data preparation finished ({len(data)} cases).")
    return data


def split_data(data):
    return list(KFold(n_splits=5, shuffle=True, random_state=0).split(data))


# ============================================================
# RELATIVE EROSION
# ============================================================


# Lower limit of the erosion series that the search precomputes per case: the series stops at the first step that
# keeps at most this fraction of the volume. A target fraction below it would silently get that last step instead of
# the mask the pipeline erodes to (relative_erosion), so cross_validate_relative refuses it.
SERIES_LOWER_LIMIT = 0.1


def precompute_relative_erosions(mask, min_fraction=SERIES_LOWER_LIMIT):
    kernel = np.ones((3, 3, 3), dtype=bool)
    original_volume = mask.sum()

    series = []
    current = mask.copy()
    iteration = 0

    while True:
        vol = current.sum()
        frac = vol / original_volume if original_volume > 0 else 0

        series.append({
            "iteration": iteration,
            "fraction": frac,
            "mask": current.copy()
        })

        if frac <= min_fraction or vol == 0:
            break

        current = binary_erosion(current, kernel)
        iteration += 1

    return series


def select_step_for_fraction(series, target_fraction):
    """
    Picks the last step whose fraction is >= target_fraction.
    As soon as an erosion would take the fraction below the value, the
    previous step is returned. The first step is always valid.
    """

    last_valid = series[0]  # the first step is always valid

    for e in series:
        if e["fraction"] >= target_fraction:
            last_valid = e
        else:
            break  # first undershoot -> stop

    return last_valid


def select_mask_for_fraction(series, target_fraction):
    """The rule of ``select_step_for_fraction`` on a series that carries its masks."""
    last_valid = select_step_for_fraction(series, target_fraction)
    return last_valid["mask"], last_valid["fraction"], last_valid["iteration"]


def summarize_steps(series, pet, final_mask=None):
    """Keep of each eroded mask only what the cross-validation reads from it.

    The cross-validation takes the PET values inside the picked mask and needs their
    count, whether one of them is NaN, their mean, their median and their maximum.
    ``final_mask``, if given, turns each eroded mask into the mask that is measured (the
    ventral correction of the aorta). The fraction stays that of the eroded mask, because
    the target fraction counts the volume before that correction.
    """
    steps = []
    for e in series:
        mask = e["mask"] if final_mask is None else final_mask(e["mask"])
        values = pet[mask]
        steps.append({
            "iteration": int(e["iteration"]),
            "fraction": float(e["fraction"]),
            "n_values": int(values.size),
            "has_nan": bool(np.isnan(values).any()),
            "mean": float(values.mean()) if values.size else float("nan"),
            "median": float(np.median(values)) if values.size else float("nan"),
            "max": float(values.max()) if values.size else float("nan"),
        })
    return steps


# ============================================================
# PRECOMPUTATION
# ============================================================


def precompute_patient(patient: dict, organ: "Organ", setting: Mapping[str, object]) -> dict:
    """The erosion series of one case for one setting, reduced by ``summarize_steps``."""
    seg = load_volume(patient["SEG_path"])
    pet = load_volume(patient["PET_path"])
    ct = load_volume(patient["CT_path"]) if organ.needs_ct else None

    raw_mask = organ.raw_mask(seg, ct, setting)
    final_mask = None if organ.final_mask is None else (lambda mask: organ.final_mask(mask, seg, setting))
    return {"erosions": summarize_steps(precompute_relative_erosions(raw_mask), pet, final_mask)}


def setting_label(setting: Mapping[str, object]) -> str:
    return "_".join(f"{name}={value}" for name, value in setting.items()) or "default"


def cache_path(cache_dir: str, organ: "Organ", setting: Mapping[str, object], patient: dict) -> str:
    """The interim result of one case under one setting."""
    return os.path.join(cache_dir, organ.name, setting_label(setting), f"{patient_key(patient)}.json")


def interim_result_is_current(path: str) -> bool:
    """Whether the interim result at ``path`` exists and holds what the cross-validation reads.

    An interim result without ``max`` per step is computed again.
    """
    if not os.path.isfile(path):
        return False
    with open(path, "r", encoding="utf-8") as handle:
        return all("max" in step for step in json.load(handle)["erosions"])


def precompute_patient_cached(
    patient: dict,
    organ: "Organ",
    setting: Mapping[str, object],
    cache_dir: Optional[str] = None,
    recompute: bool = False,
) -> Tuple[dict, str]:
    """``precompute_patient`` with a per-case interim result; returns the result and where it came from."""
    path = None
    if cache_dir:
        path = cache_path(cache_dir, organ, setting, patient)
        if interim_result_is_current(path) and not recompute:
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle), "interim result"

    result = precompute_patient(patient, organ, setting)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(result, handle)
    return result, "computed"


def precompute_all_patients(data, organ, setting, cache_dir=None, recompute=False):
    store = {}

    log("Starting full morphological precomputation...")

    for i, patient in enumerate(data, 1):
        key = patient_key(patient)
        result, source = precompute_patient_cached(patient, organ, setting, cache_dir, recompute)
        log(f"Precompute {i}/{len(data)}: {key} ({source})")

        store[key] = {
            "erosions": result["erosions"],
            "gt": patient["GroundTruth"]
        }

    return store


# ============================================================
# CROSS VALIDATION
# ============================================================


def cross_validate_relative(
    data,
    folds,
    target_fractions,
    organ,
    settings,
    cache_dir=None,
    recompute=False,
):
    """Five-fold cross-validation of every target fraction under every setting.

    ``settings`` is a list of dictionaries, one per variant of the raw mask that is
    searched (for L3 the Hounsfield cutoff, for liver and aorta a single empty one).
    Their entries are the leading columns of both result tables. Returns the table
    with one row per setting, target fraction and fold, and the table averaged over
    the folds.

    A target fraction below :data:`SERIES_LOWER_LIMIT` is refused with a ``ValueError``: the erosion series of a case
    ends at that limit, and a smaller target fraction would get the last step of the series, not the pipeline's mask.
    """
    below = [float(alpha) for alpha in target_fractions if float(alpha) < SERIES_LOWER_LIMIT]
    if below:
        raise ValueError(
            f"target fractions below {SERIES_LOWER_LIMIT} are refused: {below}. The erosion series of each case stops "
            f"at the first step that keeps at most {SERIES_LOWER_LIMIT} of the volume, so a smaller target fraction "
            "would get that step instead of the mask the pipeline erodes to."
        )
    # Global collectors
    all_single_fold_rows = []
    all_aggregated_rows = []

    for setting in settings:

        log(f"=== {organ.name}: {setting_label(setting)} ===")

        precomputed = precompute_all_patients(
            data, organ, setting, cache_dir, recompute
        )

        for alpha in target_fractions:

            log(f"--- Alpha {alpha:.2f}  ---")

            fold_mae_mean = []
            fold_mae_median = []
            fold_mae_max = []
            fold_corr_mean = []
            fold_corr_median = []
            fold_corr_max = []
            fold_slope_mean = []
            fold_slope_median = []
            fold_slope_max = []
            fold_intercept_mean = []
            fold_intercept_median = []
            fold_intercept_max = []

            fold_failed = False

            for fold_idx, (_, val_idx) in enumerate(folds, 1):
                log(f"Fold {fold_idx}/5")

                mean_preds = []
                median_preds = []
                max_preds = []
                refs = []

                used_patient_keys = []
                used_actual_fractions = []
                used_iterations = []

                for i in val_idx:
                    patient = data[i]
                    key = patient_key(patient)
                    p = precomputed[key]

                    step = select_step_for_fraction(
                        p["erosions"], alpha
                    )

                    if step["n_values"] == 0 or step["has_nan"]:
                        fold_failed = True
                        break

                    mean_preds.append(step["mean"])
                    median_preds.append(step["median"])
                    max_preds.append(step["max"])
                    refs.append(p["gt"])

                    used_patient_keys.append(key)
                    used_actual_fractions.append(float(step["fraction"]))
                    used_iterations.append(int(step["iteration"]))

                if fold_failed or len(refs) < 3:
                    break

                mae_mean = np.mean(np.abs(np.array(mean_preds) - refs))
                slope_m, int_m, corr_m, _, _ = linregress(refs, mean_preds)

                mae_median = np.mean(np.abs(np.array(median_preds) - refs))
                slope_md, int_md, corr_md, _, _ = linregress(refs, median_preds)

                mae_max = np.mean(np.abs(np.array(max_preds) - refs))
                slope_mx, int_mx, corr_mx, _, _ = linregress(refs, max_preds)

                # Store the single fold
                all_single_fold_rows.append({
                    **setting,

                    "Alpha": alpha,
                    "Fold": fold_idx,
                    "MAE_Median": mae_median,
                    "Corr_Median": corr_md,
                    "Slope_Median": slope_md,
                    "Intercept_Median": int_md,
                    "MAE_Mean": mae_mean,
                    "Corr_Mean": corr_m,
                    "Slope_Mean": slope_m,
                    "Intercept_Mean": int_m,
                    "MAE_Max": mae_max,
                    "Corr_Max": corr_mx,
                    "Slope_Max": slope_mx,
                    "Intercept_Max": int_mx,
                    "Validation Indices": val_idx.tolist(),
                    "Used Patient Keys": used_patient_keys,
                    "Used Actual Fractions": used_actual_fractions,
                    "Used Erosion Iterations": used_iterations,
                    "Mean Predictions": mean_preds,
                    "Median Predictions": median_preds,
                    "Max Predictions": max_preds,
                    "Reference Values": refs,
                })

                fold_mae_mean.append(mae_mean)
                fold_mae_median.append(mae_median)
                fold_mae_max.append(mae_max)
                fold_corr_mean.append(corr_m)
                fold_corr_median.append(corr_md)
                fold_corr_max.append(corr_mx)
                fold_slope_mean.append(slope_m)
                fold_slope_median.append(slope_md)
                fold_slope_max.append(slope_mx)
                fold_intercept_mean.append(int_m)
                fold_intercept_median.append(int_md)
                fold_intercept_max.append(int_mx)

            if fold_failed or len(fold_mae_median) != len(folds):
                log(f"Alpha {alpha:.2f} dropped: a fold could not be scored")
                continue

            # Aggregated over the folds
            all_aggregated_rows.append({
                **setting,

                "Alpha": alpha,
                "MAE_Mean_Mean": np.mean(fold_mae_mean),
                "MAE_Mean_SD": np.std(fold_mae_mean, ddof=1),
                "Corr_Mean": np.mean(fold_corr_mean),
                "Slope_Mean": np.mean(fold_slope_mean),
                "Intercept_Mean": np.mean(fold_intercept_mean),
                "MAE_Median_Mean": np.mean(fold_mae_median),
                "MAE_Median_SD": np.std(fold_mae_median, ddof=1),
                "Corr_Median": np.mean(fold_corr_median),
                "Slope_Median": np.mean(fold_slope_median),
                "Intercept_Median": np.mean(fold_intercept_median),
                "MAE_Max_Mean": np.mean(fold_mae_max),
                "MAE_Max_SD": np.std(fold_mae_max, ddof=1),
                "Corr_Max": np.mean(fold_corr_max),
                "Slope_Max": np.mean(fold_slope_max),
                "Intercept_Max": np.mean(fold_intercept_max),
            })

    return (
        pd.DataFrame(all_single_fold_rows),
        pd.DataFrame(all_aggregated_rows),
    )


# ============================================================
# HYPERPARAMETER SELECTION LOGIC
# ============================================================


SELECTION_TAGS = {"median": "Median", "mean": "Mean", "max": "Max"}


def _selection_columns(metric: str) -> Tuple[str, str, str, str]:
    """The four columns the rule reads for ``metric``: MAE, its SD over the folds, slope, intercept."""
    if metric not in SELECTION_TAGS:
        raise ValueError(f"metric must be one of {sorted(SELECTION_TAGS)}, not {metric!r}")
    tag = SELECTION_TAGS[metric]
    return f"MAE_{tag}_Mean", f"MAE_{tag}_SD", f"Slope_{tag}", f"Intercept_{tag}"


def select_best_alpha(
    summary_df: pd.DataFrame,
    mae_tolerance: float,
    slope_range: Tuple[float, float],
    intercept_abs_max: float,
    metric: str = "median",
):
    """
    Selects the best alpha based on:
    1) minimal MAE_Median_Mean
    2) tolerance band around the minimum
    3) plausibility constraints (slope & intercept)
    4) stability (MAE_Median_SD)

    ``metric`` decides which group of columns is read: "median" (the default, the rule
    of the manuscript) reads MAE_Median_Mean, MAE_Median_SD, Slope_Median and
    Intercept_Median as written above; "mean" reads MAE_Mean_Mean, MAE_Mean_SD,
    Slope_Mean and Intercept_Mean and "max" the same four groups of the SUVmax, in the
    same four steps.
    """

    mae_column, sd_column, slope_column, intercept_column = _selection_columns(metric)

    required_cols = [
        "Alpha",
        mae_column,
        sd_column,
        slope_column,
        intercept_column,
    ]

    for c in required_cols:
        if c not in summary_df.columns:
            raise ValueError(f"Missing required column: {c}")

    df = summary_df.copy()

    # ------------------------------------------------------------
    # 1) Global minimum MAE
    # ------------------------------------------------------------
    best_mae = df[mae_column].min()

    # ------------------------------------------------------------
    # 2) Tolerance band
    # ------------------------------------------------------------
    candidates = df[
        df[mae_column] <= best_mae + mae_tolerance
    ].copy()

    # ------------------------------------------------------------
    # 3) Plausibility filter
    # ------------------------------------------------------------
    candidates = candidates[
        (candidates[slope_column] >= slope_range[0]) &
        (candidates[slope_column] <= slope_range[1]) &
        (candidates[intercept_column].abs() <= intercept_abs_max)
    ].copy()

    if candidates.empty:
        raise RuntimeError(
            "No valid hyperparameter after plausibility filtering. "
            "Consider relaxing thresholds."
        )

    # ------------------------------------------------------------
    # 4) Stability first, then MAE
    # ------------------------------------------------------------
    candidates = candidates.sort_values(
        by=[sd_column, mae_column],
        ascending=[True, True]
    )

    best_row = candidates.iloc[0]

    return best_row, candidates


# The reader statistic a search is scored against decides which estimators are compared with it: against the reader's
# mean the SUVmean and the SUVmedian of the pipeline, against the reader's maximum the SUVmax. A column of another family
# would compare the pipeline's statistic with a reference that does not measure the same thing.
REFERENCE_FAMILIES = {"mean": ("Mean", "Median"), "max": ("Max",)}

_COLUMN_TAG = re.compile(r"^(?:(?:MAE|Corr|Slope|Intercept)_(Mean|Median|Max)(?:_Mean|_SD)?|(Mean|Median|Max) Predictions)$")


def keep_reference_columns(table: pd.DataFrame, reference_metric: str) -> pd.DataFrame:
    """The table with only the column families that were scored against ``reference_metric``.

    ``cross_validate_relative`` computes error, correlation, slope, intercept and the predictions for the SUVmean, the
    SUVmedian and the SUVmax of every case. Only those that belong to the reference of the search mean anything: "mean"
    keeps the SUVmean and SUVmedian columns, "max" the SUVmax columns. The other families are dropped, not marked; every
    other column (folds, keys, fractions, reference values, the setting) stays.
    """
    if reference_metric not in REFERENCE_FAMILIES:
        raise ValueError(f"reference_metric must be one of {sorted(REFERENCE_FAMILIES)}, not {reference_metric!r}")
    keep = REFERENCE_FAMILIES[reference_metric]
    drop = []
    for column in table.columns:
        found = _COLUMN_TAG.match(str(column))
        if found and (found.group(1) or found.group(2)) not in keep:
            drop.append(column)
    return table.drop(columns=drop)


def annotate_selection(
    summary_df: pd.DataFrame,
    mae_tolerance: float,
    slope_range: Tuple[float, float],
    intercept_abs_max: float,
    metric: str = "median",
) -> pd.DataFrame:
    """The summary table with the steps of the rule of ``select_best_alpha`` marked, row by row.

    Four columns are added, "yes" or "no": ``Within tolerance band`` (the MAE of the target is within
    ``mae_tolerance`` of the lowest one), ``Passes plausibility filter`` (slope and intercept of the
    target), ``Considered for selection`` and ``Selected`` (the one row the rule chooses, "" for the
    others). The search space holds only configurations the pipeline realises, no row is computed and
    left out, so every row is considered. The band and the filter are marked on every row, not only
    within the band: the candidates of the rule are the rows with both "yes". If no row of the band
    passes the filter, ``select_best_alpha`` raises and this table has no selected row.
    """
    try:
        best_row, _ = select_best_alpha(summary_df, mae_tolerance, slope_range, intercept_abs_max, metric)
    except RuntimeError:
        best_row = None
    mae_column, _, slope_column, intercept_column = _selection_columns(metric)

    marked = summary_df.copy()
    marked["Within tolerance band"] = np.where(marked[mae_column] <= marked[mae_column].min() + mae_tolerance, "yes", "no")
    marked["Passes plausibility filter"] = np.where(
        (marked[slope_column] >= slope_range[0]) & (marked[slope_column] <= slope_range[1])
        & (marked[intercept_column].abs() <= intercept_abs_max), "yes", "no")
    marked["Considered for selection"] = "yes"
    marked["Selected"] = "" if best_row is None else np.where(marked.index == best_row.name, "yes", "")
    return marked


# ============================================================
# ORGAN SECTIONS
# ============================================================


class Organ(NamedTuple):
    """What differs between the three searches.

    ``name`` names the output folder; ``reference_region`` is the region of the reader
    table the organ is scored against; ``needs_ct`` says whether the raw mask is built
    from the CT as well; ``raw_mask(segmentation, ct, setting)`` returns the mask that
    the erosion series starts from. ``final_mask(mask, segmentation, setting)``, if the
    organ has one, turns an eroded mask into the mask that is measured (the ventral
    correction of the aorta); the fractions of the series are counted before it.
    """

    name: str
    reference_region: str
    needs_ct: bool
    raw_mask: Callable[[np.ndarray, Optional[np.ndarray], Mapping[str, object]], np.ndarray]
    final_mask: Optional[Callable[[np.ndarray, np.ndarray, Mapping[str, object]], np.ndarray]] = None


def _liver_raw_mask(segmentation, ct, setting):
    return extract_organ_mask(segmentation, LABEL_LIVER)


def _aorta_raw_mask(segmentation, ct, setting):
    # The way of the pipeline: cut at the heart height after the largest component of the heart map, then erode.
    return crop_mask_to_heart_height(extract_organ_mask(segmentation, LABEL_AORTA), segmentation)


def _aorta_final_mask(mask, segmentation, setting):
    # Behind the erosion, before the measurement: everything ventral of the left atrium goes.
    return remove_ventral_part_using_left_atrium(mask, segmentation)


def _l3_raw_mask(segmentation, ct, setting):
    # Hounsfield de-masking first (setting "HU_Cutoff", None keeps the mask), then erode.
    return apply_hu_demasking(extract_organ_mask(segmentation, LABEL_VERTEBRA_L3), ct, setting["HU_Cutoff"])


LIVER = Organ("liver", "liver", False, _liver_raw_mask)
AORTA = Organ("aorta", "aorta", False, _aorta_raw_mask, _aorta_final_mask)
L3 = Organ("L3", "vertebra_L3", True, _l3_raw_mask)

ORGANS: Dict[str, Organ] = {organ.name: organ for organ in (LIVER, AORTA, L3)}
