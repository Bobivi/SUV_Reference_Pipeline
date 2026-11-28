"""Grid search of the erosion hyperparameters: the driver.

For each organ in ``CONFIG["organs"]`` it lists the cases of the development cohort,
makes the five folds, runs the cross-validation of ``src/gridsearch.py`` over the
target fractions (for L3 also over the Hounsfield cutoffs), writes the two result
tables and the full grid table, selects the best configuration and plots the mean
absolute error over the target fraction. If no row of the tolerance band passes the
plausibility filter, nothing is selected and the run says so. The aorta is searched on the mask the pipeline
measures.

The grid tables of the searches the manuscript reports, with the steps of the selection
rule marked, are in ``results/figures_input/grid_*.csv``. ``CONFIG["target_fractions"]``
and ``CONFIG["hu_cutoffs"]`` can be narrowed for a trial.

The reader values come from a table, ``CONFIG["reference_csv"]``, not from the pipeline
output.

Per case and setting the erosion series is stored as a small JSON file and used again
on a restart. ``CONFIG["workers"]`` above 1 computes the cases that are still missing
in several processes first.

No command line arguments. Open the file, adjust CONFIG, press F5.
"""

from __future__ import annotations

import concurrent.futures
import os
import sys
import time

# ============================================================
# CONFIG
# ============================================================

CONFIG = {
    # --- root -----------------------------------------------------------
    # Root folder of the local holdings: the image data and the outputs.
    # Every path of this block that is not absolute is read relative to it.
    # None: relative to the working directory.
    "root": None,

    # --- input ----------------------------------------------------------
    # The development cohort; the paths are placeholders. "cases": one folder per case with the
    # segmentation (<case>/<visit>/TotalSegmentatorResults/output.nii); "conversions": the NIfTI
    # images (<case>/<visit>/{CT_niftii, PET_SUV_interpolated, ...}).
    "cases": "training_cohort/outputs/segmentations",
    "conversions": "training_cohort/outputs/conversions",

    # Reader values, relative to the repository unless absolute. "reference_dataset" is the
    # cohort in that table, "reference_metric" the reader statistic the search is scored against.
    "reference_csv": "data/reference_measurements.csv",
    "reference_dataset": "training",
    "reference_metric": "mean",

    # --- what is searched -----------------------------------------------------
    # "liver", "aorta", "L3". The aorta takes the way of the pipeline.
    "organs": ["liver", "aorta", "L3"],
    # Target fractions: np.arange(start, stop, step), or an explicit list.
    # Values below 0.1 (gridsearch.SERIES_LOWER_LIMIT) are refused: the erosion series of a case ends there.
    "target_fractions": {"start": 1.0, "stop": 0.09, "step": -0.10},
    # Hounsfield cutoffs of the L3 search; None means no de-masking.
    "hu_cutoffs": [None, 300, 400, 500, 600, 700, 800, 900, 1000],

    # Restrict to these case names, for a quick trial. [] means all of them.
    "only_cases": [],

    # --- selection of the best configuration ------------------------------------------
    # "metric": which estimator the rule of section 2.6 reads. "median" (the rule of the manuscript) reads the
    # columns MAE_Median_*, Slope_Median and Intercept_Median, "mean" the same four groups of the SUVmean
    # and "max" those of the SUVmax. The estimator is scored against the reader statistic of
    # "reference_metric" above: for the SUVmax set that to "max" as well (any other combination stops the
    # run). The result tables carry only the columns of the estimators that belong to that reference:
    # the SUVmean and SUVmedian against the reader's mean, the SUVmax against the reader's maximum.
    # For a run with "mean" or "max" set "output_dir" to another folder, so that the tables of the
    # SUVmedian run are not overwritten.
    "selection": {"mae_tolerance": 0.01, "slope_range": (0.8, 1.2), "intercept_abs_max": 0.25,
                  "metric": "median"},

    # --- output ---------------------------------------------------------
    # One folder per organ below "output_dir"; the interim results are in "cache".
    "output_dir": "output/gridsearch",

    # --- resume -----------------------------------------------------------
    "cache_per_case": True,
    "recompute": False,          # True ignores the interim results
    # Processes for the cases without an interim result; 1 computes them one after the other.
    "workers": 1,

    # --- plots ------------------------------------------------------------
    "write_plots": True,
    "plot_dpi": 150,
}

# ============================================================

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)
sys.path.insert(0, os.path.join(_HERE, "src"))


def _under_root(path: str) -> str:
    """A path of CONFIG: an absolute one stays, a relative one lies under CONFIG["root"]."""
    if not CONFIG["root"] or os.path.isabs(path):
        return path
    return os.path.join(CONFIG["root"], path)


import matplotlib                                          # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt                            # noqa: E402
import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402

import gridsearch                                          # noqa: E402
from gridsearch import log                                 # noqa: E402


# ============================================================
# HELPERS
# ============================================================


def read_reference(path: str, dataset: str, region: str, metric: str) -> dict:
    """Case name -> reader value of one region, from the long-format reader table."""
    table = pd.read_csv(path, dtype={"used_in_analysis": str})
    table = table[(table["dataset"] == dataset) & (table["region_base"] == region)
                  & (table["reader_metric"] == metric) & (table["used_in_analysis"] == "True")]
    if table["case"].duplicated().any():
        raise ValueError(f"{path}: more than one {metric} value per case for {region}")
    return dict(zip(table["case"], table["value"].astype(float)))


def settings_of(organ) -> list:
    """The variants of the raw mask that are searched: the cutoffs for L3, one empty setting otherwise."""
    if organ.name == "L3":
        return [{"HU_Cutoff": cutoff} for cutoff in CONFIG["hu_cutoffs"]]
    return [{}]


def fill_interim_results(data, organ, settings, cache_dir):
    """Compute the cases without an interim result in CONFIG["workers"] processes."""
    tasks = []
    for setting in settings:
        for patient in data:
            if CONFIG["recompute"] or not gridsearch.interim_result_is_current(gridsearch.cache_path(cache_dir, organ, setting, patient)):
                tasks.append((patient, organ, setting))
    if not tasks:
        return
    log(f"{len(tasks)} erosion series without interim result, {CONFIG['workers']} processes")
    with concurrent.futures.ProcessPoolExecutor(max_workers=CONFIG["workers"]) as pool:
        futures = {
            pool.submit(gridsearch.precompute_patient_cached, patient, organ, setting, cache_dir,
                        CONFIG["recompute"]): (patient, setting)
            for patient, organ, setting in tasks
        }
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            patient, setting = futures[future]
            future.result()
            log(f"  {done:3d}/{len(tasks)}  {gridsearch.patient_key(patient)}  "
                f"{gridsearch.setting_label(setting)}")


def selection_columns() -> tuple:
    """The estimator that CONFIG["selection"]["metric"] selects on: (column tag, name of the estimator)."""
    metric = CONFIG["selection"].get("metric", "median")
    if metric not in ("median", "mean", "max"):
        raise ValueError(f"CONFIG['selection']['metric'] must be 'median', 'mean' or 'max', not {metric!r}")
    reference = CONFIG["reference_metric"]
    if (metric == "max") != (reference == "max"):
        raise ValueError(f"CONFIG['selection']['metric'] = {metric!r} reads columns that were not scored against the reader "
                         f"statistic CONFIG['reference_metric'] = {reference!r}: the SUVmax goes with 'max', the SUVmean and "
                         "the SUVmedian with 'mean'")
    return {"median": ("Median", "SUVmedian"), "mean": ("Mean", "SUVmean"), "max": ("Max", "SUVmax")}[metric]


def plot_mae(summary: pd.DataFrame, best_row, organ_name: str, path: str) -> None:
    """Mean absolute error of the selected estimator over the target fraction, one line per setting."""
    tag, estimator = selection_columns()
    figure, axis = plt.subplots(figsize=(8, 5))
    if "HU_Cutoff" in summary.columns:
        cutoffs = summary["HU_Cutoff"].where(summary["HU_Cutoff"].notna(), None)
        lines = [(f"HU cutoff {cutoff:g}" if cutoff is not None else "no de-masking",
                  summary[cutoffs == cutoff] if cutoff is not None else summary[summary["HU_Cutoff"].isna()])
                 for cutoff in dict.fromkeys(cutoffs)]
    else:
        lines = [("all cases", summary)]
    for label, part in lines:
        part = part.sort_values("Alpha")
        axis.errorbar(part["Alpha"], part[f"MAE_{tag}_Mean"], yerr=part[f"MAE_{tag}_SD"], marker="o",
                      markersize=3, capsize=2, linewidth=1, label=label)
    if best_row is not None:
        axis.scatter([best_row["Alpha"]], [best_row[f"MAE_{tag}_Mean"]], s=160, facecolors="none",
                     edgecolors="black", linewidths=1.5, label="selected", zorder=5)
    axis.set_xlabel("target fraction alpha")
    axis.set_ylabel(f"MAE of the {estimator} against the reader (mean and SD over the folds)")
    axis.set_title(f"{organ_name}: cross-validated error over the target fraction")
    axis.invert_xaxis()
    axis.grid(alpha=0.3)
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=CONFIG["plot_dpi"])
    plt.close(figure)


# ============================================================
# MAIN
# ============================================================


def run_organ(organ, target_fractions, cache_dir) -> None:
    started = time.time()
    output_dir = os.path.join(_under_root(CONFIG["output_dir"]), organ.name)
    os.makedirs(output_dir, exist_ok=True)

    reference_path = CONFIG["reference_csv"]
    if not os.path.isabs(reference_path):
        reference_path = os.path.join(_HERE, reference_path)
    reference = read_reference(reference_path, CONFIG["reference_dataset"], organ.reference_region,
                               CONFIG["reference_metric"])
    log(f"=== {organ.name}: {len(reference)} reader values from {os.path.basename(reference_path)} ===")

    data = gridsearch.prepare_data(
        _under_root(CONFIG["conversions"]), _under_root(CONFIG["cases"]), reference,
        needs_ct=organ.needs_ct, only_cases=CONFIG["only_cases"],
    )
    folds = gridsearch.split_data(data)
    settings = settings_of(organ)

    if CONFIG["workers"] > 1:
        fill_interim_results(data, organ, settings, cache_dir)

    # After fill_interim_results the interim results are fresh; recomputing them again would waste the run.
    single_df, summary_df = gridsearch.cross_validate_relative(
        data, folds, target_fractions, organ, settings, cache_dir=cache_dir,
        recompute=CONFIG["recompute"] and CONFIG["workers"] <= 1,
    )

    # Only the columns that were scored against the reference of this run are written (see keep_reference_columns).
    single_df = gridsearch.keep_reference_columns(single_df, CONFIG["reference_metric"])
    summary_df = gridsearch.keep_reference_columns(summary_df, CONFIG["reference_metric"])
    single_df.to_excel(os.path.join(output_dir, "single_fold_results.xlsx"), index=False)
    summary_df.to_excel(os.path.join(output_dir, "summary_results_with_SD.xlsx"), index=False)

    # The whole grid with the steps of the rule marked: band, filter, considered, selected.
    gridsearch.annotate_selection(summary_df, **CONFIG["selection"]).to_excel(
        os.path.join(output_dir, "full_grid_table.xlsx"), index=False)

    try:
        best_row, candidate_df = gridsearch.select_best_alpha(summary_df, **CONFIG["selection"])
    except RuntimeError as error:
        # No row of the tolerance band passes the plausibility filter: nothing is chosen. The grid table and the
        # plot are written without a selected row, and the two selection files are not written.
        best_row = None
        log(f"NO CONFIGURATION SELECTED: {error}")
    else:
        best_path = os.path.join(output_dir, "best_hyperparameter_selection.xlsx")
        candidates_path = os.path.join(output_dir, "hyperparameter_selection_candidates.xlsx")
        pd.DataFrame([best_row]).to_excel(best_path, index=False)
        candidate_df.to_excel(candidates_path, index=False)

        setting_text = f" | HU cutoff = {best_row['HU_Cutoff']}" if "HU_Cutoff" in best_row else ""
        tag = selection_columns()[0]
        log(f"BEST ALPHA SELECTED = {best_row['Alpha']}{setting_text} | "
            f"MAE_{tag} = {best_row[f'MAE_{tag}_Mean']:.4f} ± {best_row[f'MAE_{tag}_SD']:.4f}")
    if CONFIG["write_plots"]:
        plot_mae(summary_df, best_row, organ.name, os.path.join(output_dir, f"{organ.name}_mae_over_alpha.png"))
    log(f"{organ.name} done in {time.time() - started:.0f} s, written to {output_dir}")


def main() -> int:
    if CONFIG["workers"] > 1 and not CONFIG["cache_per_case"]:
        raise ValueError("workers > 1 hand their results over through the interim results: set cache_per_case")
    selection_columns()          # a wrong metric stops here, not after the cross-validation
    target_fractions = CONFIG["target_fractions"]
    target_fractions = (np.arange(**target_fractions) if isinstance(target_fractions, dict)
                        else np.array(target_fractions, dtype=float))
    cache_dir = os.path.join(_under_root(CONFIG["output_dir"]), "cache") if CONFIG["cache_per_case"] else None
    for name in CONFIG["organs"]:
        run_organ(gridsearch.ORGANS[name], target_fractions, cache_dir)
    log("DONE.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
