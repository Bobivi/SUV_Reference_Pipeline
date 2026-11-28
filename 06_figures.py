"""
06_figures.py — the figures that are drawn from tables
=======================================================

Draws every figure of manuscript and supplement that needs only the shipped tables: no
image data, no patient data. What needs image data is not drawn here: Fig. 2 (the
post-processing of the aortic mask) and Fig. 3 (the post-processing of the L3 mask), which
show CT slices of one case, and the slice images through the aorta.

The input is the tables in CONFIG["input_dir"] (results/figures_input/ of the
repository); what each holds is listed in INPUT_TABLES, and the driver does not start
if a table or a column is missing.

  * Bland-Altman and scatter plots, pipeline against the physician's reference (Fig. 4,
    Suppl. Fig. 1-9). The limits of agreement are mean +- 1.96 SD of (reference - pipeline),
    with the sample SD (aggregation.SPREAD_DDOF). The axis ranges are chosen so that every
    measured point is visible.
  * The comparison of the three estimators with each other (E1) and the quantile-quantile
    plots of its test selection (Q1).
  * The interpolation comparison: pipeline (PET interpolated onto the CT grid) against
    the conventional measurement (PET on its original grid), Bland-Altman per figure (I1),
    and the effect of interpolation and post-processing on the mean absolute error (I2).
  * The sensitivity analysis of the aortic erosion: the setting of the pipeline (tau = 0.20)
    against the one recommended for SUVmax (tau = 0.10). It is a sensitivity analysis, not
    the basis of a decision; the captions say so.
  * The grid search (selection space and selection rule per run, tau against three targets,
    SUVmax sensitivity of the three organs), the hotspot voxels and the geometry of the
    aortic mask.

Suppl. Fig. 10 and 11 are not drawn by this driver: they need a clinical assignment per
case, which is not shipped for reasons of data protection.

The number of a figure is a setting (CONFIG["numbering"]); the file name carries the
number and a name that says what is shown. Every run writes figure_list.csv
(file, number, content, input tables), captions.md and the legend values of the
Bland-Altman figures (bland_altman_legend_values.csv).

No command line arguments. CONFIG block below, start with F5.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

# ============================================================
# CONFIG
# ============================================================

CONFIG = {
    # The input tables (relative to this file).
    "input_dir": "results/figures_input",
    # Where the figures go (relative to this file).
    "output_dir": "figures_output",
    # The parameter file: tau of the pipeline for the sensitivity analysis.
    "parameter_file": "config/final_parameters.yaml",

    # Number per figure. Change it here when the assignment changes.
    "numbering": {
        "scatter_main": "Fig4",
        "ba_aorta": "SupplFig01", "ba_l3": "SupplFig03", "ba_liver": "SupplFig05",
        "scatter_aorta": "SupplFig02", "scatter_l3": "SupplFig04", "scatter_liver": "SupplFig06",
        "max_aorta": "SupplFig07", "max_l3": "SupplFig08", "max_liver": "SupplFig09",
        "grid_space": "P1", "grid_rule": "P2", "tau_three_targets": "P7", "suvmax_sensitivity": "P8",
        "tau_ba_suvmax": "B1", "tau_ba_suvmedian": "B2", "tau_ba_suvmean": "B3", "tau_shift": "B4",
        "tau_sign_test": "B5", "hotspot_ct": "D1", "hotspot_neighbour": "D2",
        "geometry_distance": "A1", "geometry_neighbour": "A2", "geometry_mask": "A3",
        "estimator_tests": "E1", "estimator_qq": "Q1",
        "interpolation_ba": "I1", "interpolation_effects": "I2",
        "suvmax_tau": "SupplFig12", "interpolation_kernels": "I3",
    },

    # Threshold of the normality check for the test selection of the estimator comparison, as in 04_aggregate.py.
    "alpha_normality": 0.05,

    "dpi": 300,
    "format": "png",
}

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "src"))


def _path(key: str) -> str:
    value = CONFIG[key]
    return value if os.path.isabs(value) else os.path.join(_HERE, value)


import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402
from scipy import stats                                   # noqa: E402

import aggregation as ag                                  # noqa: E402

# ============================================================
# INPUT
# ============================================================

CASEWISE_COLUMNS = ["dataset", "case", "region", "mean", "median", "max", "percentile_99_5", "volume_ml",
                    "reference_mean", "reference_max"]
GRID_COMMON = ["Alpha", "Within tolerance band", "Passes plausibility filter", "Selected"]

# The grid tables: key -> (file, organ, target)
GRIDS = {
    "aorta_suvmedian": ("grid_aorta_suvmedian.csv", "Aorta", "Median"),
    "aorta_suvmean": ("grid_aorta_suvmean.csv", "Aorta", "Mean"),
    "l3_suvmedian": ("grid_l3_suvmedian.csv", "L3", "Median"),
    "liver_suvmedian": ("grid_liver_suvmedian.csv", "Liver", "Median"),
    "aorta_suvmax": ("grid_aorta_suvmax.csv", "Aorta", "Max"),
    "l3_suvmax": ("grid_l3_suvmax.csv", "L3", "Max"),
    "liver_suvmax": ("grid_liver_suvmax.csv", "Liver", "Max"),
}

GEOMETRY_COLUMNS = ["dataset", "case", "tau", "volume_ml", "mean", "median", "max", "crop_len_mm", "eff_radius_mm",
                    "r2_min_mm", "r3_min_mm", "hot_min_dist_mm", "hot_suv"]
HOTSPOT_VOXEL_COLUMNS = ["dataset", "case", "rank", "hu", "distance_to_vessel_wall_mm", "verdict"]
HOTSPOT_SUMMARY_COLUMNS = ["dataset", "case", "verdict_hottest", "nearest_hot_suv", "nearest_hot_distance_mm"]
# A: pipeline (PET onto the CT grid, cubic B-spline); B: conventional (PET on its original grid, mask onto the PET
# grid by nearest neighbour)
INTERPOLATION_COLUMNS = ["dataset", "case", "region",
                         *[f"{c}_{m}" for c in ("A", "B") for m in ("mean", "median", "max", "volume_ml")]]
# A with a trilinear and a nearest-neighbour instead of the cubic B-spline kernel (PET onto the CT grid, mask on the
# CT grid): the SUVmax under the trilinear kernel, SUVmean and SUVmedian under both
INTERPOLATION_KERNEL_COLUMNS = ["dataset", "case", "region", "A_linear_max", "A_linear_mean", "A_linear_median",
                                "A_nearest_mean", "A_nearest_median"]
# SUVmax and volume of the measured mask per case over the erosion target tau (1.0 ... 0.1 of the grid, 0.0 examined
# post hoc, "pipeline" = the setting of the pipeline), with the reader's SUVmax; post-processed masks
SUVMAX_TAU_COLUMNS = ["dataset", "case", "organ", "tau", "volume_ml", "suvmax", "reader_suvmax"]

# file -> required columns
INPUT_TABLES: Dict[str, List[str]] = {
    "casewise_revision.csv": CASEWISE_COLUMNS,
    **{name: GRID_COMMON for name, _, _ in GRIDS.values()},
    "aorta_geometry_per_case.csv": GEOMETRY_COLUMNS,
    "hotspot_voxels.csv": HOTSPOT_VOXEL_COLUMNS,
    "hotspot_summary.csv": HOTSPOT_SUMMARY_COLUMNS,
    "interpolation_per_case.csv": INTERPOLATION_COLUMNS,
    "interpolation_kernels_per_case.csv": INTERPOLATION_KERNEL_COLUMNS,
    "suvmax_tau_per_case.csv": SUVMAX_TAU_COLUMNS,
}

COHORTS = (("training", "development cohort"), ("test", "test cohort"))
ROLE = {"training": "basis of every decision", "test": "reported only, decides nothing"}

# organ -> (label, raw region, post-processed region)
ORGANS = {
    "aorta": ("Aorta", "aorta", "aorta_postprocessed_heart_height"),
    "l3": ("L3", "vertebrae_L3", "l3 no cortical bone"),
    "liver": ("Liver", "liver", "liver_postprocessed"),
}
AORTA_PP = "aorta_postprocessed_heart_height"

# The axis ranges of the panels; widened where the data require it.
RANGES = {
    ("aorta", "central"): ([0.8, 2.4], [-1.5, 1.1]),
    ("liver", "central"): ([1.1, 4.4], [-1.0, 2.3]),
    ("l3", "central"): ([0.5, 4.5], [-0.5, 2.7]),
    ("aorta", "max"): (None, [-31.0, 10.0]),
    ("liver", "max"): (None, [-30.0, 5.0]),
    ("l3", "max"): (None, [-7.5, 4.0]),
}

# The label of the case-wise table (casewise_revision.csv) and of the file names of the figures drawn from it.
MODE = "revision"

TAU_RECOMMENDED_FOR_SUVMAX = 0.10
COLOR_TAU = {"pipeline": "#B4453C", "recommended": "#2E6E4E"}
VERDICTS = {"blood_pool": ("#4878A8", "blood pool (no cause found)"),
            "spill_in_labelled": ("#C58B2A", "labelled neighbour within 3 voxels"),
            "spill_in_unlabelled": ("#B4453C", "hot neighbour without label"),
            "calcification": ("#7A3E9D", "calcification (>= 130 HU)"),
            "vessel_wall": ("#2E6E4E", "vessel wall (<= 3 mm)")}


def read_inputs(input_dir: str) -> Dict[str, pd.DataFrame]:
    tables = {}
    for name, columns in INPUT_TABLES.items():
        path = os.path.join(input_dir, name)
        if not os.path.isfile(path):
            raise SystemExit(f"ABORT: input table missing: {path}")
        frame = pd.read_csv(path, dtype={"case": str}, float_precision="round_trip")
        missing = [c for c in columns if c not in frame.columns]
        if missing:
            raise SystemExit(f"ABORT: {name} lacks the columns {missing}")
        tables[name] = frame
    return tables


def pipeline_tau() -> float:
    import yaml

    with open(_path("parameter_file"), "r", encoding="utf-8") as handle:
        return float(yaml.safe_load(handle)["postprocessing"]["aorta"]["tau"])


def tau_table(tables: Dict[str, pd.DataFrame], tau: float) -> pd.DataFrame:
    """Per case the aorta at the setting of the pipeline and at tau = 0.10, with the reference.

    Cross-check: the values at the setting of the pipeline must be those of stage 3 (the case-wise table,
    region aorta_postprocessed_heart_height). Otherwise the geometry table belongs to a different
    state, and the figure would show two runs as one.
    """
    geometry = tables["aorta_geometry_per_case.csv"].copy()
    geometry["tau"] = geometry["tau"].round(2)
    taus = sorted(geometry["tau"].unique())
    if taus != sorted({round(tau, 2), TAU_RECOMMENDED_FOR_SUVMAX}):
        raise SystemExit(f"ABORT: the geometry table carries tau {taus}, expected {tau} and "
                         f"{TAU_RECOMMENDED_FOR_SUVMAX}")
    pipeline = geometry[geometry["tau"] == round(tau, 2)].set_index(["dataset", "case"])
    recommended = geometry[geometry["tau"] == TAU_RECOMMENDED_FOR_SUVMAX].set_index(["dataset", "case"])
    casewise = tables["casewise_revision.csv"]
    stage3 = casewise[casewise["region"] == AORTA_PP].set_index(["dataset", "case"])
    if not pipeline.index.sort_values().equals(stage3.index.sort_values()):
        raise SystemExit("ABORT: the geometry table and stage 3 do not have the same cases")
    # Threshold 1e-7: the two tables were written separately as CSV, the rounding stays below 5e-9;
    # a different state (another tau) deviates by 1e-3 and more in the cases concerned.
    for column in ("mean", "median", "max"):
        worst = float((pipeline[column] - stage3.loc[pipeline.index, column]).abs().max())
        if worst > 1e-7:
            raise SystemExit(f"ABORT: the geometry table at tau = {tau} and stage 3 (revision) differ in "
                             f"{column} by up to {worst:.3g}: different states")
    wide = pd.DataFrame({
        **{f"{c}_pipeline": pipeline[c] for c in ("mean", "median", "max")},
        **{f"{c}_recommended": recommended.loc[pipeline.index, c] for c in ("mean", "median", "max")},
        "reference_mean": stage3.loc[pipeline.index, "reference_mean"],
        "reference_max": stage3.loc[pipeline.index, "reference_max"],
    })
    return wide.reset_index()


# ============================================================
# DRAWING HELPERS
# ============================================================


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _widen(limits, values, margin=0.05):
    """The range of the panel, widened so that no point falls outside."""
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    if limits is None:
        span = high - low or 1.0
        return [low - margin * span, high + margin * span]
    span = limits[1] - limits[0]
    return [min(limits[0], low - margin * span), max(limits[1], high + margin * span)]


def _values(frame: pd.DataFrame, cohort: str, region: str, estimator: str, mode: str):
    """Pipeline and reference of a region, one value per case, sorted by case."""
    rows = frame[(frame["dataset"] == cohort) & (frame["region"] == region)].sort_values("case")
    pipeline = ag.pipeline_values(rows, estimator)
    reference = rows["reference_max" if estimator == "max" else "reference_mean"].to_numpy(dtype=float)
    return pipeline, reference, rows["case"].to_numpy()


def free_legends(figure) -> List[str]:
    """A legend that covers a measured point moves to a free corner; top left stays the default.

    Applies to the axes whose panel has stored its points in ``_measured_points``. Returns, per moved legend, the
    title of the panel and the new corner.
    """
    moved = []
    figure.canvas.draw()
    for axis in figure.axes:
        points, legend = getattr(axis, "_measured_points", None), axis.get_legend()
        if points is None or legend is None:
            continue
        xy = axis.transData.transform(np.column_stack(points))
        margin = 4.0  # pixels: half the marker diameter
        for loc in ("upper left", "lower right", "upper right", "lower left", "best"):
            if loc != "upper left":
                legend.set_loc(loc)
                figure.canvas.draw()
            box = legend.get_window_extent()
            hidden = ((xy[:, 0] >= box.x0 - margin) & (xy[:, 0] <= box.x1 + margin)
                      & (xy[:, 1] >= box.y0 - margin) & (xy[:, 1] <= box.y1 + margin))
            if not hidden.any():
                break
        if loc != "upper left":
            moved.append(f"{axis.get_title() or axis.get_ylabel()} -> {loc}")
    return moved


def _save(figure, key: str, name: str, written: List[dict], what: str, inputs: List[str]) -> None:
    number = CONFIG["numbering"][key]
    file_name = f"{number}_{name}.{CONFIG['format']}"
    for text in free_legends(figure):
        print(f"    legend moved, it covered a data point: {text.replace(chr(10), ' ')}", flush=True)
    figure.savefig(os.path.join(_path("output_dir"), file_name), dpi=CONFIG["dpi"], bbox_inches="tight")
    _plt().close(figure)
    written.append({"file": file_name, "number": number, "what": what, "inputs": "; ".join(inputs)})
    print(f"  {file_name}", flush=True)


def _tau(value: float) -> str:
    return f"τ = {value:.2f}"


# ============================================================
# AGREEMENT WITH THE REFERENCE (Fig. 4, Suppl. Fig. 1-9)
# ============================================================

_ESTIMATOR_WORD = {"mean": "Mean", "median": "Median", "max": "Max"}

# The layout of the printed figures: panel size, points in pure blue, font sizes.
PANEL_SIZE = (7.5, 5.0)
PRINTED = {"ba_points": 50, "scatter_points": 30, "regression": "#d62728", "legend": 14, "title": 13, "label": 14,
           "ticks": 13, "section": 22}
# Subheadings of the printed figures per cohort, in this order from top to bottom.
SECTIONS = (("training", "Training-/Validationset"), ("test", "Testset"))


def _printed_number(value: float) -> str:
    """A number of the Bland-Altman legend as printed: rounded to two decimals, not padded ("0.3"), never "-0.0"."""
    return str(float(np.round(value, 2)) + 0.0)


def _panel_title(short: str, estimator_word: str, processed_word: str = "Post-processed") -> str:
    word = "Original" if short == "o" else processed_word
    return f"($c$: Conventional positioning,\n${short}$: {word} Pipeline {estimator_word})"


def _style(axis) -> None:
    axis.grid(True)
    axis.tick_params(labelsize=PRINTED["ticks"])


def printed_layout():
    """4 x 2 as printed: per cohort two rows under its subheading, no overall title.

    Returns the figure and, per cohort, a 2 x 2 array of axes.
    """
    plt = _plt()
    figure = plt.figure(figsize=(2 * PANEL_SIZE[0], 4 * PANEL_SIZE[1] + 1.6), layout="constrained")
    blocks = figure.subfigures(len(SECTIONS), 1, hspace=0.03)
    axes = {}
    for block, (cohort, header) in zip(blocks, SECTIONS):
        block.suptitle(header, fontsize=PRINTED["section"])
        axes[cohort] = block.subplots(2, 2)
    return figure, axes


def bland_altman_panel(axis, pipeline, reference, ddof, label, short, estimator_word, ranges,
                       marks: Optional[Dict[tuple, np.ndarray]] = None, title: bool = True,
                       legend_loc: str = "upper left", processed_word: str = "Post-processed") -> dict:
    """A Bland-Altman panel in the layout of the figures of the article (legend texts as printed).

    The highlighted cases (``marks``, in the order of the dict) stand in the legend before the mean difference and the
    limits of agreement, as in Suppl. Fig. 10 and 11.
    """
    result = ag.bland_altman(reference, pipeline, ddof)
    mean = (reference + pipeline) / 2.0
    difference = reference - pipeline
    axis.scatter(mean, difference, c="b", s=PRINTED["ba_points"], zorder=2)
    for (name, color), mask in (marks or {}).items():
        if mask.any():
            axis.scatter(mean[mask], difference[mask], c=color, s=PRINTED["ba_points"], zorder=3, label=name)
    axis.axhline(result["bias"], color="r", linestyle="--",
                 label=f"Mean Difference: {_printed_number(result['bias'])}")
    axis.axhline(result["loa_upper"], color="g", linestyle="--",
                 label=f"Limits of Agreement: +/- {_printed_number(result['half_width'])}")
    axis.axhline(result["loa_lower"], color="g", linestyle="--")
    x_range, y_range = ranges
    axis.set_xlim(_widen(x_range, mean))
    axis.set_ylim(_widen(y_range, np.concatenate([difference, [result["loa_lower"], result["loa_upper"]]])))
    axis.set_xlabel(f"½ ({label}$_c$ + {label}$_{{{short}}}$)", fontsize=PRINTED["label"])
    axis.set_ylabel(f"{label}$_c$ - {label}$_{{{short}}}$", fontsize=PRINTED["label"])
    if title:
        axis.set_title(_panel_title(short, estimator_word, processed_word), fontsize=PRINTED["title"])
    axis.legend(fontsize=PRINTED["legend"], loc=legend_loc)
    axis._measured_points = (mean, difference)
    _style(axis)
    return result


def scatter_panel(axis, pipeline, reference, label, short, estimator_word, title: bool = True) -> dict:
    """Pipeline against reference as printed: identity line, MAE and correlation, regression line.

    Axes from 10 % below the smallest to 10 % above the largest value of both axes: no point falls outside.
    """
    slope, intercept, correlation, _, _ = stats.linregress(reference, pipeline)
    mae = float(np.mean(np.abs(pipeline - reference)))
    low = float(min(reference.min(), pipeline.min()))
    high = float(max(reference.max(), pipeline.max()))
    axis.plot([low, high], [low, high], linestyle="--", color="k", label="Identity Line")
    axis.scatter(reference, pipeline, c="b", s=PRINTED["scatter_points"], zorder=2,
                 label=f"MAE={mae:.2f}\nCorrelation={correlation:.2f}")
    line = np.linspace(low - 0.05 * abs(low), high, 200)
    axis.plot(line, slope * line + intercept, color=PRINTED["regression"],
              label=f"Linear Regression\ny={slope:.2f}x{intercept:+.2f}")
    limits = (low - 0.1 * abs(low), high + 0.1 * abs(high))
    axis.set_xlim(limits)
    axis.set_ylim(limits)
    axis.set_xlabel(f"{label}$_c$", fontsize=PRINTED["label"])
    axis.set_ylabel(f"{label}$_{{{short}}}$", fontsize=PRINTED["label"])
    if title:
        axis.set_title(_panel_title(short, estimator_word), fontsize=PRINTED["title"])
    axis.legend(fontsize=PRINTED["legend"], loc="upper left")
    axis._measured_points = (reference, pipeline)
    _style(axis)
    return {"n": int(len(reference)), "mae": mae, "correlation": float(correlation), "slope": float(slope),
            "intercept": float(intercept)}


def _position(short: str, column: int):
    """Row and column in the 2 x 2 array of a cohort: post-processed on top, original mask below."""
    return (0 if short == "pp" else 1), column


def figures_bland_altman(frame, mode, written, legend) -> None:
    """Suppl. Fig. 1, 3, 5: SUVmean and SUVmedian, per cohort post-processed on top, original mask below."""
    ddof = ag.SPREAD_DDOF
    for organ, (label, plain, processed) in ORGANS.items():
        figure, axes = printed_layout()
        for cohort, _ in SECTIONS:
            for column, estimator in enumerate(("mean", "median")):
                for region, short in ((plain, "o"), (processed, "pp")):
                    pipeline, reference, _ = _values(frame, cohort, region, estimator, mode)
                    row, col = _position(short, column)
                    result = bland_altman_panel(axes[cohort][row][col], pipeline, reference, ddof, label, short,
                                                _ESTIMATOR_WORD[estimator], RANGES[(organ, "central")])
                    legend.append({"mode": mode, "figure": CONFIG["numbering"][f"ba_{organ}"], "cohort": cohort,
                                   "region": region, "estimator": f"SUV{estimator}", **result})
        _save(figure, f"ba_{organ}", f"bland_altman_{organ}_mean_median_{mode}", written,
              f"{label}, Bland-Altman, SUVmean and SUVmedian, post-processed and original mask, "
              f"Training-/Validationset above, Testset below, mode {mode}", [f"casewise_{mode}.csv"])


def figures_scatter(frame, mode, written, scatter_legend) -> None:
    """Suppl. Fig. 2, 4, 6: the scatter plots of Suppl. Fig. 1, 3, 5, in the same layout."""
    for organ, (label, plain, processed) in ORGANS.items():
        figure, axes = printed_layout()
        for cohort, _ in SECTIONS:
            for column, estimator in enumerate(("mean", "median")):
                for region, short in ((plain, "o"), (processed, "pp")):
                    pipeline, reference, _ = _values(frame, cohort, region, estimator, mode)
                    row, col = _position(short, column)
                    values = scatter_panel(axes[cohort][row][col], pipeline, reference, label, short,
                                           _ESTIMATOR_WORD[estimator])
                    scatter_legend.append({"mode": mode, "figure": CONFIG["numbering"][f"scatter_{organ}"],
                                           "cohort": cohort, "region": region, "estimator": f"SUV{estimator}",
                                           **values})
        _save(figure, f"scatter_{organ}", f"scatter_{organ}_mean_median_{mode}", written,
              f"{label}, scatter plots, SUVmean and SUVmedian, post-processed and original mask, "
              f"Training-/Validationset above, Testset below, mode {mode}", [f"casewise_{mode}.csv"])


def figures_suvmax(frame, mode, written, legend, scatter_legend) -> None:
    """Suppl. Fig. 7, 8, 9: SUVmax, per row Bland-Altman on the left, scatter plot on the right; post-processed on top.

    In Suppl. Fig. 8 and 9 the title of the post-processed Bland-Altman panels has "Pipeline max" in lower case, as printed.
    """
    ddof = ag.SPREAD_DDOF
    for organ, (label, plain, processed) in ORGANS.items():
        figure, axes = printed_layout()
        for cohort, _ in SECTIONS:
            for region, short in ((plain, "o"), (processed, "pp")):
                pipeline, reference, _ = _values(frame, cohort, region, "max", mode)
                row, _ = _position(short, 0)
                word = "max" if (short == "pp" and organ in ("l3", "liver")) else "Max"
                result = bland_altman_panel(axes[cohort][row][0], pipeline, reference, ddof, label, short, word,
                                            RANGES[(organ, "max")])
                legend.append({"mode": mode, "figure": CONFIG["numbering"][f"max_{organ}"], "cohort": cohort,
                               "region": region, "estimator": "SUVmax", **result})
                values = scatter_panel(axes[cohort][row][1], pipeline, reference, label, short, "Max")
                scatter_legend.append({"mode": mode, "figure": CONFIG["numbering"][f"max_{organ}"], "cohort": cohort,
                                       "region": region, "estimator": "SUVmax", **values})
        _save(figure, f"max_{organ}", f"suvmax_{organ}_bland_altman_scatter_{mode}", written,
              f"{label}, SUVmax, Bland-Altman (left) and scatter plot (right), post-processed and original mask, "
              f"Training-/Validationset above, Testset below, mode {mode}", [f"casewise_{mode}.csv"])


def fig4_values(frame, mode) -> List[dict]:
    """The legend values of Fig. 4 per region: test cohort, SUVmedian, post-processed mask, against the reader mean.

    MAE = mean of |pp - c|, Pearson correlation, regression of pp on c, and the Bland-Altman values (c - pp) with the
    spread convention. Kept apart from the drawing, so that the test can hold the values against the printed ones.
    """
    values = []
    for organ, (label, _, processed) in ORGANS.items():
        pipeline, reference, cases = _values(frame, "test", processed, "median", mode)
        slope, intercept, correlation, _, _ = stats.linregress(reference, pipeline)
        values.append({"organ": organ, "label": label, "region": processed, "n": len(cases),
                       "mae": float(np.mean(np.abs(pipeline - reference))), "correlation": float(correlation),
                       "slope": float(slope), "intercept": float(intercept),
                       **ag.bland_altman(reference, pipeline, ag.SPREAD_DDOF),
                       "_pipeline": pipeline, "_reference": reference, "_cases": cases})
    return values


def figure_scatter_main(frame, mode, written, legend) -> None:
    """Fig. 4: test cohort, SUVmedian, post-processed; per region the scatter plot on the left, Bland-Altman on the right.

    Layout after the caption of the manuscript and the printed figure: rows aorta, L3, liver; on the left
    "Identity Line" (black, dashed), MAE and correlation, regression line (light red); on the right c - pp with mean
    difference and limits of agreement. No panel titles, overall title as printed.
    """
    plt = _plt()
    ddof = ag.SPREAD_DDOF
    figure, axes = plt.subplots(3, 2, figsize=(2 * PANEL_SIZE[0], 3 * PANEL_SIZE[1] + 0.8))
    for row, value in enumerate(fig4_values(frame, mode)):
        label, pipeline, reference = value["label"], value["_pipeline"], value["_reference"]
        scatter_panel(axes[row][0], pipeline, reference, label, "pp", "Median", title=False)
        result = bland_altman_panel(axes[row][1], pipeline, reference, ddof, label, "pp", "Median",
                                    RANGES[(value["organ"], "central")], title=False)
        legend.append({"mode": mode, "figure": CONFIG["numbering"]["scatter_main"], "cohort": "test",
                       "region": value["region"], "estimator": "SUVmedian", **result})
    figure.suptitle("($c$: Conventional positioning, $pp$: Post-processed Pipeline Median)", fontsize=18)
    figure.tight_layout()
    _save(figure, "scatter_main", f"scatter_bland_altman_test_suvmedian_{mode}", written,
          f"test cohort, post-processed SUVmedian against the reading: scatter plot (left) and Bland-Altman plot (right) "
          f"for aorta, L3 and liver, mode {mode}", [f"casewise_{mode}.csv"])


# ============================================================
# GRID SEARCH (P1, P2, P7, P8)
# ============================================================


def _grid_label(row) -> str:
    text = f"τ {row['Alpha']:.2f}"
    if "HU_Cutoff" in row.index:
        text += ", no de-masking" if pd.isna(row["HU_Cutoff"]) else f", {row['HU_Cutoff']:g} HU"
    return text


def _yes(series) -> np.ndarray:
    return series.astype(str).str.lower().eq("yes").to_numpy()


def figure_grid_space(table, key, organ, tag, written) -> None:
    """P1: the selection space, MAE over tau, one curve per de-masking threshold."""
    plt = _plt()
    mae = f"MAE_{tag}_Mean"
    figure, axis = plt.subplots(figsize=(9, 5.5))
    minimum = float(table[mae].min())
    axis.axhspan(minimum, minimum + 0.01, color="#C58B2A", alpha=0.18, label="tolerance band (minimum + 0.01)")
    groups = table.groupby("HU_Cutoff", dropna=False) if "HU_Cutoff" in table else [("all", table)]
    for hu, part in groups:
        part = part.sort_values("Alpha")
        name = "all cases" if hu == "all" else ("no de-masking" if pd.isna(hu) else f"{hu:g} HU")
        line, = axis.plot(part["Alpha"], part[mae], linewidth=0.9, alpha=0.8, label=name)
        passed = _yes(part["Passes plausibility filter"])
        axis.scatter(part["Alpha"][passed], part[mae][passed], s=22, color=line.get_color())
        axis.scatter(part["Alpha"][~passed], part[mae][~passed], s=22, facecolors="none",
                     edgecolors=line.get_color())
    selected = table[_yes(table["Selected"])]
    if len(selected):
        row = selected.iloc[0]
        axis.scatter([row["Alpha"]], [row[mae]], s=200, facecolors="none", edgecolors="black", linewidths=1.6,
                     label=f"selected: {_grid_label(row)}")
    else:
        axis.plot([], [], " ", label="no row selected: no row in the band passes the regression filter")
    axis.invert_xaxis()
    axis.set_xlabel("relative volume fraction τ")
    axis.set_ylabel(f"MAE of the SUV{tag.lower()} against the reader (mean over the five blocks)")
    axis.set_title(f"{organ}, target SUV{tag.lower()}: selection space ({len(table)} rows; "
                   "open: regression filter not passed)", fontsize=9)
    axis.grid(alpha=0.3)
    axis.legend(fontsize=6.5, ncol=2)
    _save(figure, "grid_space", f"grid_selection_space_{key}", written,
          f"grid search, {organ}, target SUV{tag.lower()}: MAE over τ, tolerance band and the selected row",
          [GRIDS[key][0]])


def figure_grid_rule(table, key, organ, tag, written) -> None:
    """P2: the selection rule in three steps."""
    plt = _plt()
    mae, sd = f"MAE_{tag}_Mean", f"MAE_{tag}_SD"
    slope, intercept = f"Slope_{tag}", f"Intercept_{tag}"
    band = _yes(table["Within tolerance band"])
    plausible = _yes(table["Passes plausibility filter"])
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    ordered = table.assign(_band=band).sort_values(mae).reset_index(drop=True)
    minimum = float(table[mae].min())
    axes[0].scatter(ordered.index[~ordered["_band"]], ordered[mae][~ordered["_band"]], s=14, color="#9AA0A6",
                    label="outside the band")
    axes[0].scatter(ordered.index[ordered["_band"]], ordered[mae][ordered["_band"]], s=18, color="#C58B2A",
                    label=f"in the band ({int(band.sum())})")
    axes[0].axhline(minimum + 0.01, color="#C58B2A", linestyle="--", linewidth=1)
    axes[0].set_xlabel("rows, sorted by the error")
    axes[0].set_ylabel(f"MAE {tag}")
    axes[0].set_title("1  tolerance band around the minimum", fontsize=9)
    axes[0].legend(fontsize=7)
    axis = axes[1]
    axis.add_patch(_plt().Rectangle((0.8, -0.25), 0.4, 0.5, fill=False, edgecolor="#2E6E4E", linestyle="--"))
    axis.scatter(table[slope][~band], table[intercept][~band], s=10, color="#D0D3D6", label="outside the band")
    axis.scatter(table[slope][band & ~plausible], table[intercept][band & ~plausible], s=18, color="#B4453C",
                 label=f"in the band, filter not passed ({int((band & ~plausible).sum())})")
    axis.scatter(table[slope][band & plausible], table[intercept][band & plausible], s=18, color="#2E6E4E",
                 label=f"in the band, filter passed ({int((band & plausible).sum())})")
    axis.set_xlabel(f"slope ({tag})")
    axis.set_ylabel(f"intercept ({tag})")
    axis.set_title("2  regression filter (slope 0.8 to 1.2, |intercept| <= 0.25)", fontsize=9)
    axis.legend(fontsize=7)
    kept = table[band & plausible].sort_values([sd, mae])
    axis = axes[2]
    if len(kept):
        labels = [_grid_label(row) for _, row in kept.iterrows()]
        colors = ["#B4453C"] + ["#4878A8"] * (len(kept) - 1)
        axis.barh(range(len(kept)), kept[sd], color=colors)
        for i, (_, row) in enumerate(kept.iterrows()):
            axis.text(row[sd], i, f"  SD {row[sd]:.4f}, MAE {row[mae]:.4f}", va="center", fontsize=7)
        axis.set_yticks(range(len(kept)))
        axis.set_yticklabels(labels, fontsize=7)
        axis.invert_yaxis()
        axis.set_xlim(0, float(kept[sd].max()) * 1.45)
    else:
        axis.text(0.5, 0.5, "no candidate: every row in the band fails\nthe regression filter",
                  transform=axis.transAxes, ha="center", va="center")
    axis.set_xlabel("standard deviation over the five blocks (ascending)")
    axis.set_title(f"3  sorted by the block standard deviation ({len(kept)} candidates; red: selected)", fontsize=9)
    for a in axes:
        a.grid(alpha=0.3)
    figure.suptitle(f"{organ}, target SUV{tag.lower()}: how the selected row comes about", fontsize=11)
    figure.tight_layout()
    _save(figure, "grid_rule", f"grid_selection_rule_{key}", written,
          f"grid search, {organ}, target SUV{tag.lower()}: tolerance band, regression filter, block standard "
          "deviation", [GRIDS[key][0]])


def _rule_outcome(table) -> str:
    selected = table[_yes(table["Selected"])]
    if len(selected):
        return f"rule selects τ = {selected.iloc[0]['Alpha']:.2f}"
    tag = [c for c in table.columns if c.startswith("MAE_") and c.endswith("_Mean")][0]
    return f"rule selects no row — minimum at τ = {table.loc[table[tag].idxmin(), 'Alpha']:.2f}"


def figure_tau_three_targets(tables, tau, written) -> None:
    """P7: aorta, the same erosion series, three targets; setting of the pipeline against the recommendation for SUVmax."""
    plt = _plt()
    panels = (("aorta_suvmedian", "Median", "SUVmedian (target of the selection rule)"),
              ("aorta_suvmean", "Mean", "SUVmean"),
              ("aorta_suvmax", "Max", "SUVmax (sensitivity analysis)"))
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    for axis, (key, tag, title) in zip(axes, panels):
        table = tables[GRIDS[key][0]].sort_values("Alpha")
        mae, sd = table[f"MAE_{tag}_Mean"], table[f"MAE_{tag}_SD"]
        axis.errorbar(table["Alpha"], mae, yerr=sd, color="#33415C", ecolor="#A9B4C8", marker="o", markersize=4,
                      capsize=2, linewidth=1)
        for value, role, color, offset in ((tau, "pipeline", COLOR_TAU["pipeline"], (-10, 55)),
                                           (TAU_RECOMMENDED_FOR_SUVMAX, "recommended for SUVmax",
                                            COLOR_TAU["recommended"], (-95, -45))):
            row = table[np.isclose(table["Alpha"], value)].iloc[0]
            axis.scatter([value], [row[f"MAE_{tag}_Mean"]], s=160, facecolors="none", edgecolors=color,
                         linewidths=1.8, zorder=3)
            axis.annotate(f"{_tau(value)} ({role})\nMAE {row[f'MAE_{tag}_Mean']:.4f}", (value, row[f"MAE_{tag}_Mean"]),
                          xytext=offset, textcoords="offset points", ha="center", fontsize=7.5, color=color,
                          bbox=dict(boxstyle="round", facecolor="white", edgecolor=color, linewidth=0.6),
                          arrowprops=dict(arrowstyle="-", color=color, linewidth=0.8))
        axis.invert_xaxis()
        axis.set_title(f"{title}\n{_rule_outcome(table)}", fontsize=9)
        axis.set_xlabel("τ (target fraction of the volume left after erosion)")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("mean absolute error against the reader")
    figure.suptitle(f"Aorta, mask path of the pipeline: one erosion series, three targets — pipeline setting "
                    f"({_tau(tau)}) and the setting recommended for SUVmax ({_tau(TAU_RECOMMENDED_FOR_SUVMAX)})\n"
                    "development cohort, 74 cases; error bars: standard deviation over the five blocks", fontsize=10)
    figure.tight_layout()
    _save(figure, "tau_three_targets", "aorta_tau_three_targets", written,
          "sensitivity analysis: aorta erosion series against SUVmedian, SUVmean and SUVmax; pipeline setting "
          "against the setting recommended for SUVmax",
          [GRIDS["aorta_suvmedian"][0], GRIDS["aorta_suvmean"][0], GRIDS["aorta_suvmax"][0]])


def figure_suvmax_sensitivity(tables, written) -> None:
    """P8: SUVmax as the target of the grid search, error over tau, without the selection rule."""
    plt = _plt()
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    for axis, key, title in ((axes[0], "aorta_suvmax", "Aorta"), (axes[1], "liver_suvmax", "Liver")):
        table = tables[GRIDS[key][0]].sort_values("Alpha")
        axis.errorbar(table["Alpha"], table["MAE_Max_Mean"], yerr=table["MAE_Max_SD"], color="#33415C",
                      ecolor="#A9B4C8", marker="o", markersize=4, capsize=2, linewidth=1)
        best = table.loc[table["MAE_Max_Mean"].idxmin()]
        axis.scatter([best["Alpha"]], [best["MAE_Max_Mean"]], s=160, facecolors="none",
                     edgecolors=COLOR_TAU["pipeline"], linewidths=1.8)
        axis.annotate(f"minimum at {_tau(best['Alpha'])}\nMAE {best['MAE_Max_Mean']:.3f}",
                      (best["Alpha"], best["MAE_Max_Mean"]), xytext=(-120, 45), textcoords="offset points", fontsize=8,
                      bbox=dict(boxstyle="round", facecolor="white", edgecolor="#B4453C", linewidth=0.6),
                      arrowprops=dict(arrowstyle="-", connectionstyle="angle,angleA=0,angleB=90"))
        axis.set_title(title, fontsize=10)
    axis = axes[2]
    table = tables[GRIDS["l3_suvmax"][0]]
    best_hu = table.loc[table["MAE_Max_Mean"].idxmin(), "HU_Cutoff"]
    for hu, part in table.groupby("HU_Cutoff", dropna=False):
        part = part.sort_values("Alpha")
        if not pd.isna(hu) and hu == 800:
            axis.plot(part["Alpha"], part["MAE_Max_Mean"], color="#4878A8", linewidth=2.2, marker="o", markersize=4)
            row = part[np.isclose(part["Alpha"], TAU_RECOMMENDED_FOR_SUVMAX)].iloc[0]
            axis.annotate(f"800 HU — the choice on SUVmedian\nMAE {row['MAE_Max_Mean']:.3f}",
                          (row["Alpha"], row["MAE_Max_Mean"]), xytext=(-190, -10), textcoords="offset points",
                          fontsize=8, color="#4878A8", arrowprops=dict(arrowstyle="-", color="#4878A8", linewidth=0.8),
                          bbox=dict(boxstyle="round", facecolor="white", edgecolor="#4878A8", linewidth=0.6))
        elif not pd.isna(hu) and not pd.isna(best_hu) and hu == best_hu:
            axis.plot(part["Alpha"], part["MAE_Max_Mean"], color="#B4453C", linewidth=2.2, marker="o", markersize=4)
            row = part.loc[part["MAE_Max_Mean"].idxmin()]
            axis.annotate(f"{hu:g} HU — minimum at {_tau(row['Alpha'])}\nMAE {row['MAE_Max_Mean']:.3f}",
                          (row["Alpha"], row["MAE_Max_Mean"]), xytext=(-190, 15), textcoords="offset points",
                          fontsize=8, color="#B4453C", arrowprops=dict(arrowstyle="-", color="#B4453C", linewidth=0.8),
                          bbox=dict(boxstyle="round", facecolor="white", edgecolor="#B4453C", linewidth=0.6))
        else:
            axis.plot(part["Alpha"], part["MAE_Max_Mean"], color="#B0B4B8", linewidth=0.8)
    axis.text(0.02, 0.98, "grey curves: the other de-masking thresholds", transform=axis.transAxes, va="top",
              fontsize=7.5, color="#6B7078")
    axis.set_title("Vertebra L3 (one curve per de-masking threshold)", fontsize=10)
    for a in axes:
        a.invert_xaxis()
        a.set_xlabel("τ (target fraction of the volume left after erosion)")
        a.grid(alpha=0.3)
    axes[0].set_ylabel("MAE of the SUVmax against the reader")
    figure.suptitle("Sensitivity analysis: SUVmax as the target of the grid search — error over τ, no selection rule\n"
                    "development cohort, 74 cases; error bars: standard deviation over the five blocks", fontsize=10)
    figure.tight_layout()
    _save(figure, "suvmax_sensitivity", "suvmax_sensitivity_three_organs", written,
          "sensitivity analysis: MAE of the SUVmax over τ for aorta, liver and L3, without the selection rule",
          [GRIDS["aorta_suvmax"][0], GRIDS["liver_suvmax"][0], GRIDS["l3_suvmax"][0]])


# ============================================================
# SENSITIVITY ANALYSIS tau (B1-B5)
# ============================================================

_TAU_METRICS = (("SUVmax", "max", "reference_max", "reader SUVmax", "tau_ba_suvmax"),
                ("SUVmedian", "median", "reference_mean", "reader mean", "tau_ba_suvmedian"),
                ("SUVmean", "mean", "reference_mean", "reader mean", "tau_ba_suvmean"))


def figures_tau_bland_altman(wide, tau, written, legend) -> None:
    """B1-B3: per figure both settings in the Bland-Altman plot, lines join the points of one case."""
    plt = _plt()
    ddof = ag.SPREAD_DDOF
    for label, column, reference_column, reference_name, key in _TAU_METRICS:
        figure, axes = plt.subplots(1, 2, figsize=(13.2, 6.4), sharey=True)
        for axis, (cohort, cohort_word) in zip(axes, COHORTS):
            part = wide[wide["dataset"] == cohort]
            reference = part[reference_column].to_numpy(dtype=float)
            settings = (("recommended", TAU_RECOMMENDED_FOR_SUVMAX, "o", "recommended for SUVmax"),
                        ("pipeline", tau, "^", "pipeline setting"))
            values = {name: part[f"{column}_{name}"].to_numpy(dtype=float) for name, *_ in settings}
            for r, a, b in zip(reference, values["recommended"], values["pipeline"]):
                axis.plot([(r + a) / 2, (r + b) / 2], [r - a, r - b], color="#B0B4B8", linewidth=0.5)
            for name, value, marker, role in settings:
                v = values[name]
                result = ag.bland_altman(reference, v, ddof)
                legend.append({"mode": "sensitivity", "figure": CONFIG["numbering"][key], "cohort": cohort,
                               "region": f"{AORTA_PP} at {_tau(value)}", "estimator": label, **result})
                axis.scatter((reference + v) / 2, reference - v, s=22, marker=marker, color=COLOR_TAU[name],
                             label=f"{_tau(value)} ({role}): bias {result['bias']:+.2f}, LoA "
                                   f"{result['loa_lower']:+.2f} to {result['loa_upper']:+.2f} (n = {result['n']})")
                axis.axhline(result["bias"], color=COLOR_TAU[name], linestyle="--", linewidth=1)
                axis.axhline(result["loa_lower"], color=COLOR_TAU[name], linestyle=":", linewidth=1)
                axis.axhline(result["loa_upper"], color=COLOR_TAU[name], linestyle=":", linewidth=1)
            jump = part["max_pipeline"] - part["max_recommended"]
            for index in jump.nlargest(5).index:
                r, b = part.loc[index, reference_column], part.loc[index, f"{column}_pipeline"]
                axis.annotate(part.loc[index, "case"][-4:], ((r + b) / 2, r - b), fontsize=7,
                              xytext=(3, 3), textcoords="offset points")
            axis.axhline(0, color="black", linewidth=0.5)
            axis.set_title(f"{cohort_word} ({ROLE[cohort]})", fontsize=10)
            axis.set_xlabel(f"(reading + pipeline) / 2   [{reference_name}, SUV]")
            axis.legend(fontsize=7, loc="lower left")
            axis.grid(alpha=0.3)
        axes[0].set_ylabel("reading - pipeline (SUV)")
        figure.suptitle(f"Sensitivity analysis, aorta {label} against the {reference_name}: pipeline setting "
                        f"({_tau(tau)}, triangles) and setting recommended for SUVmax "
                        f"({_tau(TAU_RECOMMENDED_FOR_SUVMAX)}, circles)\ngrey lines join the two points of a case",
                        fontsize=10)
        figure.text(0.01, -0.02, "Difference = reading - pipeline: positive means the pipeline lies below the reading. "
                    "Dashed: mean difference; dotted: limits of agreement, mean ± 1.96 SD, with SD computed as the "
                    "sample standard deviation. Labelled: the five largest SUVmax jumps between the two settings.",
                    fontsize=7.5, wrap=True)
        figure.tight_layout()
        _save(figure, key, f"tau_sensitivity_bland_altman_{label.lower()}", written,
              f"sensitivity analysis, aorta {label}: Bland-Altman at the pipeline setting and at the setting "
              "recommended for SUVmax", ["aorta_geometry_per_case.csv", "casewise_revision.csv"])


def figure_tau_shift(wide, tau, written) -> None:
    """B4: the shift per case and figure, setting of the pipeline minus recommendation."""
    plt = _plt()
    rng = np.random.default_rng(23)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    for axis, (cohort, cohort_word) in zip(axes, COHORTS):
        part = wide[wide["dataset"] == cohort]
        for i, (label, column, *_rest) in enumerate(_TAU_METRICS):
            shift = (part[f"{column}_pipeline"] - part[f"{column}_recommended"]).to_numpy(dtype=float)
            axis.scatter(i + rng.uniform(-0.12, 0.12, len(shift)), shift, s=14, color="#4878A8", alpha=0.75)
            median = float(np.median(shift))
            axis.plot([i - 0.3, i + 0.3], [median, median], color="black", linewidth=2)
            axis.text(i + 0.32, median, f"median {median:+.3f}", va="center", fontsize=8)
        axis.axhline(0, color="black", linewidth=0.5)
        axis.set_yscale("symlog", linthresh=0.05)
        axis.set_xticks(range(len(_TAU_METRICS)))
        axis.set_xticklabels([m[0] for m in _TAU_METRICS])
        axis.set_title(f"{cohort_word} ({ROLE[cohort]}), n = {len(part)}", fontsize=10)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel(f"pipeline at {_tau(tau)} minus at {_tau(TAU_RECOMMENDED_FOR_SUVMAX)} (SUV), per case;\n"
                       "symlog, linear within ±0.05")
    figure.suptitle(f"Sensitivity analysis: what τ moves — the shift per case and metric, pipeline setting "
                    f"({_tau(tau)}) against the setting recommended for SUVmax ({_tau(TAU_RECOMMENDED_FOR_SUVMAX)})",
                    fontsize=10)
    figure.tight_layout()
    _save(figure, "tau_shift", "tau_sensitivity_shift_per_case", written,
          "sensitivity analysis: shift of SUVmax, SUVmedian and SUVmean per case between the two settings",
          ["aorta_geometry_per_case.csv"])


def sign_test(reference, recommended, pipeline) -> dict:
    """Farther, nearer, equal: absolute deviation from the reference at the pipeline setting against at the recommendation."""
    change = np.abs(reference - pipeline) - np.abs(reference - recommended)
    worse, better = int((change > 1e-12).sum()), int((change < -1e-12).sum())
    discordant = worse + better
    p = float(stats.binomtest(min(worse, better), discordant, 0.5).pvalue) if discordant else float("nan")
    return {"farther": worse, "nearer": better, "equal": int(len(change) - discordant), "p": p}


def figure_tau_sign_test(wide, tau, written) -> None:
    """B5: sign test per figure and cohort."""
    plt = _plt()
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for axis, (cohort, cohort_word) in zip(axes, COHORTS):
        part = wide[wide["dataset"] == cohort]
        results = []
        for label, column, reference_column, *_rest in _TAU_METRICS:
            reference = part[reference_column].to_numpy(dtype=float)
            results.append((label, sign_test(reference, part[f"{column}_recommended"].to_numpy(dtype=float),
                                             part[f"{column}_pipeline"].to_numpy(dtype=float))))
        left = np.zeros(len(results))
        for key, color, word in (("farther", "#B4453C", "farther from the reading"), ("equal", "#B0B4B8", "equal"),
                                 ("nearer", "#2E6E4E", "nearer to the reading")):
            widths = np.array([r[key] for _, r in results], dtype=float)
            axis.barh(range(len(results)), widths, left=left, color=color, label=word)
            for i, w in enumerate(widths):
                if w:
                    axis.text(left[i] + w / 2, i, str(int(w)), color="white", ha="center", va="center", fontsize=9)
            left += widths
        for i, (_, r) in enumerate(results):
            axis.text(left[i], i, f"  p = {r['p']:.2g}", va="center", fontsize=8)
        axis.set_yticks(range(len(results)))
        axis.set_yticklabels([label for label, _ in results])
        axis.invert_yaxis()
        axis.set_xlim(0, float(left.max()) * 1.22)
        axis.set_xlabel(f"number of cases ({_tau(tau)} against {_tau(TAU_RECOMMENDED_FOR_SUVMAX)})")
        axis.set_title(f"{cohort_word} ({ROLE[cohort]})", fontsize=10)
        axis.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    figure.suptitle(f"Sensitivity analysis, sign test: absolute deviation from the reading at the pipeline setting "
                    f"({_tau(tau)}) against the setting recommended for SUVmax ({_tau(TAU_RECOMMENDED_FOR_SUVMAX)})\n"
                    "exact two-sided binomial test over the discordant pairs", fontsize=10)
    figure.tight_layout()
    _save(figure, "tau_sign_test", "tau_sensitivity_sign_test", written,
          "sensitivity analysis: sign test of the absolute deviation from the reading between the two settings",
          ["aorta_geometry_per_case.csv", "casewise_revision.csv"])


# ============================================================
# HOTSPOTS (D1, D2) AND GEOMETRY (A1-A3)
# ============================================================


def figure_hotspot_ct(voxels, tau, written) -> None:
    """D1: CT value of the added voxels against the distance to the vessel wall."""
    plt = _plt()
    figure, axes = plt.subplots(1, 2, figsize=(13.6, 6.2), sharey=True)
    top = max(float(voxels["hu"].max()), 130.0) * 1.08
    bottom = min(float(voxels["hu"].min()), -50.0) * 1.1 if voxels["hu"].min() < 0 else -50.0
    for axis, (cohort, cohort_word) in zip(axes, COHORTS):
        part = voxels[voxels["dataset"] == cohort]
        rest = part[part["rank"] > 1]
        axis.scatter(rest["distance_to_vessel_wall_mm"], rest["hu"], s=8, color="#B0B4B8", alpha=0.6,
                     label=f"other characterised voxels ({len(rest)})")
        first = part[part["rank"] == 1]
        for verdict, group in first.groupby("verdict"):
            color, word = VERDICTS[verdict]
            axis.scatter(group["distance_to_vessel_wall_mm"], group["hu"], s=34, color=color, edgecolors="black",
                         linewidths=0.5, label=f"hottest added voxel: {word} ({len(group)})")
        axis.axhline(130, color="black", linestyle="--", linewidth=1)
        axis.axhspan(130, top, color="#7A3E9D", alpha=0.07)
        axis.text(axis.get_xlim()[1], 130, " 130 HU (calcification)", ha="right", va="bottom", fontsize=8)
        n_hot = int((part["hu"] >= 130).sum())
        n_first = int((first["hu"] >= 130).sum())
        axis.set_title(f"{cohort_word} ({ROLE[cohort]})\n{len(first)} cases with added voxels; voxels >= 130 HU: "
                       f"{n_hot} of {len(part)}, of them the hottest voxel of a case: {n_first}", fontsize=9)
        axis.set_xlabel("distance of the voxel to the vessel wall (mm)")
        axis.legend(fontsize=7)
        axis.grid(alpha=0.3)
    axes[0].set_ylim(bottom, top)
    axes[0].set_ylabel("CT value of the voxel (HU)")
    figure.suptitle(f"CT value of the voxels that {_tau(tau)} (pipeline setting) adds to the mask against "
                    f"{_tau(TAU_RECOMMENDED_FOR_SUVMAX)}, against the distance to the vessel wall; the 20 hottest "
                    "added voxels per case", fontsize=10)
    figure.tight_layout()
    _save(figure, "hotspot_ct", "hotspot_ct_against_wall_distance", written,
          "the 20 hottest added voxels per case: CT value against the distance to the vessel wall",
          ["hotspot_voxels.csv"])


def figure_hotspot_neighbour(summary, written) -> None:
    """D2: nearest hotter neighbour outside the aorta, per case for the hottest added voxel."""
    plt = _plt()
    figure, axes = plt.subplots(1, 2, figsize=(13.6, 6.2), sharey=True)
    for axis, (cohort, cohort_word) in zip(axes, COHORTS):
        part = summary[(summary["dataset"] == cohort) & summary["verdict_hottest"].notna()]
        found = part[part["nearest_hot_distance_mm"].notna()]
        axis.axhspan(15, 20, color="#C58B2A", alpha=0.2, label="spill-in still measurable: 15 to 20 mm (Akerele 2018)")
        axis.axhline(8, color="grey", linestyle=":", linewidth=1, label="8 mm (reach of the verdict of the run)")
        for verdict, group in found.groupby("verdict_hottest"):
            color, word = VERDICTS[verdict]
            axis.scatter(group["nearest_hot_suv"], group["nearest_hot_distance_mm"], s=24, color=color,
                         label=f"{word} ({len(group)})")
        axis.set_ylim(0, 26)
        axis.set_xlabel("SUV of the nearest hotter neighbour (>= 1.3 x the voxel)")
        axis.set_title(f"{cohort_word} ({ROLE[cohort]})\n{len(found)} of {len(part)} cases with a hot neighbour "
                       f"within 25 mm (not drawn: {len(part) - len(found)}); nearer than 20 mm: "
                       f"{int((found['nearest_hot_distance_mm'] <= 20).sum())}", fontsize=9)
        axis.legend(fontsize=7)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("distance to the nearest hotter neighbour (mm)")
    figure.suptitle("Nearest hotter neighbour outside the aorta, per case for the hottest added voxel", fontsize=10)
    figure.tight_layout()
    _save(figure, "hotspot_neighbour", "hotspot_nearest_hot_neighbour", written,
          "per case the nearest hotter neighbour of the hottest added voxel", ["hotspot_summary.csv"])


def _settings(tau):
    return (("recommended", TAU_RECOMMENDED_FOR_SUVMAX, "recommended for SUVmax"), ("pipeline", tau, "pipeline"))


def figure_geometry_distance(geometry, tau, written) -> None:
    """A1: smallest distance of a mask voxel to the vessel wall, per case, both settings."""
    plt = _plt()
    rows = (("r2_min_mm", "transaxial (in the slice)"), ("r3_min_mm", "three-dimensional to the aortic wall"))
    top = max(float(geometry["r2_min_mm"].max()), float(geometry["r3_min_mm"].max()), 10.0) * 1.12
    rng = np.random.default_rng(23)
    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    for r, (column, word) in enumerate(rows):
        for c, (cohort, cohort_word) in enumerate(COHORTS):
            axis = axes[r][c]
            part = geometry[geometry["dataset"] == cohort]
            pairs = {name: part[np.isclose(part["tau"], value)].set_index("case")[column]
                     for name, value, _ in _settings(tau)}
            for case in pairs["pipeline"].index:
                axis.plot([0, 1], [pairs["recommended"][case], pairs["pipeline"][case]], color="#B0B4B8",
                          linewidth=0.5)
            texts = []
            for x, (name, value, _) in enumerate(_settings(tau)):
                v = pairs[name].to_numpy(dtype=float)
                axis.scatter(x + rng.uniform(-0.06, 0.06, len(v)), v, s=12, color=COLOR_TAU[name])
                median = float(np.median(v))
                axis.plot([x - 0.2, x + 0.2], [median, median], color="black", linewidth=2)
                axis.text(x + 0.22, median, f"median {median:.1f}", va="center", fontsize=8)
                texts.append(int((v >= 10).sum()))
            axis.axhline(10, color="#4878A8", linestyle="--", linewidth=1)
            axis.text(1.45, 10, f"  >= 10 mm: {texts[0]} / {texts[1]} of {len(pairs['pipeline'])}", ha="right",
                      va="bottom", fontsize=8)
            axis.set_xticks([0, 1])
            axis.set_xticklabels([f"{_tau(v)}\n({w})" for _, v, w in _settings(tau)])
            axis.set_xlim(-0.5, 1.5)
            axis.set_ylim(0, top)
            axis.set_ylabel("distance voxel centre to wall (mm)")
            axis.set_title(f"{cohort_word} (n = {len(pairs['pipeline'])}, {ROLE[cohort]})\nsmallest distance, {word}",
                           fontsize=9)
            axis.grid(alpha=0.3)
    figure.suptitle("How close does the mask come to the vessel wall? Per case the smallest distance of a voxel of the "
                    "final mask; dashed: 1 cm (van den Hoff 2013)", fontsize=10)
    figure.tight_layout()
    _save(figure, "geometry_distance", "aorta_mask_distance_to_wall", written,
          "per case the smallest distance of a mask voxel to the vessel wall, both settings",
          ["aorta_geometry_per_case.csv"])


def figure_geometry_neighbour(geometry, tau, written) -> None:
    """A2: nearest hotter neighbour outside the aorta, receivers the 20 hottest voxels of the mask."""
    plt = _plt()
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    for axis, (cohort, cohort_word) in zip(axes, COHORTS):
        part = geometry[geometry["dataset"] == cohort]
        axis.axhspan(15, 20, color="#C58B2A", alpha=0.2, label="spill-in still measurable: 15 to 20 mm (Akerele 2018)")
        counts = []
        for name, value, word in _settings(tau):
            rows = part[np.isclose(part["tau"], value)]
            found = rows.dropna(subset=["hot_min_dist_mm", "hot_suv"])
            counts.append(int((found["hot_min_dist_mm"] <= 20).sum()))
            axis.scatter(found["hot_suv"], found["hot_min_dist_mm"], s=18, alpha=0.8, color=COLOR_TAU[name],
                         label=f"{_tau(value)} ({word}): {len(found)} of {len(rows)} cases with a hot neighbour")
        axis.set_ylim(0, 26)
        axis.set_xlabel("SUV of the nearest hotter neighbour (>= 1.3 x the receiving voxel)")
        axis.set_title(f"{cohort_word} ({ROLE[cohort]})\nnearer than 20 mm: {counts[0]} cases at "
                       f"{_tau(TAU_RECOMMENDED_FOR_SUVMAX)}, {counts[1]} at {_tau(tau)}; not drawn: no neighbour "
                       "within 25 mm", fontsize=9)
        axis.legend(fontsize=7)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("distance to the receiving voxel (mm)")
    figure.suptitle("Nearest hotter neighbour outside the aorta: per case the smallest distance; receivers are the 20 "
                    "hottest voxels of the mask", fontsize=10)
    figure.tight_layout()
    _save(figure, "geometry_neighbour", "aorta_mask_hot_neighbour", written,
          "per case the nearest hotter neighbour outside the aorta, both settings", ["aorta_geometry_per_case.csv"])


def figure_geometry_mask(geometry, tau, written) -> None:
    """A3: volume, equivalent radius and axial length of the mask."""
    plt = _plt()
    panels = (("volume_ml", "volume of the final mask (ml)"),
              ("eff_radius_mm", "equivalent radius (mm)\nvolume / axial length"),
              ("crop_len_mm", "axial length of the crop (mm)"))
    figure, axes = plt.subplots(1, 3, figsize=(13, 5.2))
    for axis, (column, word) in zip(axes, panels):
        positions, data, colors, labels = [], [], [], []
        for j, (cohort, _) in enumerate(COHORTS):
            for k, (name, value, _) in enumerate(_settings(tau)):
                rows = geometry[(geometry["dataset"] == cohort) & np.isclose(geometry["tau"], value)]
                positions.append(j * 2.6 + k)
                data.append(rows[column].to_numpy(dtype=float))
                colors.append(COLOR_TAU[name])
                labels.append(f"{cohort}\n{_tau(value)}")
        boxes = axis.boxplot(data, positions=positions, patch_artist=True, widths=0.7,
                             medianprops=dict(color="black"), flierprops=dict(markersize=3))
        for patch, color in zip(boxes["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize=7.5)
        axis.set_title(word, fontsize=9)
        axis.grid(alpha=0.3)
        if column == "volume_ml":
            axis.axhline(1.57, color="#4878A8", linestyle=":", linewidth=1)
            axis.text(positions[-1] + 0.5, 1.57, "Practical PERCIST 1.57 ml", fontsize=7, va="bottom", ha="right")
            axis.axhline(7.3, color="#4878A8", linestyle="--", linewidth=1)
            axis.text(positions[-1] + 0.5, 7.3, "van den Hoff 7.3 ml", fontsize=7, va="bottom", ha="right")
        if column == "eff_radius_mm":
            axis.axhline(10, color="#4878A8", linestyle="--", linewidth=1)
            axis.text(positions[-1] + 0.5, 10, "1 cm", fontsize=7, va="bottom", ha="right")
    figure.suptitle(f"Geometry of the aorta mask at the pipeline setting ({_tau(tau)}) and at the setting recommended "
                    f"for SUVmax ({_tau(TAU_RECOMMENDED_FOR_SUVMAX)}); left the development cohort (basis of every "
                    "decision), right the test cohort (reported only)", fontsize=10)
    figure.tight_layout()
    _save(figure, "geometry_mask", "aorta_mask_geometry", written,
          "volume, equivalent radius and axial length of the aorta mask, both settings", ["aorta_geometry_per_case.csv"])


# ============================================================
# COMPARISON OF THE ESTIMATORS (E1, Q1)
# ============================================================

ESTIMATOR_MODE = "revision"


def estimator_tables(frame) -> Dict[str, tuple]:
    """Per cohort the table of the estimator comparison and the paired differences, as in 04_aggregate.py."""
    result = {}
    for cohort, _ in COHORTS:
        differences: Dict[str, np.ndarray] = {}
        table = ag.estimator_comparison_table(frame[frame["dataset"] == cohort], alpha=CONFIG["alpha_normality"],
                                              differences=differences)
        result[cohort] = (table, differences)
    return result


def figure_estimator_tests(table, cohort, cohort_word, written) -> None:
    """E1: p_holm (top, logarithmic) and median of the difference of the absolute errors (bottom), per region.

    Open circle: t-test chosen, square: Wilcoxon (section 2.8). The difference is |error of the first| - |error
    of the second|; negative means the first estimator deviates less from the reference.
    """
    plt = _plt()
    regions = [region for region, _ in ag.REGIONS]
    colors = ["#4878A8", "#C58B2A", "#B4453C"]
    width = 0.25
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(12.5, 7.5), sharex=True)
    for offset, ((first, second), color) in enumerate(zip(ag.ESTIMATOR_PAIRS, colors)):
        part = table[table["comparison"] == f"{first} vs {second}"].set_index("region").loc[regions]
        x = np.arange(len(regions)) + (offset - (len(ag.ESTIMATOR_PAIRS) - 1) / 2) * width
        wilcoxon = (part["test used"] == "Wilcoxon signed-rank test").to_numpy()
        p_holm = np.maximum(part["p_holm"].to_numpy(dtype=float), 1e-18)
        difference = part["median difference of the absolute errors"].to_numpy(dtype=float)
        label = f"SUV{first} vs SUV{second}" + ("" if first == "mean" and second == "median" else
                                                " (SUVmax against the reader maximum)")
        for axis, values in ((top, p_holm), (bottom, difference)):
            axis.scatter(x[~wilcoxon], values[~wilcoxon], s=42, facecolors="none", edgecolors=color, linewidths=1.6)
            axis.scatter(x[wilcoxon], values[wilcoxon], s=42, marker="s", color=color)
        top.scatter([], [], s=42, facecolors="none", edgecolors=color, linewidths=1.6, label=label)
    top.set_yscale("log")
    top.axhline(0.05, color="grey", linestyle=":", linewidth=1)
    top.text(len(regions) - 0.55, 0.05, " 0.05", va="bottom", ha="right", fontsize=7, color="grey")
    top.set_ylabel("p (Holm-Bonferroni, three comparisons)", fontsize=8)
    top.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.005, 1.0),
               title="open circle: paired t-test\nsquare: Wilcoxon signed-rank test", title_fontsize=7)
    bottom.axhline(0.0, color="grey", linestyle=":", linewidth=1)
    bottom.set_ylabel("median of |error first| - |error second| (SUV)", fontsize=8)
    bottom.set_xticks(range(len(regions)))
    bottom.set_xticklabels(regions, rotation=20, ha="right", fontsize=7)
    for axis in (top, bottom):
        axis.grid(alpha=0.3)
        axis.tick_params(labelsize=7)
    figure.suptitle(f"Comparison of the estimators SUVmean and SUVmedian on the case-wise absolute error "
                    f"against the reader, {cohort_word} ({ROLE[cohort]})", fontsize=10)
    figure.tight_layout()
    _save(figure, "estimator_tests", f"estimator_comparison_{cohort}", written,
          f"estimator comparison, {cohort_word}: for each region the paired comparison of the case-wise absolute "
          "errors |pipeline - reader| of SUVmean against SUVmedian (both against the reader mean); paired t-test or "
          "Wilcoxon signed-rank test by the rule of section 2.8, "
          "p-values Holm-Bonferroni adjusted over the three comparisons of a family (post-processed and original "
          "regions separately); top the adjusted p-value, bottom the median difference of the absolute errors "
          "(negative: the first estimator lies closer to the reader); intended for the supplement",
          ["casewise_revision.csv"])


def figure_estimator_qq(table, differences, cohort, cohort_word, written) -> None:
    """Q1: quantile-quantile plot of the paired differences per row of the estimator comparison."""
    plt = _plt()
    labelled = table.set_index(table["region"] + " " + table["comparison"])
    labels = list(labelled.index)
    columns = 4
    rows = int(np.ceil(len(labels) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.6 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.set_visible(False)
    for axis, label in zip(axes.ravel(), labels):
        axis.set_visible(True)
        stats.probplot(differences[label], dist="norm", plot=axis)
        axis.get_lines()[0].set_markersize(3)
        axis.set_title(label, fontsize=7)
        axis.set_xlabel("theoretical quantiles", fontsize=7)
        axis.set_ylabel("paired differences", fontsize=7)
        axis.tick_params(labelsize=7)
        axis.text(0.03, 0.97, f"AD p = {labelled.loc[label, 'AD p-value (diff)']:.3g}\n"
                              f"{labelled.loc[label, 'test used']}",
                  transform=axis.transAxes, va="top", fontsize=7,
                  bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, linewidth=0.5))
        axis.grid(alpha=0.25)
    figure.suptitle(f"Normal quantile-quantile plots of the paired differences of the estimator comparison, "
                    f"{cohort_word} ({ROLE[cohort]})", fontsize=10)
    figure.tight_layout()
    _save(figure, "estimator_qq", f"estimator_comparison_qq_{cohort}", written,
          f"estimator comparison, {cohort_word}: normal quantile-quantile plots of the paired differences of the 6 "
          "rows, with the Anderson-Darling p-value and the test chosen; they support the choice of test "
          "(section 2.8); reserve", ["casewise_revision.csv"])


# ============================================================
# INTERPOLATION (I1, I2)
# ============================================================

_INTERPOLATION_METRICS = (("SUVmean", "mean", "reference_mean"), ("SUVmedian", "median", "reference_mean"),
                          ("SUVmax", "max", "reference_max"))
_REGION_COLORS = {"liver": "#4878A8", "liver_postprocessed": "#1B3A5C", "aorta": "#E39C8F",
                  "aorta_postprocessed_heart_height": "#B4453C", "vertebrae_L3": "#9CC9A8",
                  "l3 no cortical bone": "#2E6E4E"}


def interpolation_table(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per case and region A and B next to the reference.

    Cross-check: A is the measuring path of the pipeline and must meet stage 3; otherwise the
    tables belong to different states.
    """
    interpolation = tables["interpolation_per_case.csv"]
    casewise = tables["casewise_revision.csv"]
    merged = interpolation.merge(casewise, on=["dataset", "case", "region"], how="inner", validate="one_to_one")
    if not len(merged) == len(interpolation) == len(casewise):
        raise SystemExit(f"ABORT: the interpolation table ({len(interpolation)} rows) and stage 3 "
                         f"({len(casewise)} rows) do not fit together ({len(merged)} in common)")
    for column in ("mean", "median", "max"):
        worst = float((merged[f"A_{column}"] - merged[column]).abs().max())
        if worst > 1e-7:
            raise SystemExit(f"ABORT: A of the interpolation table and stage 3 (revision) differ in {column} by "
                             f"up to {worst:.3g}: different states")
    return merged


def interpolation_effects(merged: pd.DataFrame) -> pd.DataFrame:
    """The two effects on the same scale, as the change of the mean absolute error against the reference.

    Post-processing: MAE of the post-processed minus MAE of the original mask, both under A. Interpolation: MAE under B
    minus MAE under A, on the original mask and on the post-processed one.
    """
    records = []
    for cohort, _ in COHORTS:
        for metric, column, reference_column in _INTERPOLATION_METRICS:
            for organ, (label, plain, processed) in ORGANS.items():
                mae = {}
                for region, key in ((plain, "original"), (processed, "post")):
                    rows = merged[(merged["dataset"] == cohort) & (merged["region"] == region)]
                    reference = rows[reference_column].to_numpy(dtype=float)
                    for convention in ("A", "B"):
                        values = rows[f"{convention}_{column}"].to_numpy(dtype=float)
                        mae[(convention, key)] = float(np.mean(np.abs(values - reference)))
                records.append({"dataset": cohort, "metric": metric, "organ": label,
                                "mae_A_original": mae[("A", "original")], "mae_A_post": mae[("A", "post")],
                                "post_effect_mae": mae[("A", "post")] - mae[("A", "original")],
                                "interp_effect_mae_original": mae[("B", "original")] - mae[("A", "original")],
                                "interp_effect_mae_post": mae[("B", "post")] - mae[("A", "post")]})
    return pd.DataFrame(records)


_SUMMARY_COHORTS = (("training", "development"), ("test", "test"), (None, "all 149"))


def interpolation_summary(merged: pd.DataFrame, kernels: pd.DataFrame) -> pd.DataFrame:
    """The numbers of the interpolation sentences, per region, mask type, estimator and cohort, and their extremes.

    Per case the relative change |A - B| / B (A: pipeline, PET onto the CT grid with the cubic B-spline; B: PET on its
    original grid, mask by nearest neighbour), its median and 95th percentile; the MAE against the reader under A, B
    and, for the SUVmax, A with the trilinear kernel, and the relative change of the MAE against A. Cohorts
    development, test and both together (149).

    The summary rows give the values the sentences quote: for SUVmean, SUVmedian and both together the largest median
    and 95th percentile over the six regions (both cohorts together, 149 examinations) and the largest absolute MAE
    change over the six regions and the two cohorts; for the SUVmax the smallest and the largest MAE reduction over the six regions
    and the two cohorts, for the original PET grid and for the trilinear kernel. The same extremes over both cohorts
    together stand next to them (columns ``*_all_149``). The rows "median variation across the three kernels" give, for
    SUVmean and SUVmedian, the median over all regions, mask types and both cohorts of the per-case range over the three
    kernels on the CT grid (B-spline, trilinear, nearest neighbour) divided by the B-spline value (``kernel_spread``).
    """
    data = merged.merge(kernels, on=["dataset", "case", "region"], how="inner", validate="one_to_one")
    if len(data) != len(merged):
        raise SystemExit(f"ABORT: the kernel table fits {len(data)} of {len(merged)} rows of the interpolation table")
    mask_type = {}
    for _, plain, processed in ORGANS.values():
        mask_type[plain], mask_type[processed] = "original", "post-processed"
    rows = []
    for region, _ in ag.REGIONS:
        for metric, column, reference_column in _INTERPOLATION_METRICS:
            for cohort, cohort_word in _SUMMARY_COHORTS:
                part = data[(data["region"] == region) & ((data["dataset"] == cohort) if cohort else True)]
                a = part[f"A_{column}"].to_numpy(dtype=float)
                b = part[f"B_{column}"].to_numpy(dtype=float)
                reference = part[reference_column].to_numpy(dtype=float)
                relative = 100.0 * np.abs(a - b) / b
                mae_a = float(np.mean(np.abs(a - reference)))
                mae_b = float(np.mean(np.abs(b - reference)))
                row = {"row": "per region", "region": region, "mask_type": mask_type[region], "estimator": metric,
                       "cohort": cohort_word, "n": int(len(part)),
                       "median_abs_rel_change_pct": float(np.median(relative)),
                       "p95_abs_rel_change_pct": float(np.percentile(relative, 95)),
                       "mae_bspline": mae_a, "mae_pet_grid": mae_b,
                       "mae_change_pet_grid_pct": 100.0 * (mae_b - mae_a) / mae_a,
                       "mae_trilinear": np.nan, "mae_change_trilinear_pct": np.nan}
                if column == "max":
                    linear = part["A_linear_max"].to_numpy(dtype=float)
                    row["mae_trilinear"] = float(np.mean(np.abs(linear - reference)))
                    row["mae_change_trilinear_pct"] = 100.0 * (row["mae_trilinear"] - mae_a) / mae_a
                rows.append(row)
    table = pd.DataFrame(rows)
    per_region = table[table["row"] == "per region"]
    summary = []
    for metrics in (("SUVmean",), ("SUVmedian",), ("SUVmean", "SUVmedian")):
        part = per_region[per_region["estimator"].isin(metrics)]
        pooled, cohorts = part[part["cohort"] == "all 149"], part[part["cohort"] != "all 149"]
        summary.append({"row": "max over regions and mask types", "region": "all", "mask_type": "all",
                        "estimator": " and ".join(metrics), "cohort": "median, p95: all 149; MAE: per cohort",
                        "n": int(pooled["n"].max()),
                        "median_abs_rel_change_pct": float(pooled["median_abs_rel_change_pct"].max()),
                        "p95_abs_rel_change_pct": float(pooled["p95_abs_rel_change_pct"].max()),
                        "mae_change_pet_grid_pct": float(cohorts["mae_change_pet_grid_pct"].abs().max()),
                        "mae_change_pet_grid_pct_all_149": float(pooled["mae_change_pet_grid_pct"].abs().max())})
    part = per_region[per_region["estimator"] == "SUVmax"]
    pooled, cohorts = part[part["cohort"] == "all 149"], part[part["cohort"] != "all 149"]
    for word, pick in (("smallest", "min"), ("largest", "max")):
        summary.append({"row": f"{word} SUVmax MAE reduction over regions, mask types and cohorts", "region": "all",
                        "mask_type": "all", "estimator": "SUVmax", "cohort": "per cohort",
                        "n": int(pooled["n"].max()),
                        "mae_change_pet_grid_pct": float(getattr(-cohorts["mae_change_pet_grid_pct"], pick)()),
                        "mae_change_trilinear_pct": float(getattr(-cohorts["mae_change_trilinear_pct"], pick)()),
                        "mae_change_pet_grid_pct_all_149": float(getattr(-pooled["mae_change_pet_grid_pct"], pick)()),
                        "mae_change_trilinear_pct_all_149": float(
                            getattr(-pooled["mae_change_trilinear_pct"], pick)())})
    for metric, column, _ in _INTERPOLATION_METRICS[:2]:
        spread = kernel_spread(data, column)
        summary.append({"row": "median variation across the three kernels", "region": "all", "mask_type": "all",
                        "estimator": metric, "cohort": "both cohorts together", "n": int(len(spread)),
                        "kernel_spread_median_pct": float(np.median(spread)),
                        "kernel_spread_p95_pct": float(np.percentile(spread, 95))})
    return pd.concat([table, pd.DataFrame(summary)], ignore_index=True)


def kernel_spread(data: pd.DataFrame, column: str) -> np.ndarray:
    """Per case and region the range of a value over the three kernels on the CT grid, in percent of the B-spline value."""
    values = np.vstack([data[f"A_{column}"].to_numpy(dtype=float), data[f"A_linear_{column}"].to_numpy(dtype=float),
                        data[f"A_nearest_{column}"].to_numpy(dtype=float)])
    return 100.0 * (values.max(axis=0) - values.min(axis=0)) / np.abs(values[0])


def figure_interpolation_kernels(merged: pd.DataFrame, kernels: pd.DataFrame, written) -> None:
    """I3: per case the relative change of SUVmean and SUVmedian by the kernel, and the range over the three kernels."""
    plt = _plt()
    data = merged.merge(kernels, on=["dataset", "case", "region"], how="inner", validate="one_to_one")
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    curves = (("trilinear against B-spline", "#4878A8"), ("nearest neighbour against B-spline", "#2E6E4E"),
              ("range over the three kernels", "#B4453C"))
    for axis, (metric, column, _) in zip(axes, _INTERPOLATION_METRICS[:2]):
        bspline = data[f"A_{column}"].to_numpy(dtype=float)
        values = (100.0 * np.abs(data[f"A_linear_{column}"].to_numpy(dtype=float) - bspline) / np.abs(bspline),
                  100.0 * np.abs(data[f"A_nearest_{column}"].to_numpy(dtype=float) - bspline) / np.abs(bspline),
                  kernel_spread(data, column))
        for (label, color), v in zip(curves, values):
            ordered = np.sort(np.maximum(v, 1e-4))
            median = float(np.median(v))
            axis.step(ordered, np.arange(1, len(ordered) + 1) / len(ordered), where="post", color=color,
                      label=f"{label}: median {median:.2f}%")
            axis.axvline(max(median, 1e-4), color=color, linestyle="--", linewidth=1)
        axis.axhline(0.5, color="grey", linestyle=":", linewidth=0.8)
        axis.set_xscale("log")
        axis.set_xlabel(f"relative change of the {metric} (%), log scale")
        axis.set_title(f"{metric}: {len(data)} values (149 examinations x 6 regions)", fontsize=10)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("cumulative share of the values")
    figure.suptitle("Interpolation kernel of the PET onto the CT grid: per case |kernel - B-spline| / B-spline and the "
                    "range over the three kernels / B-spline; dashed: median", fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    _save(figure, "interpolation_kernels", "interpolation_kernels_suvmean_suvmedian", written,
          "interpolation kernel: cumulative distribution of the per-case relative change of SUVmean and SUVmedian with "
          "a trilinear and a nearest-neighbour instead of the cubic B-spline kernel (PET resampled onto the CT grid) and "
          "of the range over the three kernels divided by the B-spline value, all regions, both cohorts; dashed line: "
          "median", ["interpolation_per_case.csv", "interpolation_kernels_per_case.csv"])


# organ -> (title, tau of the pipeline, label of the reference VOI, its volume in mL). Aorta and liver: the PERCIST
# reference VOI (Wahl et al. 2009, Table 7: a 1-cm-diameter ROI in the descending thoracic aorta extended over 2 cm
# along the z-axis; a 3-cm sphere in the right liver lobe); L3: the 1.5-cm sphere of Nakamoto et al. 2021.
SUVMAX_TAU_ORGANS = {
    "aorta": ("Aorta (ventral correction)", 0.2, "PERCIST reference VOI: cylinder 1 cm \u00d7 2 cm \u2248 1.57 mL",
              np.pi * 0.5 ** 2 * 2.0),
    "liver": ("Liver", 0.1, "PERCIST reference VOI: sphere 3 cm \u2248 14.14 mL", 4 / 3 * np.pi * 1.5 ** 3),
    "L3": ("Vertebra L3, 800 HU", 0.1, "1.5-cm sphere (Nakamoto et al. 2021) \u2248 1.77 mL", 4 / 3 * np.pi * 0.75 ** 3),
}


def suvmax_tau_summary(per_case: pd.DataFrame) -> pd.DataFrame:
    """Supplementary Table 6 and Fig. 12: per cohort, organ and tau the SUVmax against the reader.

    MAE, mean difference pipeline minus reader, median and quartiles of the volume of the measured mask, and the number
    of cases whose mask is smaller than the reference VOI of the organ (``SUVMAX_TAU_ORGANS``).
    """
    rows = []
    for (cohort, organ, tau), part in per_case.groupby(["dataset", "organ", "tau"], sort=False):
        difference = part["suvmax"].to_numpy(dtype=float) - part["reader_suvmax"].to_numpy(dtype=float)
        volume = part["volume_ml"].to_numpy(dtype=float)
        rows.append({"dataset": cohort, "organ": organ, "tau": str(tau), "n": int(len(part)),
                     "MAE": float(np.mean(np.abs(difference))),
                     "mean_difference_pipeline_minus_physician": float(np.mean(difference)),
                     "volume_ml_median": float(np.median(volume)),
                     "volume_ml_q1": float(np.percentile(volume, 25)), "volume_ml_q3": float(np.percentile(volume, 75)),
                     "reference_voi_ml": float(SUVMAX_TAU_ORGANS[organ][3]),
                     "cases_smaller_than_reference_voi": int((volume < SUVMAX_TAU_ORGANS[organ][3]).sum())})
    table = pd.DataFrame(rows)
    table["_tau"] = [-1.0 if t == "pipeline" else -float(t) for t in table["tau"]]
    return table.sort_values(["dataset", "organ", "_tau"]).drop(columns="_tau").reset_index(drop=True)


def figure_suvmax_tau(summary: pd.DataFrame, written) -> None:
    """Supplementary Fig. 12: MAE, mean difference and volume of the measured mask over tau, both cohorts."""
    plt = _plt()
    data = summary[summary["tau"] != "pipeline"].copy()
    data["tau"] = data["tau"].astype(float)
    figure, axes = plt.subplots(3, 3, figsize=(17, 12.5))
    for c, (organ, (title, pipe_tau, voi_text, voi_ml)) in enumerate(SUVMAX_TAU_ORGANS.items()):
        for r, column in enumerate(("MAE", "mean_difference_pipeline_minus_physician", "volume_ml_median")):
            axis = axes[r, c]
            axis.axvspan(-0.05, 0.05, color="#e9ebef", zorder=0)
            for cohort, cohort_word in COHORTS:
                colour = "#2f3b55" if cohort == "training" else "#c97a2b"
                g = data[(data["dataset"] == cohort) & (data["organ"] == organ)].sort_values("tau", ascending=False)
                grid, last, zero = g[g["tau"] > 0], g[g["tau"] >= 0.1].iloc[-1:], g[g["tau"] == 0]
                if column == "volume_ml_median":
                    axis.fill_between(grid["tau"], grid["volume_ml_q1"], grid["volume_ml_q3"], color=colour, alpha=0.18,
                                      lw=0)
                    axis.errorbar(zero["tau"], zero[column], yerr=[zero[column] - zero["volume_ml_q1"],
                                                                   zero["volume_ml_q3"] - zero[column]],
                                  fmt="none", ecolor=colour, capsize=4, lw=1.2)
                axis.plot(grid["tau"], grid[column], "-o", color=colour, ms=4, lw=1.6, label=cohort_word)
                axis.plot(pd.concat([last["tau"], zero["tau"]]), pd.concat([last[column], zero[column]]), "--",
                          color=colour, lw=1.3)
                axis.plot(zero["tau"], zero[column], "D", color=colour, ms=7)
                chosen = g[np.isclose(g["tau"], pipe_tau)]
                axis.plot(chosen["tau"], chosen[column], "o", mfc="none", mec=colour, ms=14, mew=2)
            axis.set_xlim(1.05, -0.05)
            axis.set_xticks([1.0, 0.8, 0.6, 0.4, 0.2, 0.0])
            axis.set_xticklabels(["1.0", "0.8", "0.6", "0.4", "0.2", "0.0\npost hoc,\nnot part\nof the grid"], fontsize=9)
            axis.grid(alpha=0.35)
            if r == 0:
                axis.set_title(title)
                axis.set_ylabel("MAE of the SUVmax against the physician")
                axis.legend(loc="lower left", fontsize=9)
            elif r == 1:
                axis.axhline(0, color="grey", lw=0.9)
                axis.set_ylabel("mean difference pipeline \u2212 physician")
            else:
                axis.set_yscale("log")
                axis.axhline(voi_ml, color="#b8312f", lw=1.2)
                axis.text(1.04, voi_ml * 1.12, voi_text, color="#b8312f", fontsize=8.5, va="bottom", ha="left")
                axis.set_ylabel("volume of the measured mask (mL)")
                axis.set_xlabel("\u03c4 (target fraction of the volume left after erosion)")
    figure.suptitle("SUVmax over \u03c4: error, mean difference and mask volume, development and test cohort\n"
                    "circle: pipeline setting; diamond and dashed line: \u03c4 = 0.0, post hoc, not part of the grid; "
                    "volume: median and interquartile range, log scale", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    _save(figure, "suvmax_tau", "suvmax_tau_error_volume", written,
          "SUVmax over the erosion target tau (1.0 to 0.1, and 0.0 examined post hoc), post-processed masks, "
          "development and test cohort: MAE against the physician, mean difference pipeline minus physician, and "
          "median (interquartile range) of the volume of the measured mask with the reference VOI of the organ",
          ["suvmax_tau_per_case.csv"])


def figure_interpolation_bland_altman(merged, written) -> None:
    """I1: per figure A against B, difference A - B over the mean, coloured per region, cohorts separate."""
    plt = _plt()
    ddof = ag.SPREAD_DDOF
    figure, axes = plt.subplots(2, 3, figsize=(17, 10))
    for r, (cohort, cohort_word) in enumerate(COHORTS):
        part = merged[merged["dataset"] == cohort]
        for c, (metric, column, _) in enumerate(_INTERPOLATION_METRICS):
            axis = axes[r][c]
            a = part[f"A_{column}"].to_numpy(dtype=float)
            b = part[f"B_{column}"].to_numpy(dtype=float)
            for region, color in _REGION_COLORS.items():
                mask = (part["region"] == region).to_numpy()
                axis.scatter((a[mask] + b[mask]) / 2, a[mask] - b[mask], s=12, color=color, alpha=0.8,
                             label=f"_{region}")
            difference = a - b
            axis._measured_points = ((a + b) / 2, difference)
            # aggregation.bland_altman computes "reference minus pipeline"; with A as the first argument that is A - B
            limits = ag.bland_altman(a, b, ddof)
            axis.axhline(0, color="black", linewidth=0.5)
            axis.axhline(limits["bias"], color="r", linestyle="--", label=f"Mean Difference: {limits['bias']:.3f}")
            axis.axhline(limits["loa_upper"], color="g", linestyle="--",
                         label=f"Limits of Agreement: +/- {limits['half_width']:.3f}")
            axis.axhline(limits["loa_lower"], color="g", linestyle="--")
            axis.set_title(f"{metric}, {cohort_word} ({ROLE[cohort]}), {len(part)} pairs (6 regions)", fontsize=9)
            axis.set_xlabel(f"½ (A + B)  [{metric}]")
            axis.set_ylabel("A - B (SUV)")
            axis.grid(alpha=0.3)
            axis.legend(fontsize=7, loc="upper left")
    from matplotlib.lines import Line2D

    figure.legend(handles=[Line2D([0], [0], marker="o", linestyle="none", color=color, label=region)
                           for region, color in _REGION_COLORS.items()],
                  loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=6, fontsize=8, frameon=False)
    figure.suptitle("Interpolation: pipeline (A, PET resampled onto the CT grid, cubic B-spline) against conventional "
                    "determination (B, original PET grid, mask transferred by nearest neighbour)\nlimits of agreement "
                    "over all six regions of a panel, mean ± 1.96 SD with the sample standard deviation", fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    _save(figure, "interpolation_ba", "interpolation_bland_altman", written,
          "interpolation: Bland-Altman plots of the pipeline (A, PET resampled onto the CT grid with a cubic B-spline, "
          "mask on the CT grid) against conventional determination (B, PET on its original grid, mask transferred by "
          "nearest neighbour) for SUVmean, SUVmedian and SUVmax, all six regions, development and test cohort",
          ["interpolation_per_case.csv", "casewise_revision.csv"])


def figure_interpolation_effects(effects, written) -> None:
    """I2: size of the effect of post-processing and interpolation on the MAE, logarithmic, cohorts separate."""
    plt = _plt()
    bars = (("post_effect_mae", "#2E6E4E", "post-processing (post-processed minus original mask, under A)"),
            ("interp_effect_mae_original", "#C58B2A", "interpolation, original mask (B minus A)"),
            ("interp_effect_mae_post", "#B4453C", "interpolation, post-processed mask (B minus A)"))
    width = 0.27
    figure, axes = plt.subplots(2, 1, figsize=(14, 9.5), sharey=True)
    for axis, (cohort, cohort_word) in zip(axes, COHORTS):
        part = effects[effects["dataset"] == cohort].reset_index(drop=True)
        x = np.arange(len(part))
        for k, (column, color, word) in enumerate(bars):
            values = part[column].to_numpy(dtype=float)
            worse = values > 0
            axis.bar(x + (k - 1) * width, np.abs(values), width, color=color, edgecolor=color)
            axis.bar((x + (k - 1) * width)[worse], np.abs(values)[worse], width, color="none", edgecolor="white",
                     hatch="///", linewidth=0)
        axis.set_yscale("log")
        axis.set_xticks(x)
        axis.set_xticklabels([f"{m}\n{o}" for m, o in zip(part["metric"], part["organ"])], fontsize=8)
        axis.set_ylabel("|change of the MAE against the reader| (SUV)")
        axis.set_title(f"{cohort_word} ({ROLE[cohort]})", fontsize=10)
        axis.grid(alpha=0.3, axis="y")
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=color, edgecolor=color, label=word) for _, color, word in bars]
    handles.append(Patch(facecolor="#9AA0A6", edgecolor="white", hatch="///", label="hatched: the MAE increases"))
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=2, fontsize=8, frameon=False)
    figure.suptitle("Post-processing against interpolation: effect of each on the mean absolute error against the "
                    "reader, same scale", fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    _save(figure, "interpolation_effects", "interpolation_against_post_processing", written,
          "interpolation against post-processing: absolute change of the mean absolute error against the reader by "
          "post-processing (post-processed minus original mask, pipeline convention) and by interpolation "
          "(conventional minus pipeline convention, on the original and the post-processed mask), per metric and "
          "organ, development and test cohort; logarithmic axis", ["interpolation_per_case.csv", "casewise_revision.csv"])


# ============================================================
# RUN
# ============================================================


def expected_files() -> List[str]:
    """The files of a run; the test holds a run against this list."""
    n, fmt = CONFIG["numbering"], CONFIG["format"]
    files = []
    mode = MODE
    files += [f"{n[f'ba_{o}']}_bland_altman_{o}_mean_median_{mode}.{fmt}" for o in ORGANS]
    files += [f"{n[f'scatter_{o}']}_scatter_{o}_mean_median_{mode}.{fmt}" for o in ORGANS]
    files += [f"{n[f'max_{o}']}_suvmax_{o}_bland_altman_scatter_{mode}.{fmt}" for o in ORGANS]
    files.append(f"{n['scatter_main']}_scatter_bland_altman_test_suvmedian_{mode}.{fmt}")
    for key in GRIDS:
        files += [f"{n['grid_space']}_grid_selection_space_{key}.{fmt}", f"{n['grid_rule']}_grid_selection_rule_{key}.{fmt}"]
    files += [f"{n['tau_three_targets']}_aorta_tau_three_targets.{fmt}",
              f"{n['suvmax_sensitivity']}_suvmax_sensitivity_three_organs.{fmt}"]
    files += [f"{n[key]}_tau_sensitivity_bland_altman_{label.lower()}.{fmt}" for label, _, _, _, key in _TAU_METRICS]
    files += [f"{n['tau_shift']}_tau_sensitivity_shift_per_case.{fmt}", f"{n['tau_sign_test']}_tau_sensitivity_sign_test.{fmt}",
              f"{n['hotspot_ct']}_hotspot_ct_against_wall_distance.{fmt}",
              f"{n['hotspot_neighbour']}_hotspot_nearest_hot_neighbour.{fmt}",
              f"{n['geometry_distance']}_aorta_mask_distance_to_wall.{fmt}",
              f"{n['geometry_neighbour']}_aorta_mask_hot_neighbour.{fmt}", f"{n['geometry_mask']}_aorta_mask_geometry.{fmt}"]
    for cohort, _ in COHORTS:
        files += [f"{n['estimator_tests']}_estimator_comparison_{cohort}.{fmt}",
                  f"{n['estimator_qq']}_estimator_comparison_qq_{cohort}.{fmt}"]
    files += [f"{n['interpolation_ba']}_interpolation_bland_altman.{fmt}",
              f"{n['interpolation_effects']}_interpolation_against_post_processing.{fmt}",
              f"{n['suvmax_tau']}_suvmax_tau_error_volume.{fmt}",
              f"{n['interpolation_kernels']}_interpolation_kernels_suvmean_suvmedian.{fmt}"]
    files += ["bland_altman_legend_values.csv", "scatter_legend_values.csv", "estimator_comparison_values.csv",
              "interpolation_effects.csv", "interpolation_summary.csv", "suvmax_tau_summary.csv", "figure_list.csv",
              "captions.md"]
    return files


def write_captions(written: List[dict], tau: float) -> None:
    lines = ["# Figures written by 06_figures.py", "",
             "Bland-Altman plots: the difference is reading minus pipeline (c - pp, c - o), the x axis the mean of "
             "both. Limits of agreement are mean ± 1.96 SD, with SD computed as "
             "the sample standard deviation.", "",
             f"Sensitivity analysis of the aorta erosion: the pipeline uses {_tau(tau)}, as the selection rule gives "
             f"it; for users who evaluate the SUVmax, {_tau(TAU_RECOMMENDED_FOR_SUVMAX)} is recommended and can be set "
             "in config/final_parameters.yaml. The figures that hold the two settings against each other are "
             "sensitivity analysis, not the basis of the choice.", ""]
    lines += ["Printed captions carried over unchanged (Online Resource, scatter plots, no limits of agreement):", ""]
    for key, organ_words, training_words in (("scatter_aorta", "the aorta", "training set"),
                                             ("scatter_l3", "vertebra L3", "training"),
                                             ("scatter_liver", "the liver", "training")):
        lines.append(f"- {CONFIG['numbering'][key]}: \"Comparison of scatter plots for {organ_words} showing agreement "
                     "between the conventional ground-truth SUV determination and automated pipeline extraction of "
                     "SUVmean and SUVmedian, using segmentation masks before and after post-processing. The "
                     f"{training_words} is shown in the upper panels and the test dataset in the lower panels.\"")
    lines.append("")
    for entry in written:
        lines.append(f"- `{entry['file']}` ({entry['number']}): {entry['what']}. Input: {entry['inputs']}.")
    with open(os.path.join(_path("output_dir"), "captions.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> int:
    output_dir = _path("output_dir")
    os.makedirs(output_dir, exist_ok=True)
    tables = read_inputs(_path("input_dir"))
    tau = pipeline_tau()
    wide = tau_table(tables, tau)
    merged = interpolation_table(tables)
    written: List[dict] = []
    legend: List[dict] = []
    scatter_legend: List[dict] = []
    frame = tables[f"casewise_{MODE}.csv"]
    print("Bland-Altman and scatter plots", flush=True)
    figures_bland_altman(frame, MODE, written, legend)
    figures_scatter(frame, MODE, written, scatter_legend)
    figures_suvmax(frame, MODE, written, legend, scatter_legend)
    figure_scatter_main(frame, MODE, written, legend)
    print("Grid search", flush=True)
    for key, (name, organ, tag) in GRIDS.items():
        figure_grid_space(tables[name], key, organ, tag, written)
        figure_grid_rule(tables[name], key, organ, tag, written)
    figure_tau_three_targets(tables, tau, written)
    figure_suvmax_sensitivity(tables, written)
    print(f"Sensitivity analysis tau ({_tau(tau)} against {_tau(TAU_RECOMMENDED_FOR_SUVMAX)})", flush=True)
    figures_tau_bland_altman(wide, tau, written, legend)
    figure_tau_shift(wide, tau, written)
    figure_tau_sign_test(wide, tau, written)
    print("Hotspots and geometry", flush=True)
    figure_hotspot_ct(tables["hotspot_voxels.csv"], tau, written)
    figure_hotspot_neighbour(tables["hotspot_summary.csv"], written)
    geometry = tables["aorta_geometry_per_case.csv"]
    figure_geometry_distance(geometry, tau, written)
    figure_geometry_neighbour(geometry, tau, written)
    figure_geometry_mask(geometry, tau, written)
    print(f"Comparison of the estimators (state {ESTIMATOR_MODE})", flush=True)
    estimator_rows = []
    estimators = estimator_tables(tables[f"casewise_{ESTIMATOR_MODE}.csv"])
    for (cohort, cohort_word) in COHORTS:
        table, differences = estimators[cohort]
        figure_estimator_tests(table, cohort, cohort_word, written)
        figure_estimator_qq(table, differences, cohort, cohort_word, written)
        estimator_rows.append(table.assign(dataset=cohort))
    print("Interpolation", flush=True)
    effects = interpolation_effects(merged)
    figure_interpolation_bland_altman(merged, written)
    figure_interpolation_effects(effects, written)
    figure_interpolation_kernels(merged, tables["interpolation_kernels_per_case.csv"], written)
    print("SUVmax over tau", flush=True)
    suvmax_tau = suvmax_tau_summary(tables["suvmax_tau_per_case.csv"])
    figure_suvmax_tau(suvmax_tau, written)

    pd.DataFrame(legend).to_csv(os.path.join(output_dir, "bland_altman_legend_values.csv"), index=False,
                                float_format="%.10g")
    pd.DataFrame(scatter_legend).to_csv(os.path.join(output_dir, "scatter_legend_values.csv"), index=False,
                                        float_format="%.10g")
    pd.concat(estimator_rows).to_csv(os.path.join(output_dir, "estimator_comparison_values.csv"), index=False,
                                     float_format="%.12g")
    effects.to_csv(os.path.join(output_dir, "interpolation_effects.csv"), index=False, float_format="%.12g")
    interpolation_summary(merged, tables["interpolation_kernels_per_case.csv"]).to_csv(
        os.path.join(output_dir, "interpolation_summary.csv"), index=False, float_format="%.12g")
    suvmax_tau.to_csv(os.path.join(output_dir, "suvmax_tau_summary.csv"), index=False, float_format="%.12g")
    pd.DataFrame(written).to_csv(os.path.join(output_dir, "figure_list.csv"), index=False)
    write_captions(written, tau)
    missing = [f for f in expected_files() if not os.path.isfile(os.path.join(output_dir, f))]
    if missing:
        print(f"MISSING: {missing}", flush=True)
        return 1
    print(f"{len(written)} figures in {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
