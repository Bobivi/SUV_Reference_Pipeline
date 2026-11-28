"""
04_aggregate.py — stage 4 of the verification chain
====================================================

Computes the aggregates from the case-wise table with the reader measurements
(stage 3): the table of figures per cohort, the four tables of paired tests, and
the comparison of the estimators SUVmean and SUVmedian with each other.

The input is casewise_with_reference_revision.csv from 03_join_ground_truth.py,
NOT biomarker_revision.csv. The script refuses a table without reference columns.

Properties of the output:
  - the bootstrap confidence intervals (MAE, slope, intercept) have a fixed seed
    (config/final_parameters.yaml, determinism.seed).
  - the tables of the paired tests carry the columns 'reported p-value' and
    'test used' (test selection by section 2.8) next to the two raw tests and the
    Anderson-Darling values.
  - the comparison of the estimators with each other, estimator_comparison_revision_
    <cohort>.csv: per region SUVmean against SUVmedian, compared on the case-wise
    absolute errors |pipeline - reference| (both against the reader's mean), with the
    same paired tests as the test tables, the Wilcoxon rank sums (W, W+, W-, z), the
    median and quartiles of the difference, the MAE of both estimators, and the
    Holm-Bonferroni correction (column p_holm) over the three comparisons of a family
    (three post-processed, three raw regions).
  - every reported standard deviation over patients with ddof = 1
    (conventions.spread_over_patients of the parameter file; aggregation.SPREAD_DDOF).
  - the SUVmax is the maximum of the mask throughout.
The conventions that the manuscript does not state (sign of *_diff_GT, form of the
AD statistic) are written as footnote text to table_footnotes_revision.md.

The figures of the estimator comparison are drawn by 06_figures.py (E1, Q1).

No command line arguments. CONFIG block below. Start with F5. No interim result
per case: the run takes seconds to a few minutes, and there is no loop over cases
that could be resumed.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Dict, List

# ============================================================
# CONFIG
# ============================================================

CONFIG = {
    # Root folder of the stage outputs. "input_dir" and "output_dir" are read
    # relative to it unless they are absolute. None: relative to the working directory,
    # so start the script from the folder of the repository.
    "root": None,

    # Output of 03_join_ground_truth.py
    "input_dir": "output/stage3",
    "input_file": "casewise_with_reference_{label}.csv",

    "output_dir": "output/stage4",

    "parameter_file": "config/final_parameters.yaml",

    "n_bootstrap": 2000,
    "alpha_normality": 0.05,

    "write_plots": True,
    "plot_dpi": 150,
}

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)
sys.path.insert(0, os.path.join(_HERE, "src"))


def _under_root(path):
    """A path of the CONFIG block: an absolute one stays, a relative one lies under CONFIG["root"]."""
    if not CONFIG["root"] or os.path.isabs(path):
        return path
    return os.path.join(CONFIG["root"], path)


CONFIG["input_dir"] = _under_root(CONFIG["input_dir"])
CONFIG["output_dir"] = _under_root(CONFIG["output_dir"])

import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402
from scipy import stats                                   # noqa: E402

import aggregation as ag                                  # noqa: E402

COHORTS = (("training", "entwicklungskollektiv"), ("test", "testkollektiv"))
EXPECTED_ROWS = 894
EXPECTED_CASES = {"training": 74, "test": 75}
REQUIRED_COLUMNS = ["dataset", "case", "region", "mode", "mean", "median", "max",
                    "percentile_99_5", "volume_ml", "reference_mean", "reference_max"]
KIND_SHORT = {
    "statistical_agreement_dataframe": "agreement",
    "statistical_agreement_dataframe_max": "agreement_max",
    "statistical_agreement_dataframe_different_measurements": "different_measurements",
    "statistical_agreement_dataframe_max_different_measurements": "max_different_measurements",
}


def log(*parts) -> None:
    print(*parts, flush=True)


# ============================================================
# INPUT
# ============================================================


# The label of the stage 3 table and of the output files.
LABEL = "revision"


def load_seed(path: str) -> int:
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        return int(yaml.safe_load(handle)["determinism"]["seed"])


def load_spread_ddof(path: str) -> int:
    """ddof of the reported standard deviations over patients, from the parameter file."""
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        ddof = int(yaml.safe_load(handle)["conventions"]["spread_over_patients"])
    if ddof != ag.SPREAD_DDOF:
        raise SystemExit(f"ABORT: the parameter file (ddof = {ddof}) and aggregation.SPREAD_DDOF disagree")
    return ddof


def read_casewise(label: str = LABEL) -> pd.DataFrame:
    path = os.path.join(CONFIG["input_dir"], CONFIG["input_file"].format(label=label))
    if not os.path.isfile(path):
        raise SystemExit(f"ABORT: {path} is missing. Run 03_join_ground_truth.py first.")
    frame = pd.read_csv(path, dtype={"case": str}, float_precision="round_trip")
    missing = [column for column in REQUIRED_COLUMNS if column not in frame]
    if missing:
        raise SystemExit(
            f"ABORT: {path} is not a table of stage 3 (missing {missing}).\n"
            "The input is casewise_with_reference_revision.csv from 03_join_ground_truth.py, "
            "not biomarker_revision.csv from stage 2.")
    if set(frame["mode"]) != {label}:
        raise SystemExit(f"ABORT: the table carries the label {sorted(set(frame['mode']))}, "
                         f"{label!r} is required.")
    if frame[["reference_mean", "reference_max"]].isna().any().any():
        raise SystemExit("ABORT: rows without a reference value. Nothing is aggregated "
                         "that would have to be filled in or guessed.")
    counts = frame.groupby("dataset")["case"].nunique().to_dict()
    if len(frame) != EXPECTED_ROWS or counts != EXPECTED_CASES:
        raise SystemExit(f"ABORT: {len(frame)} rows and cases {counts}, expected "
                         f"{EXPECTED_ROWS} and {EXPECTED_CASES}.")
    return frame


# ============================================================
# PLOTS
# ============================================================


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_qq(differences: Dict[str, np.ndarray], table: pd.DataFrame, path: str,
            title: str) -> None:
    """Quantile-quantile plot of the paired differences per row.

    The plots support the normality assumption next to the Anderson-Darling test
    (section 2.8): the test selection rests on both, the decision is taken on
    the Anderson-Darling result.
    """
    plt = _plt()
    labels = list(table.index)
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
        axis.text(0.03, 0.97,
                  f"AD p = {table.loc[label, 'AD p-value (diff)']:.3g}\n"
                  f"{table.loc[label, 'test used']}",
                  transform=axis.transAxes, va="top", fontsize=7,
                  bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, linewidth=0.5))
        axis.grid(alpha=0.25)
    figure.suptitle(title, fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=CONFIG["plot_dpi"])
    plt.close(figure)


def plot_scatter(cohort_rows: pd.DataFrame, statistics: pd.DataFrame,
                 path: str, title: str) -> None:
    """Pipeline against reference, per block of figures and region, with the figures inside."""
    plt = _plt()
    figure, axes = plt.subplots(len(ag.BLOCKS), len(ag.REGIONS), figsize=(3.3 * len(ag.REGIONS),
                                                                          3.2 * len(ag.BLOCKS)))
    for row_index, (prefix, pipeline_column, reader_column, short) in enumerate(ag.BLOCKS):
        for column_index, (region, column) in enumerate(ag.REGIONS):
            axis = axes[row_index][column_index]
            rows = cohort_rows[cohort_rows["region"] == region].sort_values("case")
            x = rows[f"reference_{reader_column}"].to_numpy(dtype=float)
            y = ag.pipeline_values(rows, pipeline_column)
            axis.scatter(x, y, s=8, alpha=0.6, color="#4878A8")
            high = float(max(x.max(), y.max())) * 1.05
            axis.plot([0, high], [0, high], color="grey", linestyle="--", linewidth=0.8)
            slope = statistics.loc[f"{prefix}_slope", column]
            intercept = statistics.loc[f"{prefix}_intercept", column]
            axis.plot([0, high], [intercept, intercept + slope * high], color="#B4453C", linewidth=1)
            axis.set_xlim(0, high)
            axis.set_ylim(0, high)
            axis.set_title(f"{column}\nSUV{short}", fontsize=7)
            axis.text(0.03, 0.97,
                      f"MAE {statistics.loc[f'{prefix}_MAE', column]:.3f}\n"
                      f"slope {slope:.3f}\nintercept {intercept:.3f}",
                      transform=axis.transAxes, va="top", fontsize=6.5,
                      bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, linewidth=0.5))
            axis.tick_params(labelsize=6)
            axis.grid(alpha=0.25)
    figure.supxlabel("reader (syngo.via)", fontsize=9)
    figure.supylabel("pipeline", fontsize=9)
    figure.suptitle(title, fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=CONFIG["plot_dpi"])
    plt.close(figure)


# ============================================================
# AGGREGATION
# ============================================================


def write_table(table: pd.DataFrame, path: str, index_label: str) -> None:
    table.to_csv(path, index=True, index_label=index_label, encoding="utf-8",
                 float_format="%.12g")


def write_estimator_table(table: pd.DataFrame, path: str) -> None:
    """The estimator comparison has 'region' and 'comparison' as columns, no index."""
    table.to_csv(path, index=False, encoding="utf-8", float_format="%.12g")


def run_aggregation(label: str, seed: int, ddof: int):
    """The aggregation of a stage 3 table. Returns {cohort: (statistics, {kind: test table})}.

    ``ddof`` is the spread convention of the reported SD over patients.
    """
    log("=" * 72)
    log(f"  Stage 4 — aggregation ({label})")
    log("=" * 72)
    started = time.time()
    output_dir = CONFIG["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    casewise = read_casewise(label)
    log(f"  Input: {CONFIG['input_file'].format(label=label)}, {len(casewise)} rows, "
        f"{casewise['case'].nunique()} cases")
    log("  SUVmax as the maximum throughout")
    log(f"  Spread convention: ddof = {ddof} for the reported SD over patients")
    log(f"  Seed of the bootstraps: {seed}, {CONFIG['n_bootstrap']} draws")

    results: Dict[str, tuple] = {}
    summary: List[str] = []
    borderline: List[str] = []
    for cohort_index, (cohort, folder) in enumerate(COHORTS):
        log(f"\n  Cohort {cohort}")
        rows = casewise[casewise["dataset"] == cohort]
        statistics = ag.statistics_table(
            rows, seed=seed, cohort_index=cohort_index, n_boot=CONFIG["n_bootstrap"],
            progress=log, ddof=ddof)
        write_table(statistics, os.path.join(output_dir, f"statistics_{label}_{cohort}.csv"),
                    "metric")

        agreement: Dict[str, pd.DataFrame] = {}
        for kind in ag.AGREEMENT_KINDS:
            differences: Dict[str, np.ndarray] = {}
            table = ag.agreement_table(kind, rows, alpha=CONFIG["alpha_normality"],
                                       differences=differences)
            agreement[kind] = table
            short = KIND_SHORT[kind]
            write_table(table, os.path.join(output_dir, f"{short}_{label}_{cohort}.csv"),
                        "comparison")
            used = table["test used"].value_counts().to_dict()
            summary.append(f"| {cohort} | {short} | {len(table)} | "
                           f"{used.get('paired t-test', 0)} | "
                           f"{used.get('Wilcoxon signed-rank test', 0)} |")
            # Borderline cases: t-test chosen, but the AD p-value lies close to alpha. There
            # the quantile-quantile plot has a say (section 2.8) and should be looked
            # at.
            close = table[(table["test used"] == "paired t-test")
                          & (table["AD p-value (diff)"] <= 2 * CONFIG["alpha_normality"])]
            for row_label, row in close.iterrows():
                borderline.append(f"| {cohort} | {short} | {row_label} | "
                                  f"{row['AD p-value (diff)']:.3f} | "
                                  f"Q_{short}_{label}_{cohort}.png |")
            if CONFIG["write_plots"]:
                plot_qq(differences, table,
                        os.path.join(output_dir, f"Q_{short}_{label}_{cohort}.png"),
                        f"Q Quantile-quantile plots of the paired differences, {short}, "
                        f"{cohort}, {label}")
        # The comparison of the estimators with each other: the same tests, test selection by 2.8,
        # plus Holm; its figures are drawn by 06_figures.py.
        estimator = ag.estimator_comparison_table(rows, alpha=CONFIG["alpha_normality"])
        write_estimator_table(estimator, os.path.join(output_dir, f"estimator_comparison_{label}_{cohort}.csv"))
        labelled = estimator.set_index(estimator["region"] + " " + estimator["comparison"])
        used = labelled["test used"].value_counts().to_dict()
        summary.append(f"| {cohort} | estimator_comparison | {len(labelled)} | "
                       f"{used.get('paired t-test', 0)} | "
                       f"{used.get('Wilcoxon signed-rank test', 0)} |")
        close = labelled[(labelled["test used"] == "paired t-test")
                         & (labelled["AD p-value (diff)"] <= 2 * CONFIG["alpha_normality"])]
        for row_label, row in close.iterrows():
            borderline.append(f"| {cohort} | estimator_comparison | {row_label} | "
                              f"{row['AD p-value (diff)']:.3f} | "
                              f"Q1 of 06_figures.py |")
        log(f"  Tables written: statistics + {len(agreement)} test tables + comparison of the estimators")
        if CONFIG["write_plots"]:
            plot_scatter(rows, statistics,
                         os.path.join(output_dir, f"S_scatter_{label}_{cohort}.png"),
                         f"S Pipeline against reference, {cohort}, {label}")
        results[cohort] = (statistics, agreement)

    with open(os.path.join(output_dir, f"table_footnotes_{label}.md"), "w", encoding="utf-8") as handle:
        handle.write("# Footnotes for the aggregated tables\n\n```\n" + ag.CONVENTIONS + "```\n")

    write_report(label, casewise, summary, seed, time.time() - started, borderline)
    log("\n" + "=" * 72)
    log(f"  Report: {os.path.join(output_dir, f'report_{label}.md')}")
    log("=" * 72)
    return results


def write_report(label, casewise, summary, seed, seconds, borderline) -> None:
    lines = [
        f"# Stage 4 — aggregation (`{label}`)", "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}, run time {seconds:.0f} s.", "",
        "## Input", "",
        f"`{CONFIG['input_file'].format(label=label)}` from stage 3, {len(casewise)} rows, "
        f"{casewise['case'].nunique()} cases (development 74, test 75).", "",
        "SUVmax: the maximum throughout.", "",
        f"Bootstraps: seed {seed} (`determinism.seed`), {CONFIG['n_bootstrap']} draws, "
        "a derived seed of its own per cell, independent of the order.", "",
        "## Result files", "",
        f"Per cohort `statistics_{label}_<cohort>.csv` (84 figures x 6 regions) and four tables of the paired tests "
        "(`agreement`, `agreement_max`, `different_measurements`, `max_different_measurements`), "
        f"plus `estimator_comparison_{label}_<cohort>.csv` (SUVmean against SUVmedian, 6 rows) "
        f"and `table_footnotes_{label}.md`. Which of these tables belongs to which number of the manuscript "
        "is a compilation and is not part of the repository.", "",
        "## Comparison of the estimators", "",
        "Per region SUVmean against SUVmedian, compared on the case-wise absolute errors "
        "|pipeline - reference|, both against the mean of the reference; the difference is the "
        "error of the SUVmean minus the error of the SUVmedian. The tests and the test selection "
        "are those of the test tables; next to them W = min(W+, W-), W+, W-, z, the median and the "
        "quartiles of the difference and the MAE of both estimators. `p_holm` is the Holm-Bonferroni "
        "correction of the `reported p-value` over the three comparisons of a family, separately for "
        "the three post-processed and the three raw regions, per cohort.", "",
        "## Test selection by section 2.8", "",
        "| Cohort | Table | Rows | t-test chosen | Wilcoxon chosen |",
        "|---|---|---|---|---|", *summary, "",
        "The paired t-test is chosen when the Anderson-Darling test does not reject the normality "
        f"of the paired differences (p > {CONFIG['alpha_normality']}), the Wilcoxon test "
        "otherwise. The quantile-quantile plots lie next to it as `Q_*.png`; those of the "
        "estimator comparison are drawn by 06_figures.py (Q1).", "",
        f"### Borderline cases: t-test chosen, AD p-value at most {2 * CONFIG['alpha_normality']:g}", "",
        "Section 2.8 requires that the Anderson-Darling test and the quantile-quantile plot support "
        "normality. The rule in the code decides on the Anderson-Darling test; "
        "these rows lie close to the limit and should be looked at on the plot.", "",
    ]
    if borderline:
        lines += ["| Cohort | Table | Row | AD p | Plot |", "|---|---|---|---|---|",
                  *borderline, ""]
    else:
        lines += ["None.", ""]
    lines += ["## Plots", "",
              f"- `Q_*_{label}_<cohort>.png`: quantile-quantile plots per test table",
              f"- `S_scatter_{label}_<cohort>.png`: pipeline against reference with MAE, "
              "slope and intercept",
              "- Comparison of the estimators: `E1` and `Q1` of 06_figures.py", ""]
    with open(os.path.join(CONFIG["output_dir"], f"report_{label}.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> int:
    seed = load_seed(CONFIG["parameter_file"])
    run_aggregation(LABEL, seed, load_spread_ddof(CONFIG["parameter_file"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
