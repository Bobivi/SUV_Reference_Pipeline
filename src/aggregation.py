"""Aggregation of the case-wise table: the agreement statistics and the paired tests.

Pure functions: they take the case-wise table of stage 3 and return tables.
They read no file, write no file and contain no path. Every bootstrap takes a
seed. Where a convention is not stated in the manuscript, it is named --
:data:`CONVENTIONS` is the text that goes into the table footnotes:

* every standard deviation over patients is the sample SD, ddof = 1
  (:data:`SPREAD_DDOF`)
* the sign of ``*_diff_GT``, which differs between the blocks
* the pairing of the pipeline median with the reader's mean
* the form of the Anderson-Darling statistic and of its p-value
* the two-decimal rounding of the ICC confidence limits
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from icc import (
    bootstrap_mae_ci,
    bootstrap_regression_ci,
    concordance_correlation_coefficient,
    icc_2_1,
    wcv_and_rc_log_percent,
)

__all__ = [
    "AGREEMENT_KINDS",
    "BLOCKS",
    "BOOTSTRAP_ROW_MARKERS",
    "CONVENTIONS",
    "SPREAD_DDOF",
    "DIFF_GT_SIGN",
    "ESTIMATOR_HOLM_FAMILIES",
    "ESTIMATOR_PAIRS",
    "REGIONS",
    "ad_p_value",
    "agreement_table",
    "bland_altman",
    "block_metrics",
    "estimator_comparison_table",
    "wilcoxon_details",
    "holm_adjust",
    "normal_ad",
    "pipeline_values",
    "paired_agreement_row",
    "significance_label",
    "statistics_row_names",
    "statistics_table",
]

# (region in the case-wise table, column in the statistics tables)
REGIONS: Tuple[Tuple[str, str], ...] = (
    ("aorta", "aorta"),
    ("aorta_postprocessed_heart_height", "aorta_postprocessed_heart_height"),
    ("liver", "liver"),
    ("liver_postprocessed", "liver_postprocessed"),
    ("vertebrae_L3", "l3"),
    ("l3 no cortical bone", "l3 no cortical bone"),
)

# (row prefix, pipeline column, reader column, short name of the block)
# The pairing is part of the method: the pipeline median is compared with the
# reader's MEAN, because syngo.via VB60A gives no median for a VOI.
BLOCKS: Tuple[Tuple[str, str, str, str], ...] = (
    ("mean_based", "mean", "mean", "mean"),
    ("median_based", "median", "mean", "median"),
    ("max_based", "max", "max", "max"),
)

# Sign applied to (pipeline - reader) in ``*_diff_GT``: reader - pipeline in the mean block,
# pipeline - reader in the other two. Named in the footnotes.
DIFF_GT_SIGN = {"mean": -1.0, "median": +1.0, "max": +1.0}

# Rows that come from a bootstrap (seeded).
BOOTSTRAP_ROW_MARKERS = ("_MAE_ci_", "_slope_ci_", "_intercept_ci_")

# The spread convention of the reported standard deviations over patients: the sample
# standard deviation (ddof = 1) for Mean +- SD, *_std_GT, std_volume_ml and the SD of the
# reference, like the SD of the absolute paired differences, the wCV and the repeatability
# coefficient. 04_aggregate.py reads it from the parameter file (conventions.spread_over_patients)
# and stops on any other value.
#
# Deliberately NOT covered by this convention:
#  * the SD of the PET values inside one mask (postprocessing.calculate_statistics, the
#    column `std` of stage 2): a spread over voxels, not over patients; ddof = 0 is right there;
#  * Lin's CCC (icc.concordance_correlation_coefficient): defined through moments with
#    1/n; changing its ddof would change the definition, not the convention.
SPREAD_DDOF = 1

# Rows of the statistics table whose value is a standard deviation over patients and
# follows SPREAD_DDOF (the prefix or short name of the block is filled in).
SPREAD_ROWS = ("std_volume_ml", "reference_based_std_of_mean", "reference_based_std_of_max")
SPREAD_BLOCK_KEYS = ("std", "_std_GT")

_BLOCK_SUFFIXES = (
    "mean", "std", "MAE", "MAE_ci_lower", "MAE_ci_upper", "absolut_diff_SD",
    "correlation", "slope", "intercept", "slope_ci_lower", "slope_ci_upper",
    "intercept_ci_lower", "intercept_ci_upper", "ccc", "within_subject_cv",
    "wCV_log_percent", "RC_upper_percent", "RC_lower_percent", "SD_dln", "wSD_ln",
)

CONVENTIONS = """\
Conventions of the aggregation

1. Standard deviations. Every standard deviation over patients is the sample
   standard deviation (ddof = 1): Mean +- SD of values, the SD of the reference,
   the SD of the mask volume, *_std_GT, the SD of the absolute paired
   differences, and the log-based wCV and repeatability coefficient.
   Lin's CCC is defined through moments with 1/n and keeps that definition.
2. Pairing. The pipeline SUVmean is compared with the reader's SUVmean, the
   pipeline SUVmedian with the reader's SUVmean, the pipeline SUVmax with the
   reader's SUVmax. syngo.via VB60A gives no median for a VOI.
3. *_diff_GT. In the mean block it is the mean of (reader - pipeline), in the
   median and maximum blocks the mean of (pipeline - reader). *_std_GT is the
   sample SD (ddof = 1) of the difference, whose sign does not matter.
4. *_rel_mae is the MAE divided by the mean of the reader values, in percent.
5. The regression is pipeline on reader (scipy.stats.linregress(reader, pipeline)).
6. The confidence limits of the MAE, the slope and the intercept are percentile
   bootstraps over cases with 2000 draws and a fixed seed.
7. The ICC is ICC(2,1); its 95 % confidence limits are given to two decimals.
8. Paired tests. Choice of the reported test after section 2.8 of the
   manuscript: the paired t-test if the normality of the paired differences is
   supported by the Anderson-Darling test (p > alpha) and by the quantile-
   quantile plots, otherwise the Wilcoxon signed-rank test. The columns
   'reported p-value' and 'test used' carry the choice; both raw tests stay
   in the table next to it.
9. Anderson-Darling. The statistic is A^2 of the standardised differences, the
   p-value follows from the corrected statistic A^2 (1 + 0.75/n + 2.25/n^2)
   (D'Agostino and Stephens). The statistic is evaluated with log(F) and
   log(1 - F) directly; for a difference more than about seven standard
   deviations from the mean this differs from the numerically stable form in
   the fourth digit.
10. Estimator comparison (estimator_comparison_*.csv). The SUVmean and the SUVmedian
   are compared on their case-wise absolute errors against the same reference value,
   the reader's mean; the difference is the error of the SUVmean minus the error of
   the SUVmedian. Holm-Bonferroni over the three regions of a cohort and mask type.
"""


AGREEMENT_KINDS = (
    "statistical_agreement_dataframe",
    "statistical_agreement_dataframe_max",
    "statistical_agreement_dataframe_different_measurements",
    "statistical_agreement_dataframe_max_different_measurements",
)

_AGREEMENT_NAMES = (
    ("Aorta", "aorta"),
    ("Liver", "liver"),
    ("L3", "vertebrae_L3"),
    ("L3 no cortical bone", "l3 no cortical bone"),
    ("Liver postprocessed", "liver_postprocessed"),
    ("Aorta postprocessed heart height", "aorta_postprocessed_heart_height"),
)
# (label of the organ, region of the plain mask, region of the post-processed mask)
_PLAIN_VERSUS_PP = (
    ("aorta", "aorta", "aorta_postprocessed_heart_height", "heart height aorta ppp"),
    ("liver", "liver", "liver_postprocessed", "liver pp"),
    ("l3", "vertebrae_L3", "l3 no cortical bone", "l3 pp"),
)


# ============================================================
# STATISTICS TABLE
# ============================================================


def statistics_row_names() -> List[str]:
    """The 84 row names of the statistics table, in its order."""
    names = ["reference_based_mean", "reference_based_std_of_mean"]
    for prefix, _, _, short in BLOCKS:
        if short == "max":
            names += ["reference_based_max", "reference_based_std_of_max"]
        names += [f"{prefix}_{suffix}" for suffix in _BLOCK_SUFFIXES]
        names += [f"{short}_rel_mae", f"{short}_diff_GT", f"{short}_std_GT"]
        names += [f"{prefix}_icc", f"{prefix}_icc_ci_lower", f"{prefix}_icc_ci_upper"]
    names += ["mean_volume_ml", "std_volume_ml"]
    return names


def pipeline_values(region_rows: pd.DataFrame, column: str) -> np.ndarray:
    """The pipeline values of one region, one per case."""
    return region_rows[column].to_numpy(dtype=float)


def _child_seed(seed: int, *keys: int) -> int:
    """A reproducible seed per bootstrap, independent of the order they are drawn in."""
    return int(np.random.SeedSequence([seed, *keys]).generate_state(1)[0])


def block_metrics(reference: np.ndarray, pipeline: np.ndarray, short: str,
                  seed_mae: int, seed_regression: int, n_boot: int,
                  ddof: int) -> Dict[str, float]:
    """The 26 metrics of one block of one region, keyed by row suffix.

    ``ddof`` is the spread convention (:data:`SPREAD_DDOF`) and applies to the keys of
    :data:`SPREAD_BLOCK_KEYS`.
    """
    slope, intercept, correlation, _, _ = stats.linregress(reference, pipeline)
    absolute = np.abs(pipeline - reference)
    log_metrics = wcv_and_rc_log_percent(reference, pipeline)
    mae_low, mae_high = bootstrap_mae_ci(reference, pipeline, n_boot=n_boot, seed=seed_mae)
    (slope_low, slope_high), (intercept_low, intercept_high) = bootstrap_regression_ci(
        reference, pipeline, n_boot=n_boot, seed=seed_regression)
    icc = icc_2_1(reference, pipeline)
    difference = DIFF_GT_SIGN[short] * (pipeline - reference)
    return {
        "mean": float(pipeline.mean()),
        "std": float(pipeline.std(ddof=ddof)),
        "MAE": float(absolute.mean()),
        "MAE_ci_lower": mae_low,
        "MAE_ci_upper": mae_high,
        "absolut_diff_SD": float(absolute.std(ddof=1)),
        "correlation": float(correlation),
        "slope": float(slope),
        "intercept": float(intercept),
        "slope_ci_lower": slope_low,
        "slope_ci_upper": slope_high,
        "intercept_ci_lower": intercept_low,
        "intercept_ci_upper": intercept_high,
        "ccc": concordance_correlation_coefficient(reference, pipeline),
        "within_subject_cv": log_metrics["wCV_percent"],
        "wCV_log_percent": log_metrics["wCV_percent"],
        "RC_upper_percent": log_metrics["RC_upper_percent"],
        "RC_lower_percent": log_metrics["RC_lower_percent"],
        "SD_dln": log_metrics["SD_dln"],
        "wSD_ln": log_metrics["wSD_ln"],
        "_rel_mae": float(absolute.mean() / reference.mean() * 100.0),
        "_diff_GT": float(difference.mean()),
        "_std_GT": float(difference.std(ddof=ddof)),
        "_icc": icc.icc,
        "_icc_ci_lower": round(icc.ci_lower, 2),
        "_icc_ci_upper": round(icc.ci_upper, 2),
    }


def statistics_table(
    cohort_rows: pd.DataFrame,
    seed: int,
    cohort_index: int,
    n_boot: int = 2000,
    progress: Optional[Callable[[str], None]] = None,
    *,
    ddof: int,
) -> pd.DataFrame:
    """The statistics table for one cohort.

    ``cohort_rows`` is the part of the case-wise table of stage 3 that belongs to
    one cohort. The result has the 84 metric names down the index and the six
    regions across the columns. ``ddof`` is the spread convention (:data:`SPREAD_DDOF`).
    """
    if ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof!r}")
    names = statistics_row_names()
    table = pd.DataFrame(index=names, columns=[column for _, column in REGIONS], dtype=float)
    total = len(REGIONS) * len(BLOCKS)
    done = 0
    for region_index, (region, column) in enumerate(REGIONS):
        rows = cohort_rows[cohort_rows["region"] == region].sort_values("case")
        if rows.empty:
            raise ValueError(f"no rows for region {region!r}")
        table.loc["mean_volume_ml", column] = float(rows["volume_ml"].mean())
        table.loc["std_volume_ml", column] = float(rows["volume_ml"].std(ddof=ddof))
        reference_mean = rows["reference_mean"].to_numpy(dtype=float)
        reference_max = rows["reference_max"].to_numpy(dtype=float)
        table.loc["reference_based_mean", column] = float(reference_mean.mean())
        table.loc["reference_based_std_of_mean", column] = float(reference_mean.std(ddof=ddof))
        table.loc["reference_based_max", column] = float(reference_max.mean())
        table.loc["reference_based_std_of_max", column] = float(reference_max.std(ddof=ddof))
        for block_index, (prefix, pipeline_column, reader_column, short) in enumerate(BLOCKS):
            done += 1
            if progress:
                progress(f"  [{done:2d}/{total}] {region:33s} {prefix}")
            reference = rows[f"reference_{reader_column}"].to_numpy(dtype=float)
            pipeline = pipeline_values(rows, pipeline_column)
            metrics = block_metrics(
                reference, pipeline, short,
                seed_mae=_child_seed(seed, cohort_index, region_index, block_index, 0),
                seed_regression=_child_seed(seed, cohort_index, region_index, block_index, 1),
                n_boot=n_boot,
                ddof=ddof,
            )
            for key, value in metrics.items():
                if key in ("_rel_mae", "_diff_GT", "_std_GT"):
                    name = f"{short}{key}"          # mean_rel_mae, median_diff_GT, ...
                elif key.startswith("_icc"):
                    name = f"{prefix}{key}"         # mean_based_icc, ...
                else:
                    name = f"{prefix}_{key}"
                table.loc[name, column] = value
    if table.isna().any().any():
        missing = table.index[table.isna().any(axis=1)].tolist()
        raise ValueError(f"the table has unfilled rows: {missing}")
    return table


def bland_altman(reference, pipeline, ddof: int) -> Dict[str, float]:
    """Bias and limits of agreement of the Bland-Altman plots.

    The difference is ``reference - pipeline`` (the y axis "<region>_c - <region>_pp" of the
    figures, c the conventional reading), the x axis the mean of both. The limits are
    mean +- 1.96 SD of the difference; ``ddof`` is the spread convention (:data:`SPREAD_DDOF`).
    """
    reference = np.asarray(reference, dtype=np.float64).ravel()
    pipeline = np.asarray(pipeline, dtype=np.float64).ravel()
    if reference.shape != pipeline.shape or reference.size < 2:
        raise ValueError("Bland-Altman needs paired values")
    if ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof!r}")
    difference = reference - pipeline
    bias = float(difference.mean())
    sd = float(difference.std(ddof=ddof))
    return {"n": int(difference.size), "bias": bias, "sd": sd, "half_width": 1.96 * sd,
            "loa_lower": bias - 1.96 * sd, "loa_upper": bias + 1.96 * sd, "ddof": ddof}


# ============================================================
# PAIRED TESTS
# ============================================================


def normal_ad(values) -> Tuple[float, float, bool]:
    """Anderson-Darling test for normality: (A^2, p-value, used_stable_form).

    ``A^2`` is the uncorrected statistic of the standardised sample (sample SD,
    ddof = 1). The p-value follows from the corrected statistic
    ``A^2 (1 + 0.75/n + 2.25/n^2)`` with the piecewise formulae of D'Agostino and
    Stephens (1986). The statistic is evaluated with
    ``log(F(z))`` and ``log(1 - F(z))``. If that leaves the finite range -- a
    difference beyond about 8.3 standard deviations, which the sample size makes
    barely possible -- the numerically stable ``logcdf``/``logsf`` form is used
    and the third return value says so.
    """
    x = np.sort(np.asarray(values, dtype=np.float64).ravel())
    n = x.size
    if n < 8:
        raise ValueError("the Anderson-Darling test needs at least 8 values")
    z = (x - x.mean()) / x.std(ddof=1)
    weights = (2.0 * np.arange(1, n + 1) - 1.0) / n
    cdf = stats.norm.cdf(z)
    with np.errstate(divide="ignore"):
        terms = np.log(cdf) + np.log(1.0 - cdf[::-1])
    stable = not np.isfinite(terms).all()
    if stable:
        terms = stats.norm.logcdf(z) + stats.norm.logsf(z[::-1])
    a2 = float(-n - np.sum(weights * terms))
    return a2, ad_p_value(a2, n), stable


def ad_p_value(a2: float, n: int) -> float:
    """p-value of the Anderson-Darling normality test from ``A^2`` and the sample size.

    Piecewise formulae of D'Agostino and Stephens (1986) applied to the corrected
    statistic ``A^2 (1 + 0.75/n + 2.25/n^2)``.
    """
    a2_corrected = a2 * (1.0 + 0.75 / n + 2.25 / n ** 2)
    if a2_corrected >= 0.6:
        p = np.exp(1.2937 - 5.709 * a2_corrected + 0.0186 * a2_corrected ** 2)
    elif a2_corrected >= 0.34:
        p = np.exp(0.9177 - 4.279 * a2_corrected - 1.38 * a2_corrected ** 2)
    elif a2_corrected > 0.2:
        p = 1.0 - np.exp(-8.318 + 42.796 * a2_corrected - 59.938 * a2_corrected ** 2)
    else:
        p = 1.0 - np.exp(-13.436 + 101.14 * a2_corrected - 223.73 * a2_corrected ** 2)
    return float(p)


def significance_label(p: float) -> str:
    """The star notation of the tables, e.g. ``** (p=0.009719)``."""
    if p < 1e-4:
        return "*** (p<1e-4)"
    if p < 0.001:
        stars = "***"
    elif p < 0.01:
        stars = "**"
    elif p < 0.05:
        stars = "*"
    else:
        stars = "n.s."
    return f"{stars} (p={p:.4g})"


def paired_agreement_row(first, second, alpha: float = 0.05) -> Dict[str, object]:
    """One row of an agreement table: both paired tests, the normality check, the choice.

    The differences are ``first - second``. The reported test is the paired
    t-test if the Anderson-Darling test does not reject normality of the
    differences at ``alpha``, otherwise the Wilcoxon signed-rank test.
    """
    first = np.asarray(first, dtype=np.float64).ravel()
    second = np.asarray(second, dtype=np.float64).ravel()
    if first.shape != second.shape:
        raise ValueError("the two samples must be paired")
    difference = first - second
    t_p = float(stats.ttest_rel(first, second).pvalue)
    w_p = float(stats.wilcoxon(difference).pvalue)
    a2, ad_p, _ = normal_ad(difference)
    normal = bool(ad_p > alpha)
    return {
        "n (paired)": int(first.size),
        "Paired t-test p": t_p,
        "Paired t-test interpretation": significance_label(t_p),
        "Wilcoxon signed-rank p": w_p,
        "Wilcoxon interpretation": significance_label(w_p),
        "AD statistic (diff)": a2,
        "AD p-value (diff)": ad_p,
        "Normality ok (diff) @ alpha": normal,
        "reported p-value": t_p if normal else w_p,
        "test used": "paired t-test" if normal else "Wilcoxon signed-rank test",
    }


def _paired_values(rows: pd.DataFrame, region: str, column: str) -> Tuple[np.ndarray, pd.Series]:
    part = rows[rows["region"] == region].sort_values("case")
    return pipeline_values(part, column), part["case"]


def agreement_table(
    kind: str,
    cohort_rows: pd.DataFrame,
    alpha: float = 0.05,
    differences: Optional[Dict[str, np.ndarray]] = None,
) -> pd.DataFrame:
    """One of the four agreement tables for one cohort.

    ``kind`` is one of :data:`AGREEMENT_KINDS`.
    If ``differences`` is a dict it is filled with the paired differences of
    every row, keyed by the row label, for the quantile-quantile plots.
    """
    if kind not in AGREEMENT_KINDS:
        raise ValueError(f"unknown table {kind!r}")
    rows: Dict[str, Dict[str, object]] = {}

    def add(label: str, first: np.ndarray, second: np.ndarray) -> None:
        rows[label] = paired_agreement_row(first, second, alpha)
        if differences is not None:
            differences[label] = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)

    if kind == "statistical_agreement_dataframe":
        for name, region in _AGREEMENT_NAMES:
            reference = cohort_rows[cohort_rows["region"] == region].sort_values("case")[
                "reference_mean"].to_numpy(dtype=float)
            for metric in ("median", "mean"):
                values, _ = _paired_values(cohort_rows, region, metric)
                add(f"{name} {metric.capitalize()} vs validation_mean", values, reference)
    elif kind == "statistical_agreement_dataframe_max":
        for name, region in _AGREEMENT_NAMES:
            reference = cohort_rows[cohort_rows["region"] == region].sort_values("case")[
                "reference_max"].to_numpy(dtype=float)
            values, _ = _paired_values(cohort_rows, region, "max")
            add(f"{name} Max vs validation_max", values, reference)
    else:
        metrics = ("median", "mean") if kind == AGREEMENT_KINDS[2] else ("max",)
        for organ, plain, processed, tail in _PLAIN_VERSUS_PP:
            for metric in metrics:
                first, cases_first = _paired_values(cohort_rows, plain, metric)
                second, cases_second = _paired_values(cohort_rows, processed, metric)
                if not cases_first.reset_index(drop=True).equals(cases_second.reset_index(drop=True)):
                    raise ValueError(f"the cases of {plain} and {processed} do not match")
                add(f"{metric.capitalize()} plain {organ} vs {tail}", first, second)
    return pd.DataFrame.from_dict(rows, orient="index")


# ============================================================
# ESTIMATOR COMPARISON
# ============================================================

# The pair of estimators compared (section 2.8): SUVmean against SUVmedian, both against
# the reader's mean. The label of a row is "<first> vs <second>" and the paired
# differences are first - second, in this order.
ESTIMATOR_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("mean", "median"),
)

# The two families of the multiplicity correction: the three post-processed regions and
# the three plain ones, three regions times one pair = three comparisons each.
ESTIMATOR_HOLM_FAMILIES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("post-processed", ("aorta_postprocessed_heart_height", "liver_postprocessed", "l3 no cortical bone")),
    ("plain", ("aorta", "liver", "vertebrae_L3")),
)


def holm_adjust(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values, in the order of the input.

    The smallest of m p-values is multiplied by m, the next by m - 1, and so on down
    to 1. The running maximum keeps the adjusted values in the order of the raw ones,
    and 1 is the upper bound. Equal p-values get equal adjusted values.
    """
    p = np.asarray(p_values, dtype=np.float64).ravel()
    if p.size == 0 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("the Holm adjustment needs finite p-values between 0 and 1")
    order = np.argsort(p, kind="stable")
    factors = p.size - np.arange(p.size)
    adjusted = np.minimum(1.0, np.maximum.accumulate(factors * p[order]))
    result = np.empty_like(p)
    result[order] = adjusted
    return result


def wilcoxon_details(difference) -> Dict[str, float]:
    """The signed-rank statistics behind the Wilcoxon p-value of :func:`paired_agreement_row`.

    Zero differences are dropped (``zero_method="wilcox"``, the default of
    ``scipy.stats.wilcoxon``); tied absolute differences get their mean rank. ``W+`` is the
    rank sum of the positive differences, ``W-`` that of the negative ones, ``W`` the
    smaller of the two (the two-sided statistic), and ``z`` the normal approximation of ``W``
    with the tie correction (never positive, since ``W`` is the smaller sum), the one from
    which the p-value is computed for more than 50 pairs.
    """
    difference = np.asarray(difference, dtype=np.float64).ravel()
    nonzero = difference[difference != 0]
    ranks = stats.rankdata(np.abs(nonzero))
    w_plus = float(ranks[nonzero > 0].sum())
    w_minus = float(ranks[nonzero < 0].sum())
    z = float(stats.wilcoxon(difference, method="approx").zstatistic)
    return {"Wilcoxon W": min(w_plus, w_minus), "Wilcoxon W+": w_plus, "Wilcoxon W-": w_minus,
            "Wilcoxon z": z, "n nonzero differences": int(nonzero.size)}


def estimator_comparison_table(
    cohort_rows: pd.DataFrame,
    alpha: float = 0.05,
    differences: Optional[Dict[str, np.ndarray]] = None,
) -> pd.DataFrame:
    """SUVmean and SUVmedian of the pipeline compared with each other, for one cohort.

    For each of the six regions and the pair of :data:`ESTIMATOR_PAIRS` the case-wise
    absolute errors ``|pipeline - reader|`` of the two estimators are compared as a
    paired sample: 6 rows. The reader value is the one of :data:`BLOCKS` (the reader's
    mean for both), and the pipeline values come from :func:`pipeline_values`, as in every other table.
    ``same_reference`` is True where both estimators are held against the same reader value.

    Each row carries the columns of :func:`paired_agreement_row` unchanged (both tests,
    the Anderson-Darling values, the test chosen by the rule of section 2.8 and its
    ``reported p-value``); no test is chosen here. Next to them the signed-rank statistics
    of :func:`wilcoxon_details`, the median and the quartiles (``numpy.percentile``, linear)
    of the paired difference ``|error first| - |error second|`` and the mean absolute error
    of each estimator. ``p_holm`` is the Holm-Bonferroni adjustment of the reported p-values
    within the three comparisons of a family, see :data:`ESTIMATOR_HOLM_FAMILIES`. If
    ``differences`` is a dict it is filled with the paired differences of every row, keyed
    ``"<region> <first> vs <second>"``, for the quantile-quantile plots.
    """
    reader_of = {short: reader_column for _, _, reader_column, short in BLOCKS}
    rows: List[Dict[str, object]] = []
    for region, _ in REGIONS:
        part = cohort_rows[cohort_rows["region"] == region].sort_values("case")
        if part.empty:
            raise ValueError(f"no rows for region {region!r}")
        errors: Dict[str, np.ndarray] = {}
        for _, pipeline_column, reader_column, short in BLOCKS:
            reference = part[f"reference_{reader_column}"].to_numpy(dtype=float)
            errors[short] = np.abs(pipeline_values(part, pipeline_column) - reference)
        for first, second in ESTIMATOR_PAIRS:
            test = paired_agreement_row(errors[first], errors[second], alpha)
            n_paired = test.pop("n (paired)")
            difference = errors[first] - errors[second]
            rows.append({
                "region": region,
                "comparison": f"{first} vs {second}",
                "same_reference": reader_of[first] == reader_of[second],
                "n (paired)": n_paired,
                "median difference of the absolute errors": float(np.median(difference)),
                "Q1 difference of the absolute errors": float(np.percentile(difference, 25)),
                "Q3 difference of the absolute errors": float(np.percentile(difference, 75)),
                f"MAE SUV{first}": float(np.mean(errors[first])),
                f"MAE SUV{second}": float(np.mean(errors[second])),
                **test,
                **wilcoxon_details(difference),
            })
            if differences is not None:
                differences[f"{region} {first} vs {second}"] = errors[first] - errors[second]
    table = pd.DataFrame(rows)
    table["p_holm"] = np.nan
    for _, regions in ESTIMATOR_HOLM_FAMILIES:
        member = table["region"].isin(regions)
        table.loc[member, "p_holm"] = holm_adjust(table.loc[member, "reported p-value"])
    if table["p_holm"].isna().any():
        raise ValueError("a region belongs to no family of the multiplicity correction")
    return table
