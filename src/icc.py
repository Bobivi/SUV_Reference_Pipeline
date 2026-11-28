"""Intraclass correlation and concordance, without ``pingouin``.

``pingouin`` is licensed under GPL-3.0. Published together with Apache-2.0 code
it creates a copyleft conflict, and licensing the whole repository under
GPL-3.0 would restrict exactly the reuse that the code availability statement
is meant to enable. Quantile-quantile plots use ``scipy.stats.probplot``.

This module reimplements ICC(2,1) -- two-way random effects, absolute
agreement, single measurement -- with the same 95 percent confidence interval,
following McGraw and Wong (1996) and Shrout and Fleiss (1979). It reproduces
``pingouin.intraclass_corr`` to better than 1e-12 on random data; the check is
``run_tests.py::test_icc_matches_reference_values``, which compares against
values that were verified against pingouin 0.6.1 and then frozen.

Also here, because they belong to the same table and had no home of their own:
Lin's concordance correlation coefficient, the log-based within-subject
coefficient of variation and repeatability coefficient, and seeded bootstrap
confidence intervals.

This pipeline reports every SD over patients with ddof = 1 (04_aggregate.py reads
conventions.spread_over_patients and stops on any other value); the SDs inside the
CCC keep their 1/n definition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy import stats

__all__ = [
    "IccResult",
    "bootstrap_mae_ci",
    "bootstrap_regression_ci",
    "concordance_correlation_coefficient",
    "icc_2_1",
    "wcv_and_rc_log_percent",
]

@dataclass(frozen=True)
class IccResult:
    """ICC(2,1) with its confidence interval and the ANOVA it came from."""

    icc: float
    ci_lower: float
    ci_upper: float
    n_subjects: int
    n_raters: int
    ms_rows: float      # between subjects
    ms_columns: float   # between raters
    ms_error: float


def _two_way_anova(ratings: np.ndarray) -> Tuple[float, float, float, int, int]:
    """Mean squares of a two-way ANOVA without replication.

    ``ratings`` is (subjects, raters). Returns MS_rows, MS_columns, MS_error
    and the two counts.
    """
    ratings = np.asarray(ratings, dtype=np.float64)
    if ratings.ndim != 2:
        raise ValueError(f"expected a 2-D array of ratings, got shape {ratings.shape}")
    n, k = ratings.shape
    if n < 2 or k < 2:
        raise ValueError(f"need at least 2 subjects and 2 raters, got {n} and {k}")
    if not np.isfinite(ratings).all():
        raise ValueError("ratings contain NaN or infinity; drop incomplete pairs first")

    grand_mean = ratings.mean()
    subject_means = ratings.mean(axis=1)
    rater_means = ratings.mean(axis=0)

    ss_total = float(((ratings - grand_mean) ** 2).sum())
    ss_rows = float(k * ((subject_means - grand_mean) ** 2).sum())
    ss_columns = float(n * ((rater_means - grand_mean) ** 2).sum())
    ss_error = ss_total - ss_rows - ss_columns

    ms_rows = ss_rows / (n - 1)
    ms_columns = ss_columns / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    return ms_rows, ms_columns, ms_error, n, k


def icc_2_1(reference, prediction, alpha: float = 0.05) -> IccResult:
    """ICC(2,1): two-way random effects, absolute agreement, single measurement.

    ``reference`` and ``prediction`` are the paired measurements of one region.
    Pairs where either value is not finite are dropped, and the number of pairs
    actually used is reported in the result -- silently dropping them without
    saying how many would make the value uncomparable.

    The point estimate is

        ICC = (MSR - MSE) / (MSR + (k-1) MSE + k (MSC - MSE) / n)

    and the confidence interval follows McGraw and Wong (1996), table 7, which
    is what ``pingouin.intraclass_corr`` implements.
    """
    reference = np.asarray(reference, dtype=np.float64).ravel()
    prediction = np.asarray(prediction, dtype=np.float64).ravel()
    if reference.shape != prediction.shape:
        raise ValueError(
            f"reference has {reference.size} values, prediction {prediction.size}"
        )
    usable = np.isfinite(reference) & np.isfinite(prediction)
    ratings = np.column_stack([prediction[usable], reference[usable]])

    ms_rows, ms_columns, ms_error, n, k = _two_way_anova(ratings)

    if ms_error <= 0.0:
        # Every rater agrees exactly on every subject. The ANOVA has no
        # residual variance left, the F ratios are undefined, and the ICC is 1
        # by construction. Returning it explicitly is better than a
        # ZeroDivisionError three lines further down -- the case is degenerate,
        # not erroneous, and it does occur on synthetic test data.
        return IccResult(
            icc=1.0, ci_lower=1.0, ci_upper=1.0,
            n_subjects=n, n_raters=k,
            ms_rows=ms_rows, ms_columns=ms_columns, ms_error=ms_error,
        )

    denominator = ms_rows + (k - 1) * ms_error + k * (ms_columns - ms_error) / n
    icc = (ms_rows - ms_error) / denominator

    # Confidence interval. The degrees of freedom of the denominator are
    # themselves estimated, which is why v is not an integer.
    df_rows = n - 1
    df_error = (n - 1) * (k - 1)
    f_columns = ms_columns / ms_error

    numerator = df_error * (k * icc * f_columns + n * (1 + (k - 1) * icc) - k * icc) ** 2
    denominator_v = (
        df_rows * k ** 2 * icc ** 2 * f_columns ** 2
        + (n * (1 + (k - 1) * icc) - k * icc) ** 2
    )
    v = numerator / denominator_v

    f_upper = stats.f.ppf(1 - alpha / 2, df_rows, v)
    f_lower = stats.f.ppf(1 - alpha / 2, v, df_rows)

    ci_lower = (
        n * (ms_rows - f_upper * ms_error)
        / (f_upper * (k * ms_columns + (k * n - k - n) * ms_error) + n * ms_rows)
    )
    ci_upper = (
        n * (f_lower * ms_rows - ms_error)
        / (k * ms_columns + (k * n - k - n) * ms_error + n * f_lower * ms_rows)
    )

    return IccResult(
        icc=float(icc),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        n_subjects=n,
        n_raters=k,
        ms_rows=ms_rows,
        ms_columns=ms_columns,
        ms_error=ms_error,
    )


def concordance_correlation_coefficient(y_true, y_pred) -> float:
    """Lin's concordance correlation coefficient.

    With the 1/n moments of its definition. ``y_true`` is the reader measurement,
    ``y_pred`` the pipeline value; the order matters for the mean difference term.

    The ddof = 1 of the reported SDs (aggregation.SPREAD_DDOF) is a convention for
    reported SDs and would change the definition here, because the mean difference
    term does not scale with n / (n - 1).
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    correlation = float(np.corrcoef(y_true, y_pred)[0, 1])
    numerator = 2 * correlation * float(np.std(y_true)) * float(np.std(y_pred))
    denominator = (
        float(np.var(y_true)) + float(np.var(y_pred))
        + (float(np.mean(y_true)) - float(np.mean(y_pred))) ** 2
    )
    return numerator / denominator


def wcv_and_rc_log_percent(suv1, suv2, ddof: int = 1) -> dict:
    """Log-based within-subject CV and repeatability coefficient, in percent.

    ``suv1`` is the reader measurement, ``suv2`` the pipeline value.

        dln   = ln(suv2) - ln(suv1)
        wSDln = SD(dln) / sqrt(2)
        wCV%  = (exp(wSDln) - 1) * 100
        RC%   = (exp(+-1.96 * SD(dln)) - 1) * 100

    Note that the repeatability coefficient uses ``SD(dln)`` and **not**
    ``wSDln``, so it carries no factor sqrt(2). The limits are asymmetric and
    the lower one is negative.
    """
    suv1 = np.asarray(suv1, dtype=np.float64).ravel()
    suv2 = np.asarray(suv2, dtype=np.float64).ravel()
    if np.any(suv1 <= 0) or np.any(suv2 <= 0):
        raise ValueError("the log-based repeatability metrics need positive values")

    dln = np.log(suv2) - np.log(suv1)
    sd_dln = float(np.std(dln, ddof=ddof))
    wsd_ln = sd_dln / np.sqrt(2.0)
    return {
        "SD_dln": sd_dln,
        "wSD_ln": wsd_ln,
        "wCV_percent": (np.exp(wsd_ln) - 1.0) * 100.0,
        "RC_upper_percent": (np.exp(+1.96 * sd_dln) - 1.0) * 100.0,
        "RC_lower_percent": (np.exp(-1.96 * sd_dln) - 1.0) * 100.0,
    }


# ============================================================
# BOOTSTRAP -- seeded
# ============================================================
#
# The functions below take an explicit seed, so that every confidence interval is
# reproducible.


def bootstrap_mae_ci(
    reference,
    prediction,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: Optional[int] = 20260902,
) -> Tuple[float, float]:
    """Percentile bootstrap confidence interval of the mean absolute error."""
    reference = np.asarray(reference, dtype=np.float64).ravel()
    prediction = np.asarray(prediction, dtype=np.float64).ravel()
    differences = np.abs(reference - prediction)
    rng = np.random.default_rng(seed)
    draws = rng.choice(differences, size=(n_boot, differences.size), replace=True)
    means = draws.mean(axis=1)
    return (
        float(np.percentile(means, 100 * alpha / 2)),
        float(np.percentile(means, 100 * (1 - alpha / 2))),
    )


def bootstrap_regression_ci(
    x,
    y,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: Optional[int] = 20260902,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Paired percentile bootstrap for the slope and intercept.

    ``x`` is the reader measurement and ``y`` the pipeline value -- the call
    order of ``scipy.stats.linregress``, so the regression is pipeline on reader,
    not the other way round.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    rng = np.random.default_rng(seed)
    n = x.size
    slopes = np.empty(n_boot)
    intercepts = np.empty(n_boot)
    for index in range(n_boot):
        picked = rng.integers(0, n, size=n)
        fit = stats.linregress(x[picked], y[picked])
        slopes[index] = fit.slope
        intercepts[index] = fit.intercept
    return (
        (float(np.percentile(slopes, 100 * alpha / 2)),
         float(np.percentile(slopes, 100 * (1 - alpha / 2)))),
        (float(np.percentile(intercepts, 100 * alpha / 2)),
         float(np.percentile(intercepts, 100 * (1 - alpha / 2)))),
    )
