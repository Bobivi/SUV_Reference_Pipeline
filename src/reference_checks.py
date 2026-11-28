"""Plausibility checks of the reader measurements.

Pure functions: they take the long-format reference table and return the rows
that violate a check. They read no file and write no file.

1. :func:`mean_above_max` -- a mean cannot exceed the maximum of the same VOI.
2. :func:`organ_carries_other_organs_value` -- two organs of one case must not
   carry the identical value; it catches a value copied into the field of
   another organ. A wrong value that matches no organ is not caught.

The input columns are ``dataset``, ``case``, ``region_base`` (``liver``,
``aorta``, ``vertebra_L3``), ``reader_metric`` (``mean`` or ``max``) and
``value``. Rows with a missing value are ignored, they are a completeness
question and not a plausibility one.
"""

from __future__ import annotations

import pandas as pd

__all__ = [
    "FINDING_COLUMNS",
    "mean_above_max",
    "organ_carries_other_organs_value",
    "run_all_checks",
    "split_confirmed",
]

FINDING_COLUMNS = ["check", "dataset", "case", "region_base", "reader_metric", "detail"]

# Pairs of organs whose values must differ within one case.
_ORGAN_PAIRS = (("liver", "vertebra_L3"), ("liver", "aorta"), ("aorta", "vertebra_L3"))


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=FINDING_COLUMNS)


def mean_above_max(reference: pd.DataFrame) -> pd.DataFrame:
    """Rows where the reader's SUVmean exceeds the reader's SUVmax of the same VOI."""
    wide = reference.pivot_table(
        index=["dataset", "case", "region_base"], columns="reader_metric",
        values="value", aggfunc="first",
    ).reset_index()
    if not {"mean", "max"} <= set(wide.columns):
        return _empty()
    bad = wide[wide["mean"] > wide["max"]]
    return pd.DataFrame(
        {
            "check": "mean > max",
            "dataset": bad["dataset"],
            "case": bad["case"],
            "region_base": bad["region_base"],
            "reader_metric": "mean",
            "detail": [f"mean {m:.2f} > max {x:.2f}" for m, x in zip(bad["mean"], bad["max"])],
        }
    ).reset_index(drop=True)[FINDING_COLUMNS]


def organ_carries_other_organs_value(reference: pd.DataFrame) -> pd.DataFrame:
    """Rows where two organs of the same case carry the identical value for one metric."""
    findings = []
    for metric in ("mean", "max"):
        subset = reference[reference["reader_metric"] == metric]
        if subset.empty:
            continue
        table = subset.pivot_table(
            index=["dataset", "case"], columns="region_base", values="value", aggfunc="first")
        for first, second in _ORGAN_PAIRS:
            if first not in table.columns or second not in table.columns:
                continue
            for (dataset, case), row in table.iterrows():
                if pd.notna(row[first]) and row[first] == row[second]:
                    findings.append({
                        "check": f"{first} == {second} ({metric})",
                        "dataset": dataset,
                        "case": case,
                        "region_base": second,
                        "reader_metric": metric,
                        "detail": f"both {row[first]:.2f} -- suspected copied value",
                    })
    if not findings:
        return _empty()
    return pd.DataFrame(findings)[FINDING_COLUMNS]


def run_all_checks(reference: pd.DataFrame) -> pd.DataFrame:
    """Both checks, findings stacked. An empty frame means: nothing to report.

    Strict: nothing is filtered. Use :func:`split_confirmed` to set aside the
    findings that were checked against the primary source.
    """
    parts = [mean_above_max(reference), organ_carries_other_organs_value(reference)]
    parts = [part for part in parts if not part.empty]
    if not parts:
        return _empty()
    return pd.concat(parts, ignore_index=True)


def split_confirmed(findings: pd.DataFrame, confirmed=()):
    """Split findings into (open, confirmed). Only exact matches count as confirmed.

    ``confirmed`` lists (dataset, case, check) of findings that were traced to the primary
    source and are genuine coincidences, not copied values; any other finding stays open.
    """
    if findings.empty:
        return findings, findings
    keys = list(zip(findings["dataset"], findings["case"], findings["check"]))
    is_confirmed = pd.Series([key in set(confirmed) for key in keys], index=findings.index)
    return (findings[~is_confirmed].reset_index(drop=True),
            findings[is_confirmed].reset_index(drop=True))
