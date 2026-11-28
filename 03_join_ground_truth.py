"""
03_join_ground_truth.py — stage 3 of the verification chain
============================================================

Puts the physicians' reference measurements next to the case-wise biomarker
table of stage 2.

One-way street. The script writes ONLY into its output folder:
never into the output files of the pipeline, never anywhere under the output
folders of the pipeline runs (CONFIG["protected_folder_names"]), never into the
reference file. So no run of the pipeline can overwrite reference values that
were worked in: they do not lie where a run writes.

Input
  data/reference_measurements.csv        (frozen, checksum)
  results/stage2/biomarker_revision.csv  (stage 2)
Output
  output/stage3/casewise_with_reference_revision.csv
  output/stage3/join_report_revision.md
  output/stage3/J1..J2_*.png

No command line arguments. CONFIG block below. Start with F5.
"""

from __future__ import annotations

import hashlib
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================================
# CONFIG
# ============================================================================

CONFIG = {
    # Root folder of the stage outputs. "biomarker_csv" and "output_dir" are read
    # relative to it unless they are absolute. None: relative to the working directory,
    # so start the script from the folder of the repository.
    "root": None,

    # Default: the stage 2 table that results/stage2/ ships.
    "biomarker_csv": "results/stage2/biomarker_revision.csv",

    # "reference_csv" is read relative to the folder of this script.
    "reference_csv": "data/reference_measurements.csv",

    # Checksum of the reference file. Leave it empty on the very first run, then
    # enter it from reference_measurements.sha256. If it does not match, the
    # script aborts -- an unnoticed change of the reference makes every regression
    # invisible. The value is kept together with reference_measurements.sha256.
    "reference_sha256":
        "d2de7347729a299fbe3809e69ec83e2bb9d3af9b343597b4ec85e94d6532d7f9",

    # Folder names under which this script never writes: the output folders of the pipeline
    # that a new run overwrites. Empty switches the guard off. Fill in when your own
    # pipeline outputs lie in a folder with a fixed name.
    "protected_folder_names": [],

    "output_dir": "output/stage3",

    # What the acceptance of this stage requires.
    "expected": {"rows": 894, "cases": 149},
}


_REPO = Path(__file__).resolve().parent


def _resolve(path, base):
    """A path of the CONFIG block: an absolute one stays, a relative one lies under base."""
    if path is None or base is None or Path(path).is_absolute():
        return path
    return str(Path(base) / path)


for _key in ("biomarker_csv", "output_dir"):
    CONFIG[_key] = _resolve(CONFIG[_key], CONFIG["root"])
CONFIG["reference_csv"] = _resolve(CONFIG["reference_csv"], _REPO)


# Which region of the biomarker table inherits the reference of which organ.
# The post-processed variants have no physician's measurement of their own.
REGION_TO_ORGAN = {
    "liver": "liver",
    "liver_postprocessed": "liver",
    "aorta": "aorta",
    "aorta_postprocessed_heart_height": "aorta",
    "vertebrae_L3": "vertebra_L3",
    "l3 no cortical bone": "vertebra_L3",
}

# The pairing pipeline figure <-> physician's figure. It belongs here and
# not in the aggregation: syngo.via VB60A reports only SUVmean and SUVmax for a
# VOI, there is no physician's SUVmedian. The pipeline SUVmedian is therefore
# checked against the physician's SUVmean. This pairing belongs in the legends
# of Table 2 and Figure 4.
PAIRING = {
    "mean": "mean",
    "median": "mean",
    "max": "max",
}


# ============================================================================


def log(*t):
    print(*t, flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def guard(target: Path, names=None) -> None:
    """Guard against overwriting the reference values.

    The output folder must not lie under a folder that a new run of the
    pipeline rewrites. Which folder names those are is set in
    CONFIG["protected_folder_names"] (or in ``names``); empty switches the
    guard off.
    """
    protected = {n.lower() for n in (CONFIG["protected_folder_names"] if names is None else names)}
    found = sorted(protected & {t.lower() for t in target.resolve().parts})
    if found:
        raise SystemExit(
            f"ABORT: the output folder lies under a protected folder ({', '.join(found)}). "
            "That is exactly the way in which reference values are overwritten by a new run. "
            "Choose a folder outside the pipeline outputs."
        )


def load_reference(cfg) -> pd.DataFrame:
    path = Path(cfg["reference_csv"])
    if not path.exists():
        raise SystemExit(f"ABORT: reference file missing: {path}\n"
                         "The frozen reference file belongs in the folder data/.")
    actual = sha256(path)
    expected = cfg["reference_sha256"].strip()
    if expected:
        if actual.lower() != expected.lower():
            raise SystemExit(
                "ABORT: checksum of the reference file does not match.\n"
                f"  expected {expected}\n  found    {actual}\n"
                "The reference is frozen. Either it was changed, "
                "or the checksum in the CONFIG block is out of date.")
        log("  checksum of the reference file matches.")
    else:
        log("  ! no checksum in the CONFIG block.")
        log(f"    Please enter: {actual}")
    df = pd.read_csv(path, dtype={"case": str}, float_precision="round_trip")
    df["case"] = df["case"].str.upper().str.strip()
    return df


def check_cohort(biomarker: pd.DataFrame, reference: pd.DataFrame) -> None:
    """Data set and reference source must belong together.

    The error this prevents: the reference is looked up by the case name, and
    a case of the test cohort could thus be looked for in the development
    reference -- or the other way round -- without anything showing. Here every
    case of stage 2 must stand in the reference in the same cohort, and it must
    not be listed there as excluded.
    """
    ref = reference[["case", "dataset", "used_in_analysis"]].drop_duplicates()
    if ref["case"].duplicated().any():
        raise SystemExit("ABORT: a case stands in the reference in two cohorts.")
    bio = biomarker[["case", "dataset"]].drop_duplicates()
    m = bio.merge(ref, on="case", how="left", suffixes=("_stage2", "_reference"))
    without = m[m["dataset_reference"].isna()]
    wrong = m[m["dataset_reference"].notna() & (m["dataset_stage2"] != m["dataset_reference"])]
    excluded = m[m["used_in_analysis"] == False]  # noqa: E712
    if len(without) or len(wrong) or len(excluded):
        raise SystemExit(
            "ABORT: stage 2 and the reference do not belong together.\n"
            f"  cases without a reference: {sorted(without['case'])}\n"
            f"  cases in the other cohort: {sorted(wrong['case'])}\n"
            f"  cases listed as excluded in the reference: "
            f"{sorted(excluded['case'])}")
    log(f"  cohort matches: {len(m)} cases, the same data set in stage 2 and the reference")


def join(biomarker: pd.DataFrame, reference: pd.DataFrame, cfg):
    reference = reference[reference["used_in_analysis"]]
    biomarker = biomarker.copy()
    biomarker["case"] = biomarker["case"].astype(str).str.upper().str.strip()
    biomarker["region_base"] = biomarker["region"].map(REGION_TO_ORGAN)

    without = sorted(set(biomarker.loc[biomarker["region_base"].isna(), "region"]))
    if without:
        log(f"  ! regions without an organ, they stay without a reference: {without}")

    wide = reference.pivot_table(index=["case", "region_base"],
                                 columns="reader_metric", values="value",
                                 aggfunc="first")
    wide.columns = [f"reference_{c}" for c in wide.columns]
    wide = wide.reset_index()

    joined = biomarker.merge(wide, on=["case", "region_base"], how="left")

    # The pairing explicitly as columns, so that the aggregation does not have to guess.
    for pipeline_metric, reference_metric in PAIRING.items():
        source = f"reference_{reference_metric}"
        if pipeline_metric in joined.columns and source in joined.columns:
            joined[f"paired_reference_for_{pipeline_metric}"] = joined[source]
            joined[f"difference_{pipeline_metric}"] = (
                joined[pipeline_metric] - joined[source])
    return joined


def plots(joined, output_dir: Path, label: str) -> None:
    regions = [r for r in REGION_TO_ORGAN if r in set(joined["region"])]

    # J1: coverage of the join
    t = joined.assign(has=joined.get("reference_mean").notna()
                      if "reference_mean" in joined else False)
    table = t.pivot_table(index="region", columns="dataset", values="has",
                          aggfunc="sum").fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(table) + 2.4))
    data = table.to_numpy()
    image = ax.imshow(data, cmap="Blues", vmin=0, vmax=max(data.max(), 1))
    ax.set_xticks(range(table.shape[1])); ax.set_xticklabels(table.columns)
    ax.set_yticks(range(len(table))); ax.set_yticklabels(table.index, fontsize=8)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, str(data[i, j]), ha="center", va="center",
                    color="white" if data[i, j] > data.max() * .6 else "black")
    ax.set_title(f"J1 — cases with a reference value per region ({label})", fontsize=11)
    fig.colorbar(image, ax=ax, shrink=.7, label="cases")
    fig.tight_layout(); fig.savefig(output_dir / f"J1_coverage_{label}.png", dpi=160)
    plt.close(fig)

    # J2: scatter plots, pipeline against reference
    pairs = [(p, f"reference_{r}") for p, r in PAIRING.items()
             if p in joined.columns and f"reference_{r}" in joined.columns]
    if pairs and regions:
        fig, axes = plt.subplots(len(pairs), len(regions),
                                 figsize=(3.0 * len(regions), 3.0 * len(pairs)),
                                 squeeze=False)
        for i, (pipe, ref) in enumerate(pairs):
            for j, region in enumerate(regions):
                ax = axes[i][j]
                s = joined[joined["region"] == region].dropna(subset=[pipe, ref])
                if len(s) > 1:
                    ax.scatter(s[ref], s[pipe], s=9, color="#4878A8", alpha=.7)
                    lim = [0, float(max(s[ref].max(), s[pipe].max())) * 1.1]
                    ax.plot(lim, lim, color="grey", ls="--", lw=1)
                    mae = float(np.abs(s[pipe] - s[ref]).mean())
                    ax.set_title(f"{region}\n{pipe} · MAE {mae:.3f}", fontsize=7)
                else:
                    ax.set_title(f"{region}\n{pipe} · too few data", fontsize=7)
                ax.tick_params(labelsize=6); ax.grid(alpha=.25)
        fig.suptitle(f"J2 — pipeline against the physicians' reference ({label})", fontsize=12)
        fig.tight_layout()
        fig.savefig(output_dir / f"J2_scatter_{label}.png", dpi=160)
        plt.close(fig)

def write_report(output_dir: Path, label, joined, reference_sha, problems) -> None:
    missing = (joined["reference_mean"].isna().sum()
               if "reference_mean" in joined else -1)
    z = [f"# Stage 3 — join with the reference measurements ({label})\n",
         f"Run: {datetime.now():%Y-%m-%d %H:%M}\n",
         f"Reference file SHA-256: `{reference_sha}`\n",
         f"Acceptance: **{'passed' if not problems else 'FAILED'}**\n"]
    z += [f"- {p}" for p in problems]
    z += ["\n## 1. Extent\n",
          f"- Rows: **{len(joined)}**",
          f"- Cases: **{joined['case'].nunique()}**",
          f"- Regions: {joined['region'].nunique()}",
          f"- Rows without a reference value: **{missing}**",
          "\n## 2. Pairing of the metrics\n",
          "| Pipeline | physicians' reference |", "|---|---|"]
    for p, r in PAIRING.items():
        z.append(f"| SUV{p} | SUV{r} |")
    z.append("\nsyngo.via VB60A reports only SUVmean and SUVmax for a VOI. "
             "There is no physician's SUVmedian; the pipeline SUVmedian "
             "is checked against the physician's SUVmean. **This pairing "
             "belongs in the legends of Table 2 and Figure 4.**\n")
    z.append("\n## 3. Plots\n")
    for n in (f"J1_coverage_{label}.png", f"J2_scatter_{label}.png"):
        z.append(f"- `{n}`")
    z.append("\n## 4. What this script does not do\n")
    z.append("It does not write into the output files of the pipeline, not under "
             "their output folders and not into the reference file. Missing "
             "reference values are neither filled in nor guessed.\n")
    (output_dir / f"join_report_{label}.md").write_text("\n".join(z), encoding="utf-8")


def run(cfg, label: str, output_dir: Path, reference: pd.DataFrame,
        reference_sha: str) -> int:
    """From the stage 2 table to the report. Returns 1 if the acceptance fails.

    ``label`` only names the output files; ``reference`` is the reference table the values are paired with.
    """
    log("=" * 72)
    log(f"Stage 3 — join with the reference measurements ({label})")
    log("=" * 72)

    log("\n[1/4] Reference")
    log(f"  {len(reference)} values, {reference['case'].nunique()} cases")

    log("\n[2/4] Load the biomarker table")
    bio_path = Path(cfg["biomarker_csv"])
    if not bio_path.exists():
        raise SystemExit(f"ABORT: {bio_path} is missing. Run 02_extract.py first.")
    biomarker = pd.read_csv(bio_path, dtype={"case": str},
                            float_precision="round_trip")
    log(f"  {len(biomarker)} rows, {biomarker['case'].nunique()} cases")
    check_cohort(biomarker, reference)

    log("\n[3/4] Join")
    joined = join(biomarker, reference, cfg)
    if "reference_mean" in joined:
        log(f"  without a reference value: {int(joined['reference_mean'].isna().sum())} rows")

    # Acceptance.
    expected = cfg["expected"]
    problems = []
    if len(joined) != expected["rows"] or joined["case"].nunique() != expected["cases"]:
        problems.append(f"{len(joined)} rows and {joined['case'].nunique()} cases instead of "
                        f"{expected['rows']} and {expected['cases']}")
    for column in ("reference_mean", "reference_max"):
        if column not in joined or joined[column].isna().any():
            problems.append(f"rows without {column}")
    for p in problems:
        log(f"  ! {p}")

    log("\n[4/4] Write")
    target = output_dir / f"casewise_with_reference_{label}.csv"
    joined.to_csv(target, index=False, float_format="%.12g")
    log(f"  {target}")
    plots(joined, output_dir, label)
    write_report(output_dir, label, joined, reference_sha, problems)

    log("\n" + "=" * 72)
    log(f"Done. Report: {output_dir / f'join_report_{label}.md'}")
    log(f"[{label}] " + ("ACCEPTANCE PASSED" if not problems else "ACCEPTANCE FAILED"))
    log("=" * 72)
    return 1 if problems else 0


def main() -> int:
    cfg = CONFIG
    output_dir = Path(cfg["output_dir"])
    guard(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log("Load the reference file")
    reference = load_reference(cfg)
    reference_sha = sha256(Path(cfg["reference_csv"]))
    log(f"  {len(reference)} values, {reference['case'].nunique()} cases, "
        f"{int(reference['used_in_analysis'].sum())} values in the analysis")

    return run(cfg, "revision", output_dir, reference, reference_sha)


if __name__ == "__main__":
    sys.exit(main())
