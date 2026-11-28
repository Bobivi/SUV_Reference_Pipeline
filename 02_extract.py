"""Stage 2 of the verification chain: biomarkers from frozen masks.

Reads, for every case of a run, the frozen TotalSegmentator mask
(``output.nii``), the CT and the resampled SUV image, applies the
post-processing of ``src/postprocessing.py`` and writes one row per case and
region.

No command line arguments. Open the file, adjust CONFIG, press F5.

One path: the parameters of ``config/final_parameters.yaml``, the aorta with
the tau set there and the statistics taken from the mask that is also saved.
The output files carry the label ``revision`` (``biomarker_revision.csv``).
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from typing import Dict, List, Optional

# ============================================================
# CONFIG
# ============================================================

CONFIG = {
    # --- root -----------------------------------------------------------
    # Root folder of the local holdings: the image data and the stage outputs.
    # Every path of this block that is not absolute is read relative to it.
    # None: relative to the working directory.
    "root": None,

    # --- the two runs -------------------------------------------------
    # The paths are placeholders; put the folders of your cohorts here. Expected layout,
    # one <cohort> folder per run with an "outputs" folder inside:
    #   "cases":       <cohort>/outputs/<segmentations>/<case>/<visit>/TotalSegmentatorResults/output.nii
    #   "conversions": <cohort>/outputs/<conversions>/<case>/<visit>/{CT_niftii, PET_SUV_interpolated, ...}
    # The case folders and the conversion folders of a run share the <cohort>/outputs parent;
    # the two runs lie in different <cohort> folders.
    "runs": {
        "training": {
            "cases":       "training_cohort/outputs/segmentations",
            "conversions": "training_cohort/outputs/conversions",
        },
        "test": {
            "cases":       "test_cohort/outputs/segmentations",
            "conversions": "test_cohort/outputs/conversions",
        },
    },

    # Restrict to these runs. [] means all of them.
    "only_runs": [],
    # Restrict to these case names, for a quick trial. [] means all of them.
    "only_cases": [],
    # Stop after this many cases per run. 0 means no limit.
    "max_cases_per_run": 0,

    # --- output -------------------------------------------------------
    "output_dir": "output/stage2",

    # --- parameters ---------------------------------------------------
    "parameter_file": "config/final_parameters.yaml",

    # --- resume ---------------------------------------------------------
    # Per case results are cached as JSON and reused on a restart.
    "cache_per_case": True,
    "recompute": False,          # True ignores the cache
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


for _run in CONFIG["runs"].values():
    for _key in ("cases", "conversions"):
        _run[_key] = _under_root(_run[_key])
CONFIG["output_dir"] = _under_root(CONFIG["output_dir"])

import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402

from extraction import (                                  # noqa: E402
    DEFAULT_INTERPOLATOR,
    extract_case,
    interpolator_from_name,
    load_volume,
    resample_pet_to_segmentation_grid,
    voxel_volume_from_nifti,
)

# The label of the output files and of the column "mode" of the table.
LABEL = "revision"


# ============================================================
# HELPERS
# ============================================================


def load_parameters(path: str) -> Dict[str, object]:
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def pipeline_parameters(config_yaml: Dict[str, object]) -> Dict[str, object]:
    """The postprocessing block of the parameter file, as the pipeline uses it."""
    import copy

    return copy.deepcopy(config_yaml["postprocessing"])


def resampling_interpolator(config_yaml: Dict[str, object]) -> str:
    """The interpolation kernel of ``resampling.interpolator`` in the parameter file, checked.

    It is used where a case has no frozen resampled PET and the PET is brought onto the CT grid here. A missing
    key or an unknown value stops the run before the first case, with the allowed values in the message.
    """
    try:
        name = config_yaml["resampling"]["interpolator"]
    except (KeyError, TypeError):
        raise SystemExit("ABORT: resampling.interpolator is missing from the parameter file") from None
    try:
        interpolator_from_name(name)
    except ValueError as error:
        raise SystemExit(f"ABORT: {error}") from None
    return name


def find_case_folders(cases_root: str) -> List[str]:
    """Case names of a run, sorted. Sorting is a determinism requirement."""
    if not os.path.isdir(cases_root):
        raise FileNotFoundError(f"case folder does not exist: {cases_root}")
    return sorted(
        name for name in os.listdir(cases_root)
        if os.path.isdir(os.path.join(cases_root, name))
    )


def _single_file(folder: str, suffixes) -> Optional[str]:
    if not os.path.isdir(folder):
        return None
    for suffix in suffixes:
        hits = sorted(n for n in os.listdir(folder) if n.lower().endswith(suffix))
        if hits:
            return os.path.join(folder, hits[0])
    return None


# Where the CT NIfTI of a case can live, in order of preference. The two runs
# are not laid out identically: the training run has "CT_niftii", the test run
# only has the copy under "TMTV_Net_Conversions\\CT". For a case where both
# exist they are byte identical -- verified on one case, same MD5, same
# affine, voxelwise maximum difference 0.0 -- so the fallback changes no
# number. Which folder was used is recorded per row in "ct_source_folder".
#
# The third folder is the output of 01_convert.py, <case>/<visit>/CT/<case>_CT.nii.gz. It comes
# last: where one of the two others exists, it is used, and the frozen runs never reach the third.
CT_FOLDERS = (
    os.path.join("CT_niftii"),
    os.path.join("TMTV_Net_Conversions", "CT"),
    os.path.join("CT"),
)


def visit_name(run: Dict[str, str], case: str) -> str:
    """The visit folder of a case: "Visit01" wherever there is one.

    01_convert.py writes the visit folder under the name it has in the DICOM tree. Where no
    "Visit01" exists, the one visit folder that is there is taken. With none or with several,
    "Visit01" stays, and the missing files are reported under that name.
    """
    found = set()
    for root in (run["cases"], run["conversions"]):
        folder = os.path.join(root, case)
        if os.path.isdir(os.path.join(folder, "Visit01")):
            return "Visit01"
        if os.path.isdir(folder):
            found |= {name for name in os.listdir(folder) if os.path.isdir(os.path.join(folder, name))}
    return next(iter(found)) if len(found) == 1 else "Visit01"


def case_paths(run: Dict[str, str], case: str) -> Dict[str, Optional[str]]:
    """The input paths of one case.

    ``rescaled_suv.nii.gz`` is preferred over ``rescaled_suv.nii``. Both exist
    in most case folders with different contents and different time stamps;
    the ``.nii.gz`` is the one the frozen runs wrote and read.
    """
    visit = visit_name(run, case)
    visit_cases = os.path.join(run["cases"], case, visit)
    visit_conv = os.path.join(run["conversions"], case, visit)

    ct_path = None
    for folder in CT_FOLDERS:
        ct_path = _single_file(os.path.join(visit_conv, folder), (".nii.gz", ".nii"))
        if ct_path is not None:
            break

    return {
        "segmentation": os.path.join(visit_cases, "TotalSegmentatorResults", "output.nii"),
        "ct": ct_path,
        "pet_resampled": _single_file(
            os.path.join(visit_conv, "PET_SUV_interpolated"), (".nii.gz",)
        ),
        # The SUV(bw) image on the PET grid: the frozen runs' "PET_SUV_niftii", else the output of
        # 01_convert.py, <case>/<visit>/PT/<case>_PT.nii.gz. Either goes through the resampling below.
        "pet_source": (_single_file(os.path.join(visit_conv, "PET_SUV_niftii"), ("suv.nii.gz",))
                       or _single_file(os.path.join(visit_conv, "PT"), ("_pt.nii.gz",))),
    }


def process_case(run: Dict[str, str], case: str, parameters: Dict[str, object],
                 interpolator: str = DEFAULT_INTERPOLATOR) -> List[Dict]:
    paths = case_paths(run, case)
    if not os.path.isfile(paths["segmentation"]):
        raise FileNotFoundError(f"no frozen mask: {paths['segmentation']}")
    if paths["ct"] is None:
        searched = ", ".join(CT_FOLDERS)
        raise FileNotFoundError(
            f"no CT NIfTI for {case}; searched under {visit_name(run, case)}\\{{{searched}}}"
        )

    segmentation = load_volume(paths["segmentation"])
    ct_image = load_volume(paths["ct"])

    if paths["pet_resampled"] is not None:
        pet_image = load_volume(paths["pet_resampled"])
    elif paths["pet_source"] is not None:
        pet_image = resample_pet_to_segmentation_grid(
            paths["pet_source"], paths["segmentation"], interpolator=interpolator
        ).astype(np.float64)
    else:
        raise FileNotFoundError(f"no PET image for {case}")

    voxel_volume = voxel_volume_from_nifti(paths["segmentation"])
    rows = extract_case(segmentation, pet_image, ct_image, voxel_volume, parameters)
    ct_folder = os.path.basename(os.path.dirname(paths["ct"]))
    for row in rows:
        row["voxel_volume_mm3"] = voxel_volume
        row["pet_source_file"] = os.path.basename(paths["pet_resampled"] or paths["pet_source"])
        row["ct_source_folder"] = ct_folder
    return rows


def parameter_fingerprint(parameters: Dict[str, object],
                          interpolator: str = DEFAULT_INTERPOLATOR) -> str:
    """Short hash of the effective post-processing parameters.

    It goes into the cache path, and that is not a nicety. Without it,
    changing tau in ``config/final_parameters.yaml`` and re-running
    silently returns the previous results: the cache key would be the
    case name alone, the files are there, and nothing in the output says the
    numbers belong to a parameter set that no longer exists.

    The interpolation kernel enters only when it is not the default, so that
    the fingerprint of the default setting stays that of the post-processing
    parameters alone.
    """
    import hashlib

    payload = parameters if interpolator == DEFAULT_INTERPOLATOR else {
        "postprocessing": parameters, "resampling_interpolator": interpolator}
    canonical = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def run_stage(label: str, parameters: Dict[str, object], output_root: str,
              cache_parent: Optional[str] = None, interpolator: str = DEFAULT_INTERPOLATOR):
    """Returns (frame, failures). A case that raised is a failure, not a gap.

    ``label`` names the output (cache folder, column "mode", failures file); ``cache_parent`` is the folder
    holding the per-case cache, by default ``<output_root>/cache``; ``interpolator`` is the kernel of
    ``resampling.interpolator``, used where a case has no frozen resampled PET.
    """
    fingerprint = parameter_fingerprint(parameters, interpolator)
    parent = cache_parent or os.path.join(output_root, "cache")
    cache_root = os.path.join(parent, f"{label}-{fingerprint}")
    os.makedirs(cache_root, exist_ok=True)

    aorta = parameters["aorta"]
    print(f"  Parameter: aorta tau={aorta['tau']}, "
          f"ventral_correction={aorta['ventral_correction']}; "
          f"liver tau={parameters['liver']['tau']}; "
          f"l3 tau={parameters['l3']['tau']}, hu={parameters['l3']['hu_cutoff']}")
    print(f"  Parameter fingerprint: {fingerprint}  (cache: {cache_root})")

    # Leftover caches from an earlier parameter set are not deleted -- they may
    # still be wanted -- but they are named, so nobody mistakes the folder for
    # the current run.
    stale = [name for name in sorted(os.listdir(parent))
             if name.startswith(f"{label}-") and not name.endswith(fingerprint)]
    if stale:
        print(f"  Note: {len(stale)} cache folders from earlier parameter sets: "
              + ", ".join(stale))

    run_names = CONFIG["only_runs"] or list(CONFIG["runs"])
    records: List[Dict] = []
    failures: List[Dict] = []

    for run_name in run_names:
        run = CONFIG["runs"][run_name]
        cases = find_case_folders(run["cases"])
        if CONFIG["only_cases"]:
            cases = [c for c in cases if c in CONFIG["only_cases"]]
        if CONFIG["max_cases_per_run"]:
            cases = cases[: CONFIG["max_cases_per_run"]]

        print(f"\n[{label}] run {run_name}: {len(cases)} cases")
        for index, case in enumerate(cases, start=1):
            cache_file = os.path.join(cache_root, f"{run_name}__{case}.json")
            started = time.time()
            if CONFIG["cache_per_case"] and not CONFIG["recompute"] and os.path.isfile(cache_file):
                with open(cache_file, "r", encoding="utf-8") as handle:
                    rows = json.load(handle)
                source = "cache"
            else:
                try:
                    rows = process_case(run, case, parameters, interpolator)
                except Exception as exc:  # noqa: BLE001 - one bad case must not stop the run
                    failures.append({"run": run_name, "case": case, "error": repr(exc)})
                    print(f"  {index:3d}/{len(cases)}  {case}  FAILED  {exc}")
                    # A missing file is a data problem and its message says
                    # everything; a traceback per case would bury the progress
                    # output. Anything else is a code problem and gets one.
                    if not isinstance(exc, FileNotFoundError):
                        traceback.print_exc()
                    continue
                if CONFIG["cache_per_case"]:
                    with open(cache_file, "w", encoding="utf-8") as handle:
                        json.dump(rows, handle, indent=1)
                source = "computed"

            for row in rows:
                row = dict(row)
                row.update({"dataset": run_name, "case": case, "mode": label,
                            "parameter_fingerprint": fingerprint})
                records.append(row)
            print(f"  {index:3d}/{len(cases)}  {case}  ok ({source}, {time.time() - started:.1f} s)")

    frame = pd.DataFrame(records)
    if failures:
        pd.DataFrame(failures).to_csv(
            os.path.join(output_root, f"failures_{label}.csv"), index=False, encoding="utf-8"
        )
        print(f"\n  {len(failures)} cases failed, see failures_{label}.csv")
    return frame, failures


# ============================================================
# VERIFICATION
# ============================================================
# MAIN
# ============================================================


def main() -> int:
    config_yaml = load_parameters(CONFIG["parameter_file"])
    output_root = CONFIG["output_dir"]
    os.makedirs(output_root, exist_ok=True)

    # A restricted run is a trial. Say so once, loudly, at the top.
    restricted = bool(CONFIG["only_runs"] or CONFIG["only_cases"]
                      or CONFIG["max_cases_per_run"])
    if restricted:
        print("!" * 72)
        print("  PARTIAL RUN -- the case selection is restricted:")
        if CONFIG["only_runs"]:
            print(f"    only_runs          = {CONFIG['only_runs']}")
        if CONFIG["only_cases"]:
            print(f"    only_cases         = {CONFIG['only_cases']}")
        if CONFIG["max_cases_per_run"]:
            print(f"    max_cases_per_run  = {CONFIG['max_cases_per_run']}")
        print("  This is a trial run, not a full run.")
        print("!" * 72)

    frame, exit_code = run_extraction(LABEL, pipeline_parameters(config_yaml), config_yaml, output_root)
    return exit_code


def run_extraction(label: str, parameters: Dict[str, object], config_yaml: Dict[str, object],
                   output_root: str, cache_parent: Optional[str] = None):
    """One parameter set, from the frozen masks to the table ``biomarker_<label>.csv``.

    Returns (frame, exit_code); the exit code is 1 when no case was processed or a case aborted.
    """
    interpolator = resampling_interpolator(config_yaml)
    print("=" * 72)
    print(f"  Stage 2, {label}")
    print("=" * 72)
    frame, failures = run_stage(label, parameters, output_root, cache_parent, interpolator)
    if frame.empty:
        print("no cases processed")
        return frame, 1

    table_path = os.path.join(output_root, f"biomarker_{label}.csv")
    frame.to_csv(table_path, index=False, encoding="utf-8", float_format="%.12g")
    print(f"\nTable: {table_path}  ({len(frame)} rows)")
    if failures:
        print(f"\n[{label}] FAILED: {len(failures)} cases aborted")
        return frame, 1
    return frame, 0


if __name__ == "__main__":
    sys.exit(main())
