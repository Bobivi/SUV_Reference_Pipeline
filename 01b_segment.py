"""Stage 1b: segment the CT images with TotalSegmentator, at the pinned version only.

Reads the CT NIfTI that ``01_convert.py`` wrote for each case, runs TotalSegmentator on
it and writes ``output.nii`` (one multilabel image) and ``preview_total.png`` into
``<results_dir>/<case>/<visit>/TotalSegmentatorResults``, the layout the later stages read.

Before anything else the installed TotalSegmentator is compared with
``segmentation.version`` in ``config/final_parameters.yaml``. A different version, or none,
stops the whole run; it is not a failure of one case. A case that fails for another reason
is named in the log and in ``failures.csv`` and the run goes on; the exit code is 1 then.

This step is not part of the verification chain. The frozen ``output.nii`` files stay the
input of stages 2 to 4: TotalSegmentator is deterministic only at a pinned version, and the
same masks on other hardware or with other drivers are not guaranteed.

No command line arguments. Open the file, adjust CONFIG, press F5.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
import traceback

# ============================================================
# CONFIG
# ============================================================

CONFIG = {
    # Root folder of the local holdings. Every path of this block that is not absolute
    # is read relative to it. None: relative to the working directory.
    "root": None,

    # The output of 01_convert.py: <case>/<visit>/CT/<case>_CT.nii.gz
    "conversion_dir": "output/conversion",
    # Where the results go: <case>/<visit>/TotalSegmentatorResults/output.nii
    "results_dir": "output/segmentation",

    "parameter_file": "config/final_parameters.yaml",

    # Restrict to these case names, for a quick trial. [] means all of them.
    "only_cases": [],
    # Stop after this many cases. 0 means no limit.
    "max_cases": 0,

    # The preview image as the frozen runs made it. It needs the plotting libraries of the
    # segmentation environment (see the Dockerfile).
    "preview": True,

    # A case with an output.nii is left alone. True runs it again.
    "recompute": False,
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


import segmentation                                        # noqa: E402
from dicom_conversion import nifti_name                    # noqa: E402


def log(message: str) -> None:
    print(message, flush=True)


def find_ct_images(conversion_dir: str):
    """(case, visit, path of the CT NIfTI) for every case that has one, sorted."""
    found = []
    for case in sorted(os.listdir(conversion_dir)):
        case_dir = os.path.join(conversion_dir, case)
        if not os.path.isdir(case_dir):
            continue
        for visit in sorted(os.listdir(case_dir)):
            path = os.path.join(case_dir, visit, "CT", nifti_name(case, "CT"))
            if os.path.isfile(path):
                found.append((case, visit, path))
    return found


def main() -> int:
    expected = segmentation.pinned_version(os.path.join(_HERE, CONFIG["parameter_file"]))
    try:
        segmentation.require_pinned_version(expected, segmentation.installed_version())
    except segmentation.SegmentationVersionError as error:
        log(f"STOPPED: {error}")
        return 2
    log(f"TotalSegmentator {expected}, as pinned.")

    conversion_dir = _under_root(CONFIG["conversion_dir"])
    results_dir = _under_root(CONFIG["results_dir"])
    images = find_ct_images(conversion_dir)
    if CONFIG["only_cases"]:
        images = [item for item in images if item[0] in CONFIG["only_cases"]]
    if CONFIG["max_cases"]:
        images = images[: CONFIG["max_cases"]]
    log(f"{len(images)} CT images")

    failures = []
    for index, (case, visit, ct_path) in enumerate(images, start=1):
        started = time.time()
        results = os.path.join(results_dir, case, visit, "TotalSegmentatorResults")
        if os.path.isfile(os.path.join(results, "output.nii")) and not CONFIG["recompute"]:
            log(f"  {index:3d}/{len(images)}  {case}/{visit}  already segmented")
            continue
        try:
            segmentation.run_totalsegmentator(ct_path, results, expected, preview=CONFIG["preview"])
            with open(os.path.join(results, "run_info.json"), "w", encoding="utf-8") as handle:
                json.dump({"totalsegmentator": segmentation.installed_version(), "seconds": round(time.time() - started, 1)}, handle)
        except segmentation.SegmentationVersionError:
            raise
        except Exception as error:  # noqa: BLE001 - one case must not end the run; it is named below and in failures.csv
            failures.append({"case": case, "visit": visit, "error": type(error).__name__, "message": str(error)[:300]})
            log(f"  {index:3d}/{len(images)}  {case}/{visit}  FAILED  {type(error).__name__}: {error}")
            if not isinstance(error, segmentation.SegmentationError):
                traceback.print_exc()
            continue
        log(f"  {index:3d}/{len(images)}  {case}/{visit}  done ({time.time() - started:.0f} s)")

    if failures:
        os.makedirs(results_dir, exist_ok=True)
        with open(os.path.join(results_dir, "failures.csv"), "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["case", "visit", "error", "message"])
            writer.writeheader()
            writer.writerows(failures)
        log(f"{len(failures)} cases failed, see failures.csv")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
