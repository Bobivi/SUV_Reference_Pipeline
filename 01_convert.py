"""Stage 1: DICOM series to NIfTI, and the four derived patient values.

For every case and visit of a cohort it finds the one CT and the one PET series folder, writes
the CT as ``<case>_CT.nii.gz`` and the PET, scaled to SUV(bw), as ``<case>_PT.nii.gz``
(``src/dicom_conversion.py``), and writes ``metadata.json`` with height, sex, scanner model
and the age in whole years of the PET and of the CT header. Nothing that identifies a person,
an institution, a visit or a study is written: no birth date, no name, no identification
number, no date, no time, no uid. A value of the header
that is there but unusable is None in the record and named in ``notes``, in the log and in
``metadata.csv``; it never stops the conversion of the images.

The result is what the conversions of this study are, the NIfTI images of every case, CT and PET,
minus the date in the file name.

A case that cannot be converted is named in the log and in ``failures.csv`` and the run goes on;
the exit code is 1 then. A case whose three output files exist is left alone.

No command line arguments. Open the file, adjust CONFIG, press F5.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import sys
import time
import traceback
from typing import Dict, List

# ============================================================
# CONFIG
# ============================================================

CONFIG = {
    # Root folder of the local holdings. Every path of this block that is not absolute
    # is read relative to it. None: relative to the working directory.
    "root": None,

    # One entry per cohort: the folder that holds <case>/<visit>/<series folders>.
    # The paths are placeholders; put the folder of your DICOM series here.
    "runs": {
        "training": {"dicom": "training_cohort/dicom_series"},
    },

    # Restrict to these runs. [] means all of them.
    "only_runs": [],
    # Restrict to these case names, for a quick trial. [] means all of them.
    "only_cases": [],
    # Stop after this many cases per run. 0 means no limit.
    "max_cases_per_run": 0,

    # Output: <output_dir>/<case>/<visit>/CT/<case>_CT.nii.gz, .../PT/<case>_PT.nii.gz, .../metadata.json
    "output_dir": "output/conversion",

    # A case whose output files exist is left alone. True converts it again.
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


import dicom_conversion                                    # noqa: E402
from suv_scaling import UnsupportedUnitsError              # noqa: E402


def output_files(output_dir: str, case: str, visit: str) -> Dict[str, str]:
    base = os.path.join(output_dir, case, visit)
    return {
        "ct": os.path.join(base, "CT", dicom_conversion.nifti_name(case, "CT")),
        "pt": os.path.join(base, "PT", dicom_conversion.nifti_name(case, "PT")),
        "metadata": os.path.join(base, "metadata.json"),
    }


def convert_visit(dicom_root: str, case: str, visit: str, output_dir: str) -> Dict[str, object]:
    """Convert one visit; returns its metadata record."""
    folders = dicom_conversion.find_series_folders(os.path.join(dicom_root, case, visit))
    files = output_files(output_dir, case, visit)
    ct = dicom_conversion.convert_ct_series(folders["CT"], os.path.dirname(files["ct"]), case)
    pt = dicom_conversion.convert_pet_series(folders["PT"], os.path.dirname(files["pt"]), case)
    record = {"case": case, "visit": visit,
              "pet": dataclasses.asdict(pt.metadata), "ct": dataclasses.asdict(ct.metadata),
              "notes": {"pet": list(pt.notes), "ct": list(ct.notes)}}
    with open(files["metadata"], "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1)
    return record


def metadata_row(record: Dict[str, object]) -> Dict[str, object]:
    """One row of metadata.csv: the patient values of the PET header, and whether the CT header agrees."""
    pet, ct = record["pet"], record["ct"]
    differing = [name for name in ("height_m", "sex", "age_years") if pet[name] != ct[name]]
    notes = sorted(set(record["notes"]["pet"]) | set(record["notes"]["ct"]))
    return {"case": record["case"], "visit": record["visit"], "height_m": pet["height_m"], "sex": pet["sex"],
            "age_years": pet["age_years"], "pet_scanner_model": pet["scanner_model"],
            "ct_scanner_model": ct["scanner_model"],
            "ct_header_agrees": "yes" if not differing else "differs in " + ", ".join(differing),
            "notes": "; ".join(notes)}


def main() -> int:
    output_dir = _under_root(CONFIG["output_dir"])
    os.makedirs(output_dir, exist_ok=True)
    rows: List[Dict[str, object]] = []
    failures: List[Dict[str, str]] = []

    for run_name in CONFIG["only_runs"] or list(CONFIG["runs"]):
        dicom_root = _under_root(CONFIG["runs"][run_name]["dicom"])
        cases = sorted(name for name in os.listdir(dicom_root) if os.path.isdir(os.path.join(dicom_root, name)))
        if CONFIG["only_cases"]:
            cases = [case for case in cases if case in CONFIG["only_cases"]]
        if CONFIG["max_cases_per_run"]:
            cases = cases[: CONFIG["max_cases_per_run"]]
        print(f"\n{run_name}: {len(cases)} cases", flush=True)

        for index, case in enumerate(cases, start=1):
            visits = sorted(name for name in os.listdir(os.path.join(dicom_root, case))
                            if os.path.isdir(os.path.join(dicom_root, case, name)))
            for visit in visits:
                started = time.time()
                try:
                    files = output_files(output_dir, case, visit)
                    if all(os.path.isfile(path) for path in files.values()) and not CONFIG["recompute"]:
                        with open(files["metadata"], "r", encoding="utf-8") as handle:
                            record = json.load(handle)
                        source = "existing"
                    else:
                        record = convert_visit(dicom_root, case, visit, output_dir)
                        source = "converted"
                except (dicom_conversion.ConversionError, ValueError, UnsupportedUnitsError, FileNotFoundError) as error:
                    # A data problem: the message says everything, no traceback.
                    failures.append({"run": run_name, "case": case, "visit": visit, "error": type(error).__name__,
                                     "message": str(error)[:300]})
                    print(f"  {index:3d}/{len(cases)}  {case}/{visit}  FAILED  {type(error).__name__}: {error}", flush=True)
                    continue
                except Exception as error:  # noqa: BLE001 - one bad case must not stop the run; it is named below and in failures.csv
                    failures.append({"run": run_name, "case": case, "visit": visit, "error": type(error).__name__,
                                     "message": str(error)[:300]})
                    print(f"  {index:3d}/{len(cases)}  {case}/{visit}  FAILED  {type(error).__name__}: {error}", flush=True)
                    traceback.print_exc()
                    continue
                row = metadata_row(record)
                rows.append(row)
                print(f"  {index:3d}/{len(cases)}  {case}/{visit}  ok ({source}, {time.time() - started:.1f} s)"
                      + (f"  NOTE: {row['notes']}" if row["notes"] else ""), flush=True)

    if rows:
        with open(os.path.join(output_dir, "metadata.csv"), "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if failures:
        with open(os.path.join(output_dir, "failures.csv"), "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["run", "case", "visit", "error", "message"])
            writer.writeheader()
            writer.writerows(failures)
        print(f"\n{len(failures)} visits failed, see failures.csv", flush=True)
        return 1
    print(f"\n{len(rows)} visits converted or present, written to {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
