"""Regression tests for the PET/CT SUV pipeline.

Runs without any patient data: every DICOM object and every image used here is
built in memory or written to a temporary directory. Start with F5 in the IDE,
no command line arguments.

Three groups of tests:

S -- SUV(bw) scaling, from the DICOM header. Seven tests.

V, C, P -- the phantoms: three synthetic volumes with analytically derived
expected values. They lock in the conventions of ``src/postprocessing.py``: what "at or above a HU threshold"
means, which volume the erosion target refers to, in which order the two steps
run, whether the erosion stop rule is inclusive, and what happens at the image
border. Every expected value in this file is either derived analytically in the
docstring of its test or marked as a known value in the test.

No test reads patient data. A test whose input file is missing reports SKIPPED
and names it; ``CONFIG["allow_skips"]`` decides whether a run with skipped tests
is a success.
"""

from __future__ import annotations

import os
import sys
import tempfile
import traceback

# --- dependency preflight ------------------------------------------------
# A bare ModuleNotFoundError three imports deep is a bad first impression for
# a reviewer who just pressed F5. Say which package is missing and how to
# install it, in one message, before anything else is imported.

def _check_dependencies():
    required = {
        "numpy": "numpy",
        "scipy": "scipy",
        "pydicom": "pydicom",
        "SimpleITK": "SimpleITK",
        "pandas": "pandas",
        "openpyxl": "openpyxl",        # reads the shipped grid-search tables
    }
    optional = {
        "yaml": "PyYAML",          # only for test_config_integrity
        "sklearn": "scikit-learn",  # only for the tests of the grid search
        "nibabel": "nibabel",      # only for the grid search test on a small cohort
    }
    import importlib.util

    missing = [pip for module, pip in required.items()
               if importlib.util.find_spec(module) is None]
    if missing:
        print("=" * 72)
        print("  Missing packages: " + ", ".join(missing))
        print("=" * 72)
        print("  Install them into the interpreter that is running this file:")
        print()
        print(f'    "{sys.executable}" -m pip install -r requirements.txt')
        print()
        print("  or, for these packages only:")
        print()
        print(f'    "{sys.executable}" -m pip install ' + " ".join(missing))
        print("=" * 72)
        sys.exit(2)

    absent = [pip for module, pip in optional.items()
              if importlib.util.find_spec(module) is None]
    if absent:
        print("Note: " + ", ".join(absent) + " is not installed; the tests that "
              "need it will report SKIPPED.")


_check_dependencies()

import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import dicom_conversion  # noqa: E402
import segmentation as ts_call  # noqa: E402
from suv_scaling import (  # noqa: E402
    UnsupportedUnitsError,
    read_pet_series_as_suv,
    suv_bw_scaling,
)
from icc import (  # noqa: E402
    bootstrap_mae_ci,
    bootstrap_regression_ci,
    concordance_correlation_coefficient,
    icc_2_1,
    wcv_and_rc_log_percent,
)
import aggregation  # noqa: E402
from reference_checks import (  # noqa: E402
    run_all_checks,
    split_confirmed,
)
from postprocessing import (  # noqa: E402
    apply_hu_demasking,
    calculate_statistics,
    crop_mask_to_heart_height,
    extract_organ_mask,
    extract_pet_statistics,
    keep_largest_component,
    postprocess_aorta,
    postprocess_l3,
    relative_erosion,
    relative_erosion_uncropped,
    remove_ventral_part_using_left_atrium,
)

# ============================================================
# CONFIG
# ============================================================

CONFIG = {
    # Relative tolerance for the comparison against the analytically
    # computed reference values of the SUV scaling.
    "rel_tolerance": 1e-12,

    # Relative tolerance for the phantom metrics. Not to be loosened:
    # switching from cubic to linear interpolation produces a relative
    # deviation of 9.4e-4, so a tolerance of 1e-3 would just barely miss it.
    "phantom_rel_tolerance": 1e-5,

    # Print the computed values of every test, not only pass or fail.
    "verbose": True,

    # Whether a run with skipped tests is a success. True, as delivered (no image
    # data): the tests whose input is missing report SKIPPED with the reason and the
    # run still succeeds. False, with every input in place: any skipped test fails
    # the run, so that a missing file cannot pass unnoticed.
    "allow_skips": True,

    # Path to config/final_parameters.yaml. The integrity test checks that the
    # conventions this file locks in are the ones written down there.
    "parameter_file": os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "config", "final_parameters.yaml"
    ),

    # Root folder for the keys below that say "relative to root"; they are joined to
    # it by _local_path(). None: absolute paths only.
    "root": None,

    # Stage 3 and stage 2: the scripts.
    "join_script": os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "03_join_ground_truth.py"),
    "extract_script": os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "02_extract.py"),

    # The grid tables of the three searches with the steps of the selection rule marked
    # (results/figures_input/grid_*.csv). Input of test_grid_selection_reproduced_from_shipped_tables; no image
    # data are needed. The driver of the search, whose "selection" the test applies.
    "grid_tables_dir": os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "figures_input"),
    "grid_script": os.path.join(os.path.dirname(os.path.abspath(__file__)), "05_gridsearch.py"),

    # Stage 4.
    "aggregate_script": os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "04_aggregate.py"
    ),

    # Recomputation of the figures in tau_decision.reason: results/tau_vergleich.json
    # of this repository (key "development"). Without the file (or with None)
    # test_config_integrity still checks that the text quotes every figure of
    # `measured`; only the recomputation is left out.
    "tau_evidence_json": os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "tau_vergleich.json"),
}


def _local_path(key):
    """A path of CONFIG as an absolute path. An absolute value stands as it is; a relative
    one is joined to root. None if the key is None, or if it is relative and root is None."""
    if CONFIG[key] is None:
        return None
    if os.path.isabs(CONFIG[key]):
        return CONFIG[key]
    if CONFIG["root"] is None:
        return None
    return os.path.join(CONFIG["root"], CONFIG[key])


def _shown(path):
    """A path for a message: relative to this repository when it lies inside it."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        relative = os.path.relpath(path, here)
    except ValueError:                       # another drive
        return path
    return path if relative.startswith("..") else relative


def _skipped_without(*needs):
    """The SKIPPED message naming what is missing, or None when every input is there.

    ``needs`` are (label, path) pairs; a path of None is an input that is not
    configured. Only a missing input skips a test: a file that is there but
    wrong still fails the test that reads it.
    """
    missing = []
    for label, path in needs:
        if path is None:
            missing.append(f"{label}: not set in CONFIG")
        elif not os.path.exists(path):
            missing.append(f"{label}: not found ({_shown(path)})")
    return ("SKIPPED: " + "; ".join(missing)) if missing else None


# ============================================================
# SYNTHETIC DICOM HEADERS
# ============================================================

HALF_LIFE_F18 = 6588.0  # s
PET_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.128"


def make_pet_header(
    units="BQML",
    weight_kg=80.0,
    total_dose_bq=250e6,
    half_life_s=HALF_LIFE_F18,
    series_date="20240115",
    series_time="113000",
    start_time="103000",
    start_datetime="20240115103000",
):
    """Build a minimal PET header. Any argument set to None is left out."""
    item = Dataset()
    if total_dose_bq is not None:
        item.RadionuclideTotalDose = total_dose_bq
    if half_life_s is not None:
        item.RadionuclideHalfLife = half_life_s
    if start_time is not None:
        item.RadiopharmaceuticalStartTime = start_time
    if start_datetime is not None:
        item.RadiopharmaceuticalStartDateTime = start_datetime

    ds = Dataset()
    ds.Modality = "PT"
    if units is not None:
        ds.Units = units
    if weight_kg is not None:
        ds.PatientWeight = weight_kg
    if series_date is not None:
        ds.SeriesDate = series_date
    if series_time is not None:
        ds.SeriesTime = series_time
    ds.RadiopharmaceuticalInformationSequence = [item]
    return ds


def expected_factor(weight_kg, total_dose_bq, half_life_s, uptake_s):
    decay_fraction = 2.0 ** (-uptake_s / half_life_s)
    return (weight_kg * 1000.0) / (decay_fraction * total_dose_bq)


def write_pet_slice(directory, index, rows=4, columns=4, slope=2.5, intercept=-3.0):
    """Write one synthetic PET slice with a known Rescale Slope/Intercept."""
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = PET_IMAGE_STORAGE
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()

    path = os.path.join(directory, f"slice{index:03d}.dcm")
    ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = PET_IMAGE_STORAGE
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = write_pet_slice.study_uid
    ds.SeriesInstanceUID = write_pet_slice.series_uid
    ds.Modality = "PT"
    ds.PatientName = "PHANTOM"
    ds.PatientID = "PHANTOM"

    ds.Rows = rows
    ds.Columns = columns
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope = slope
    ds.RescaleIntercept = intercept
    ds.PixelSpacing = [4.0, 4.0]
    ds.SliceThickness = 3.0
    ds.ImagePositionPatient = [0.0, 0.0, float(index) * 3.0]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.InstanceNumber = index + 1
    ds.SliceLocation = float(index) * 3.0

    raw = (np.arange(rows * columns, dtype=np.uint16) + index * 100).reshape(rows, columns)
    ds.PixelData = raw.tobytes()
    try:  # pydicom 3
        ds.save_as(path, enforce_file_format=True)
    except TypeError:  # pydicom 2
        ds.save_as(path, write_like_original=False)
    return path, raw


write_pet_slice.study_uid = generate_uid()
write_pet_slice.series_uid = generate_uid()

# ============================================================
# TESTS
# ============================================================


def test_bqml_reference_factor():
    """Standard case: 60 minutes uptake, all values from the header."""
    ds = make_pet_header()
    result = suv_bw_scaling(ds)
    want = expected_factor(80.0, 250e6, HALF_LIFE_F18, 3600.0)
    assert result.injection_time_source == "0018,1078", result.injection_time_source
    assert abs(result.uptake_seconds - 3600.0) < 1e-9, result.uptake_seconds
    assert abs(result.factor - want) <= CONFIG["rel_tolerance"] * want, (result.factor, want)
    return f"factor={result.factor:.9f} g/mL per Bq/mL, uptake={result.uptake_seconds:.0f} s"


def test_fallback_without_start_datetime():
    """Without (0018,1078) the series date plus (0018,1072) gives the same value."""
    ds = make_pet_header(start_datetime=None)
    result = suv_bw_scaling(ds)
    want = expected_factor(80.0, 250e6, HALF_LIFE_F18, 3600.0)
    assert result.injection_time_source == "SeriesDate+0018,1072", result.injection_time_source
    assert abs(result.factor - want) <= CONFIG["rel_tolerance"] * want, (result.factor, want)
    return f"fallback factor={result.factor:.9f}, identical to the (0018,1078) path"


def test_midnight_case():
    """Injection 23:50, acquisition 00:30 on the following day.

    A time-only path would compute an uptake
    time of minus 23 hours 20 minutes and overestimate the remaining
    activity by a factor of about 8900. The scaling reads the full date.
    """
    ds = make_pet_header(
        series_date="20240116",
        series_time="003000",
        start_time="235000",
        start_datetime="20240115235000",
    )
    result = suv_bw_scaling(ds)
    want = expected_factor(80.0, 250e6, HALF_LIFE_F18, 2400.0)
    assert result.injection_time_source == "0018,1078"
    assert abs(result.uptake_seconds - 2400.0) < 1e-9, result.uptake_seconds
    assert abs(result.factor - want) <= CONFIG["rel_tolerance"] * want, (result.factor, want)

    # What the time-only path would have produced.
    time_only_uptake = 30.0 * 60.0 - (23.0 * 3600.0 + 50.0 * 60.0)
    time_only = expected_factor(80.0, 250e6, HALF_LIFE_F18, time_only_uptake)
    ratio = result.factor / time_only
    assert ratio > 8000.0, ratio

    # The same header without (0018,1078) must raise instead of computing the
    # wrong value silently.
    broken = make_pet_header(
        series_date="20240116",
        series_time="003000",
        start_time="235000",
        start_datetime=None,
    )
    try:
        suv_bw_scaling(broken)
    except ValueError as exc:
        assert "Negative uptake" in str(exc), str(exc)
    else:
        raise AssertionError("fallback path accepted a negative uptake time")
    return f"correct factor is {ratio:.0f} times the time-only result; fallback raises"


def test_cnts_and_gml_are_not_implemented():
    for units in ("CNTS", "GML"):
        try:
            suv_bw_scaling(make_pet_header(units=units))
        except UnsupportedUnitsError:
            continue
        raise AssertionError(f"Units {units} did not raise UnsupportedUnitsError")
    return "CNTS and GML raise UnsupportedUnitsError"


def test_unknown_units_raise():
    try:
        suv_bw_scaling(make_pet_header(units="PROPCNTS"))
    except ValueError as exc:
        assert "Unknown PET Units" in str(exc), str(exc)
        return "unknown Units raise ValueError"
    raise AssertionError("unknown Units were accepted")


def test_missing_values_raise():
    cases = {
        "Patient's Weight": dict(weight_kg=None),
        "Radionuclide Total Dose": dict(total_dose_bq=None),
        "Radionuclide Half Life": dict(half_life_s=None),
        "Series Time": dict(series_time=None),
    }
    for name, kwargs in cases.items():
        try:
            suv_bw_scaling(make_pet_header(**kwargs))
        except ValueError:
            continue
        raise AssertionError(f"missing {name} was accepted")

    try:
        suv_bw_scaling(make_pet_header(weight_kg=0.0))
    except ValueError:
        pass
    else:
        raise AssertionError("a patient weight of zero was accepted")
    return "missing weight, dose, half life and series time each raise; no default is substituted"


def test_rescale_applied_by_simpleitk():
    """ImageSeriesReader applies Rescale Slope and Intercept already.

    This is the reason the scaling module must not apply them a second time.
    """
    slope, intercept = 2.5, -3.0
    with tempfile.TemporaryDirectory() as directory:
        raws = []
        for index in range(3):
            _, raw = write_pet_slice(directory, index, slope=slope, intercept=intercept)
            raws.append(raw)
        reader = sitk.ImageSeriesReader()
        names = reader.GetGDCMSeriesFileNames(directory)
        reader.SetFileNames(names)
        volume = sitk.GetArrayFromImage(reader.Execute()).astype(np.float64)

    stack = np.stack(raws).astype(np.float64)
    want = stack * slope + intercept
    deviation = float(np.max(np.abs(volume - want)))
    assert deviation < 1e-6, deviation
    assert float(np.max(np.abs(volume - stack))) > 1.0, "slope/intercept had no effect"
    return f"slope and intercept are applied by the reader, max deviation {deviation:.2e}"


# ============================================================
# SYNTHETIC DICOM SERIES, WITH MARKER IDENTITIES
# ============================================================

CT_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.2"

# Every value that identifies a person, an institution, a visit or a study, and one
# that is harmless (the scanner model). The tests write them into a series and look
# for them in what the conversion writes. The strings are chosen so that none of
# them occurs by accident in a NIfTI file.
SYNTHETIC_IDENTITY = {
    "PatientName": "Marker^Patient",
    "PatientID": "CASE-9001",
    "PatientBirthDate": "19600607",
    "PatientSex": "F",
    "PatientSize": 1.68,
    "PatientWeight": 72.0,
    "InstitutionName": "Marker Clinic",
    "InstitutionAddress": "Marker Street 1",
    "InstitutionalDepartmentName": "Marker Department",
    "ReferringPhysicianName": "Referrer^Marker",
    "AccessionNumber": "ACC998877",
    "StudyDate": "20230514",
    "StudyTime": "093015",
    "AcquisitionDate": "20230514",
    "ManufacturerModelName": "Synthetic Scanner 3000",
}
# What must never be found in a written file: the strings above, except the pseudonym
# (the file name carries it), the harmless values and the numbers.
SYNTHETIC_FORBIDDEN = ("Marker", "19600607", "ACC998877", "20230514", "093015")


def write_dicom_series(directory, modality, n_slices=3, rows=4, columns=4, identity=None, series_uid=None,
                       pixel_spacing=(4.0, 4.0), slice_thickness=3.0):
    """Write a small synthetic CT or PET series; returns the file names and the raw pixel arrays.

    ``identity`` overrides entries of ``SYNTHETIC_IDENTITY``; an entry set to None is left
    out of the header. The uids of the series, the study and the images are new for every
    call, so they too can be looked for in the output.
    """
    values = dict(SYNTHETIC_IDENTITY, **(identity or {}))
    series_uid = series_uid or generate_uid()
    study_uid = generate_uid()
    storage = CT_IMAGE_STORAGE if modality == "CT" else PET_IMAGE_STORAGE
    os.makedirs(directory, exist_ok=True)
    paths, raws, uids = [], [], [series_uid, study_uid]
    for index in range(n_slices):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = storage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.ImplementationClassUID = generate_uid()
        uids.append(meta.MediaStorageSOPInstanceUID)

        path = os.path.join(directory, f"{modality}_{series_uid[-8:]}_{index:03d}.dcm")
        ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = storage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.Modality = modality
        for keyword, value in values.items():
            if value is not None:
                setattr(ds, keyword, value)
        if modality == "PT":
            ds.Units = "BQML"
            ds.SeriesDate = values["StudyDate"]
            ds.SeriesTime = "100500"
            item = Dataset()
            item.RadionuclideTotalDose = 250e6
            item.RadionuclideHalfLife = HALF_LIFE_F18
            item.RadiopharmaceuticalStartDateTime = str(values["StudyDate"]) + "090000"
            ds.RadiopharmaceuticalInformationSequence = [item]
            ds.RescaleSlope = 2.5
            ds.RescaleIntercept = 0.0
        else:
            ds.RescaleSlope = 1.0
            ds.RescaleIntercept = -1024.0
        ds.Rows = rows
        ds.Columns = columns
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.PixelSpacing = list(pixel_spacing)
        ds.SliceThickness = slice_thickness
        ds.ImagePositionPatient = [10.0, 20.0, 30.0 + index * slice_thickness]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.InstanceNumber = index + 1
        raw = (np.arange(rows * columns, dtype=np.uint16) * 7 + index * 100 + 1000).reshape(rows, columns)
        ds.PixelData = raw.tobytes()
        try:  # pydicom 3
            ds.save_as(path, enforce_file_format=True)
        except TypeError:  # pydicom 2
            ds.save_as(path, write_like_original=False)
        paths.append(path)
        raws.append(raw)
    return paths, raws, uids


def _written_bytes(path):
    """The bytes of a written file, decompressed if it is a .gz."""
    import gzip

    if path.endswith(".gz"):
        with gzip.open(path, "rb") as handle:
            return handle.read()
    with open(path, "rb") as handle:
        return handle.read()


def _forbidden_in(data, uids):
    """Which of the marker strings and uids occur in ``data`` (bytes)."""
    return [text for text in list(SYNTHETIC_FORBIDDEN) + list(uids) if text.encode("ascii") in data]


def test_ct_conversion_is_lossless_dateless_and_carries_no_identity():
    """A CT series becomes ``<pseudonym>_CT.nii.gz``: voxels and geometry as read, no date, no identity.

    The series is synthetic and carries marker values for every identifying tag and new uids.
    The test reads the written file back and compares it voxel by voxel with the raw pixel
    values (a CT is stored with an offset of -1024, which the reader applies), checks the
    geometry against the header, and looks for every marker and every uid in the decompressed
    file. It also checks that a series of the wrong modality, a folder with two series and a
    pseudonym that holds a date or a path are refused.
    """
    with tempfile.TemporaryDirectory() as root:
        series_dir = os.path.join(root, "dicom", "ct")
        output_dir = os.path.join(root, "out")
        _, raws, uids = write_dicom_series(series_dir, "CT", n_slices=4, rows=5, columns=6, pixel_spacing=(0.9, 1.1),
                                           slice_thickness=2.5)
        converted = dicom_conversion.convert_ct_series(series_dir, output_dir, "CASE-9001")

        assert os.path.basename(converted.path) == "CASE-9001_CT.nii.gz" and converted.modality == "CT"
        assert os.listdir(output_dir) == ["CASE-9001_CT.nii.gz"], os.listdir(output_dir)
        image = sitk.ReadImage(converted.path)
        volume = sitk.GetArrayFromImage(image)
        want = np.stack(raws).astype(np.int64) - 1024
        assert volume.shape == want.shape and np.array_equal(volume.astype(np.int64), want), "voxels differ from the raw values"
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(reader.GetGDCMSeriesFileNames(series_dir))
        direct = reader.Execute()
        assert np.array_equal(volume, sitk.GetArrayFromImage(direct)), "differs from a direct read of the series"
        assert image.GetPixelID() == direct.GetPixelID()
        assert image.GetSize() == (6, 5, 4)
        assert np.allclose(image.GetSpacing(), (1.1, 0.9, 2.5), atol=1e-6), image.GetSpacing()
        assert np.allclose(image.GetOrigin(), direct.GetOrigin(), atol=1e-6) and np.allclose(image.GetOrigin(), (10.0, 20.0, 30.0), atol=1e-6)
        assert np.allclose(image.GetSpacing(), direct.GetSpacing(), atol=1e-6) and np.allclose(image.GetDirection(), direct.GetDirection())

        leaked = _forbidden_in(_written_bytes(converted.path), uids)
        assert not leaked, f"the written file carries {leaked}"

        # Refusals.
        pet_dir = os.path.join(root, "dicom", "pt")
        write_dicom_series(pet_dir, "PT")
        os.makedirs(os.path.join(root, "empty"))
        for bad_call, expected in ((lambda: dicom_conversion.convert_ct_series(pet_dir, output_dir, "CASE-9001"), "modality"),
                                   (lambda: dicom_conversion.convert_ct_series(os.path.join(root, "empty"), output_dir, "CASE-9001"), "0 DICOM series")):
            try:
                bad_call()
            except dicom_conversion.ConversionError as error:
                assert expected in str(error), str(error)
            else:
                raise AssertionError(f"no refusal for {expected}")
        two = os.path.join(root, "dicom", "two")
        write_dicom_series(two, "CT")
        write_dicom_series(two, "CT")
        try:
            dicom_conversion.convert_ct_series(two, output_dir, "CASE-9001")
        except dicom_conversion.ConversionError as error:
            assert "2 DICOM series" in str(error), str(error)
        else:
            raise AssertionError("a folder with two series was converted")
        for pseudonym in ("20230514", "CASE_2023", "CASE 01", "../CASE-9001", "CASE-9001.nii", "", "CASE-12345678"):
            try:
                dicom_conversion.nifti_name(pseudonym, "CT")
            except dicom_conversion.ConversionError:
                continue
            raise AssertionError(f"the pseudonym {pseudonym!r} was accepted")
        for modality in ("MR", "ct", ""):
            try:
                dicom_conversion.nifti_name("CASE-9001", modality)
            except dicom_conversion.ConversionError:
                continue
            raise AssertionError(f"the modality {modality!r} was accepted")
    return ("CT voxels equal the raw values and a direct read; geometry as in the header; name is <pseudonym>_CT.nii.gz; "
            f"none of {len(SYNTHETIC_FORBIDDEN)} markers or {len(uids)} uids in the file; six refusals hold")


def test_pet_conversion_is_the_verified_scaling_written_under_a_dateless_name():
    """A PET series becomes ``<pseudonym>_PT.nii.gz`` in SUV(bw), and the scaling is the verified one.

    Three things. The written voxels equal ``read_pet_series_as_suv`` on the same folder bit for
    bit, are float32, and equal the raw values times slope times an independently computed factor
    (weight, dose, half life and the 65 minutes between injection and series time of the synthetic
    header). The conversion goes through ``read_pet_series_as_suv`` and not through a second
    implementation: a stand-in for that function, which returns a known image, ends up in the file.
    And like the CT the written file carries none of the marker values and none of the uids, the
    name holds no date, and a CT series is refused.
    """
    with tempfile.TemporaryDirectory() as root:
        series_dir = os.path.join(root, "dicom", "pt")
        output_dir = os.path.join(root, "out")
        _, raws, uids = write_dicom_series(series_dir, "PT", n_slices=4, rows=5, columns=6)
        converted = dicom_conversion.convert_pet_series(series_dir, output_dir, "CASE-9001")

        assert os.path.basename(converted.path) == "CASE-9001_PT.nii.gz" and converted.modality == "PT"
        assert os.listdir(output_dir) == ["CASE-9001_PT.nii.gz"], os.listdir(output_dir)
        image = sitk.ReadImage(converted.path)
        assert image.GetPixelID() == sitk.sitkFloat32, image.GetPixelIDTypeAsString()
        volume = sitk.GetArrayFromImage(image)

        direct, scaling = read_pet_series_as_suv(series_dir)
        assert np.array_equal(volume, sitk.GetArrayFromImage(direct)), "differs from read_pet_series_as_suv"
        factor = expected_factor(72.0, 250e6, HALF_LIFE_F18, 65 * 60)
        assert converted.suv_scaling is not None and abs(converted.suv_scaling.factor - factor) / factor < 1e-12
        assert abs(scaling.factor - factor) / factor < 1e-12
        want = np.stack(raws).astype(np.float64) * 2.5 * factor
        assert float(np.max(np.abs(volume - want) / want)) < 1e-6, "not raw x slope x factor"
        assert np.allclose(image.GetSpacing(), direct.GetSpacing(), atol=1e-6) and np.allclose(image.GetOrigin(), direct.GetOrigin(), atol=1e-6)

        leaked = _forbidden_in(_written_bytes(converted.path), uids)
        assert not leaked, f"the written file carries {leaked}"

        # The building block is the one used.
        marker = sitk.Image(3, 3, 3, sitk.sitkFloat32) + 1.25
        original = dicom_conversion.read_pet_series_as_suv
        dicom_conversion.read_pet_series_as_suv = lambda folder: (marker, scaling)
        try:
            standin = dicom_conversion.convert_pet_series(series_dir, os.path.join(root, "standin"), "CASE-9001")
        finally:
            dicom_conversion.read_pet_series_as_suv = original
        assert np.array_equal(sitk.GetArrayFromImage(sitk.ReadImage(standin.path)), sitk.GetArrayFromImage(marker)), \
            "the conversion does not go through read_pet_series_as_suv"

        ct_dir = os.path.join(root, "dicom", "ct")
        write_dicom_series(ct_dir, "CT")
        try:
            dicom_conversion.convert_pet_series(ct_dir, output_dir, "CASE-9001")
        except dicom_conversion.ConversionError as error:
            assert "modality" in str(error), str(error)
        else:
            raise AssertionError("a CT series was converted as PET")
    return ("PET voxels equal read_pet_series_as_suv bit for bit and raw x slope x factor to 1e-6; float32; "
            "goes through the verified function; no marker or uid in the file; a CT is refused")


def test_patient_metadata_is_derived_only():
    """Height, sex, scanner model and the age in whole years leave the conversion; nothing else does.

    The age comes from the birth date and the acquisition date in memory: the day before the
    birthday is one year less than the birthday and the day after it, a birthday on 29 February is
    counted correctly, an acquisition before the birth or an age above 120 raises, and no message
    repeats a date. The acquisition date is (0008,0022), or (0008,0020) if that is missing. A value that
    is absent is None; one that is there and unusable (a size of 168, taken for metres, a sex of X, a birth
    date after the acquisition) is None too and comes with a note that repeats no value, and the images are
    converted all the same. What the two conversion functions return is exactly the four fields, equal to
    what is read from the header, and serialised it holds no marker value and nothing that looks like a date.
    """
    import dataclasses
    import json
    import re

    assert [f.name for f in dataclasses.fields(dicom_conversion.PatientMetadata)] == \
        ["height_m", "sex", "scanner_model", "age_years"], "the derived values are not exactly these four"
    assert {f.name for f in dataclasses.fields(dicom_conversion.ConvertedSeries)} == \
        {"path", "modality", "metadata", "suv_scaling", "notes"}

    ages = (("19600607", "20230606", 62), ("19600607", "20230607", 63), ("19600607", "20230608", 63),
            ("20000229", "20210228", 20), ("20000229", "20210301", 21), ("20000229", "20240229", 24),
            ("19991231", "20000101", 0), ("20230514", "20230514", 0), ("19230101", "20230101", 100))
    for born, taken, want in ages:
        got = dicom_conversion.patient_age_years(born, taken)
        assert got == want and isinstance(got, int), (born, taken, got, want)
    bad = (("20230515", "20230514"), ("18000101", "20230514"), ("19600631", "20230514"), ("1960-06-07", "20230514"),
           ("19600607", ""), ("", "20230514"), ("19230101", "20440101"))
    for born, taken in bad:
        try:
            dicom_conversion.patient_age_years(born, taken)
        except ValueError as error:
            assert not re.search(r"\d{4}", str(error)), f"the message repeats a date: {error}"
        else:
            raise AssertionError(f"no error for {born!r}, {taken!r}")

    def header(**tags):
        ds = Dataset()
        for keyword, value in dict(SYNTHETIC_IDENTITY, **tags).items():
            if value is not None:
                setattr(ds, keyword, value)
        return ds

    metadata, notes = dicom_conversion.read_patient_metadata(header())
    assert metadata == dicom_conversion.PatientMetadata(1.68, "F", "Synthetic Scanner 3000", 62) and notes == (), (metadata, notes)
    later, _ = dicom_conversion.read_patient_metadata(header(AcquisitionDate="20230801"))
    assert later.age_years == 63, "the acquisition date is preferred over the study date"
    fallback, _ = dicom_conversion.read_patient_metadata(header(AcquisitionDate=None, StudyDate="20230801"))
    assert fallback.age_years == 63, "the study date replaces a missing acquisition date"
    empty, empty_notes = dicom_conversion.read_patient_metadata(
        header(PatientSize=None, PatientSex="", ManufacturerModelName=None, AcquisitionDate=None, StudyDate=None))
    assert empty == dicom_conversion.PatientMetadata(None, None, None, None) and empty_notes == (), (empty, empty_notes)
    absent, absent_notes = dicom_conversion.read_patient_metadata(header(PatientBirthDate=None))
    assert absent.age_years is None and absent_notes == (), "an absent birth date is None without a note"
    unusable = (({"PatientSize": 168.0}, "height_m", "Patient's Size"), ({"PatientSize": 0.1}, "height_m", "Patient's Size"),
                ({"PatientSex": "X"}, "sex", "Patient's Sex"), ({"PatientBirthDate": "20250101"}, "age_years", "age not derivable"),
                ({"PatientBirthDate": "19010101"}, "age_years", "age not derivable"), ({"PatientBirthDate": "19601399"}, "age_years", "age not derivable"))
    for tags, field, text in unusable:
        result, result_notes = dicom_conversion.read_patient_metadata(header(**tags))
        assert getattr(result, field) is None, (tags, result)
        assert len(result_notes) == 1 and text in result_notes[0] and not re.search(r"\d{4}", result_notes[0]), (tags, result_notes)
        others = [f.name for f in dataclasses.fields(result) if f.name != field]
        assert all(getattr(result, name) == getattr(metadata, name) for name in others), f"a good value was lost with {tags}"

    with tempfile.TemporaryDirectory() as root:
        ct_dir, pt_dir = os.path.join(root, "ct"), os.path.join(root, "pt")
        write_dicom_series(ct_dir, "CT", identity={"ManufacturerModelName": "CT Model"})
        write_dicom_series(pt_dir, "PT", identity={"ManufacturerModelName": "PET Model"})
        for convert, folder, model in ((dicom_conversion.convert_ct_series, ct_dir, "CT Model"),
                                       (dicom_conversion.convert_pet_series, pt_dir, "PET Model")):
            converted = convert(folder, os.path.join(root, "out"), "CASE-9001")
            assert converted.metadata == dicom_conversion.PatientMetadata(1.68, "F", model, 62) and converted.notes == (), converted.metadata
            text = json.dumps(dataclasses.asdict(converted.metadata))
            assert sorted(json.loads(text)) == ["age_years", "height_m", "scanner_model", "sex"]
            assert not [m for m in SYNTHETIC_FORBIDDEN if m in text] and not re.search(r"\d{8}", text), text
        # An unusable birth date does not stop the conversion of the images: age None, a note, both files written.
        odd_ct, odd_pt = os.path.join(root, "odd_ct"), os.path.join(root, "odd_pt")
        write_dicom_series(odd_ct, "CT", identity={"PatientBirthDate": "20250101"})
        write_dicom_series(odd_pt, "PT", identity={"PatientBirthDate": "20250101"})
        for convert, folder in ((dicom_conversion.convert_ct_series, odd_ct), (dicom_conversion.convert_pet_series, odd_pt)):
            converted = convert(folder, os.path.join(root, "odd_out"), "CASE-9002")
            assert os.path.isfile(converted.path) and converted.metadata.age_years is None
            assert len(converted.notes) == 1 and "age not derivable" in converted.notes[0], converted.notes
            assert converted.metadata.sex == "F" and converted.metadata.height_m == 1.68
    return (f"exactly four fields; {len(ages)} ages incl. birthday, leap day and boundaries; {len(bad)} malformed or implausible dates "
            "raise without echoing a date; acquisition date before study date; absent is None, unusable is None with a note and the images are "
            "still converted; nothing identifying in the record")


def test_segmentation_call_requires_the_pinned_version():
    """TotalSegmentator is called only if exactly the pinned version is installed.

    The pin is ``segmentation.version`` of ``config/final_parameters.yaml``. Every other version
    raises before anything of TotalSegmentator is imported or run: an older or newer 1.x, a
    version 2, a number that only starts with the pin, and no installation at all. The runner is a
    stand-in that records its calls, so the test shows that it is not called after a refusal and
    is called once, with the CT path, an output path without suffix and the preview flag, when the
    version fits. A run that writes no ``output.nii`` raises, and so does a missing CT image.
    """
    try:
        import yaml  # noqa: F401
    except ImportError:
        return "SKIPPED: PyYAML is not installed"

    pin = ts_call.pinned_version(CONFIG["parameter_file"])
    assert pin == "1.5.6", f"the pin is {pin}"

    for installed in ("1.5.7", "1.5.5", "1.6.0", "2.0.0", "2.2.1", "1.5.60", "1.5.6.1", "1.5", None):
        try:
            ts_call.require_pinned_version(pin, installed)
        except ts_call.SegmentationVersionError as error:
            assert pin in str(error), str(error)
        else:
            raise AssertionError(f"version {installed!r} was accepted")
    ts_call.require_pinned_version(pin, "1.5.6")

    with tempfile.TemporaryDirectory() as root:
        ct = os.path.join(root, "CASE-9001_CT.nii.gz")
        with open(ct, "wb") as handle:
            handle.write(b"not a real image, never read")
        results = os.path.join(root, "results")
        calls = []

        def runner(input_path, output_path, preview):
            calls.append((input_path, output_path, preview))
            with open(output_path + ".nii", "wb") as handle:
                handle.write(b"mask")

        for installed in ("1.5.7", "2.2.1", None):
            try:
                ts_call.run_totalsegmentator(ct, results, pin, version_lookup=lambda installed=installed: installed, runner=runner)
            except ts_call.SegmentationVersionError:
                pass
            else:
                raise AssertionError(f"a run with installed version {installed!r} went ahead")
        assert not calls, "the runner was called after a refusal"
        assert not os.path.exists(results), "a refused run left a results folder"
        # A refusal comes before the import of TotalSegmentator: with the real call and a wrong version the
        # error is the version error, not an ImportError.
        try:
            ts_call.run_totalsegmentator(ct, results, pin, version_lookup=lambda: "2.2.1")
        except ts_call.SegmentationVersionError:
            pass
        else:
            raise AssertionError("the real call ran with a wrong version")

        written = ts_call.run_totalsegmentator(ct, results, pin, version_lookup=lambda: pin, runner=runner)
        assert written == os.path.join(results, "output.nii") and os.path.isfile(written)
        assert calls == [(ct, os.path.join(results, "output"), True)], calls

        try:
            ts_call.run_totalsegmentator(ct, os.path.join(root, "silent"), pin, version_lookup=lambda: pin,
                                              runner=lambda *arguments: None)
        except ts_call.SegmentationError as error:
            assert "without writing" in str(error), str(error)
        else:
            raise AssertionError("a run that wrote no mask was accepted")
        try:
            ts_call.run_totalsegmentator(os.path.join(root, "missing.nii.gz"), results, pin, version_lookup=lambda: pin, runner=runner)
        except ts_call.SegmentationError as error:
            assert "not found" in str(error), str(error)
        else:
            raise AssertionError("a missing CT image was accepted")
        assert len(calls) == 1

        # An unquoted version in the YAML is a number, not 1.5.6, and is refused.
        loose = os.path.join(root, "loose.yaml")
        with open(loose, "w", encoding="utf-8") as handle:
            handle.write("segmentation:\n  version: 1.5\n")
        try:
            ts_call.pinned_version(loose)
        except ts_call.SegmentationVersionError:
            pass
        else:
            raise AssertionError("a pin that is not of the form 1.5.6 was accepted")
    return (f"pin {pin}; eight other versions and 'not installed' are refused, before the runner and before the import; "
            "one call with the right version; no mask or no CT raises")


def test_series_folders_are_found_by_modality_or_refused():
    """A visit yields its one CT and its one PET folder by the modality in the headers, or is refused.

    The folder names say nothing the code relies on. A text file beside the slices is skipped, an
    empty folder and a folder of another modality are not counted, and a visit with no folder of a
    modality or with two of it is refused with the number found: which of two CT series is the one
    to convert is a decision, and it is not made silently.
    """
    with tempfile.TemporaryDirectory() as root:
        visit = os.path.join(root, "good")
        write_dicom_series(os.path.join(visit, "series A"), "CT")
        write_dicom_series(os.path.join(visit, "series B"), "PT")
        with open(os.path.join(visit, "series A", "0_notes.txt"), "w", encoding="utf-8") as handle:
            handle.write("not a DICOM file")
        os.makedirs(os.path.join(visit, "empty"))
        write_dicom_series(os.path.join(visit, "other"), "PT", identity={"PatientName": None})
        found = None
        try:
            found = dicom_conversion.find_series_folders(visit)
        except dicom_conversion.ConversionError as error:
            assert "2 PT series folders" in str(error), str(error)
        assert found is None, "two PT folders were accepted"

        write_dicom_series(os.path.join(root, "one", "x"), "CT")
        write_dicom_series(os.path.join(root, "one", "y"), "PT")
        os.makedirs(os.path.join(root, "one", "z"))
        with open(os.path.join(root, "one", "z", "readme.txt"), "w", encoding="utf-8") as handle:
            handle.write("only text")
        found = dicom_conversion.find_series_folders(os.path.join(root, "one"))
        assert {k: os.path.basename(v) for k, v in found.items()} == {"CT": "x", "PT": "y"}, found

        write_dicom_series(os.path.join(root, "nopet", "x"), "CT")
        try:
            dicom_conversion.find_series_folders(os.path.join(root, "nopet"))
        except dicom_conversion.ConversionError as error:
            assert "0 PT series folders" in str(error), str(error)
        else:
            raise AssertionError("a visit without a PET folder was accepted")
        write_dicom_series(os.path.join(root, "twoct", "x"), "CT")
        write_dicom_series(os.path.join(root, "twoct", "y"), "CT")
        write_dicom_series(os.path.join(root, "twoct", "z"), "PT")
        try:
            dicom_conversion.find_series_folders(os.path.join(root, "twoct"))
        except dicom_conversion.ConversionError as error:
            assert "2 CT series folders" in str(error), str(error)
        else:
            raise AssertionError("a visit with two CT folders was accepted")
    return "one CT and one PT folder by modality; text file skipped; empty folder ignored; 0 and 2 of a modality refused with the count"


def test_convert_driver_on_a_synthetic_cohort():
    """01_convert.py end to end on a small cohort, and nothing identifying anywhere in its output.

    Three cases: two complete and one with two CT folders. The driver converts the two, names the
    third in the log and in failures.csv and ends with exit code 1, and a second run leaves the finished
    cases alone. Then every file it wrote, and every name, is searched: no marker value, no uid, and
    nothing that looks like a date in a file name or in a text file, decompressed NIfTI included. The
    metadata.json of a case holds exactly the four derived values of the PET and of the CT header, the notes about
    unusable values (one case has a birth date after the acquisition: its age is None and it is converted all the same)
    and the case and visit names; metadata.csv has one row per converted visit.
    """
    import contextlib
    import csv
    import io
    import json
    import re

    with tempfile.TemporaryDirectory() as root:
        dicom_root = os.path.join(root, "dicom")
        output_dir = os.path.join(root, "conversion")
        uids = []
        for case, extra_ct in (("CASE-9001", False), ("CASE-9002", False), ("CASE-9003", True)):
            identity = {"PatientID": case, "PatientSex": None if case == "CASE-9002" else "F"}
            if case == "CASE-9002":
                identity["PatientBirthDate"] = "20250101"      # after the acquisition: the age is not derivable
            visit = os.path.join(dicom_root, case, "Visit01")
            for folder, modality in (("CT one", "CT"), ("PET", "PT")) + ((("CT two", "CT"),) if extra_ct else ()):
                uids += write_dicom_series(os.path.join(visit, folder), modality, identity=identity)[2]
        driver = _load_script(os.path.join(os.path.dirname(os.path.abspath(__file__)), "01_convert.py"), "convert_driver")
        driver.CONFIG.update({"root": None, "runs": {"training": {"dicom": dicom_root}}, "output_dir": output_dir,
                              "only_runs": [], "only_cases": [], "max_cases_per_run": 0, "recompute": False})
        first = io.StringIO()
        with contextlib.redirect_stdout(first):
            code = driver.main()
        assert code == 1, code
        assert first.getvalue().count("(converted,") == 2 and "CASE-9003/Visit01  FAILED  ConversionError" in first.getvalue()

        written = {}
        for folder, _, names in os.walk(output_dir):
            for name in names:
                written[os.path.relpath(os.path.join(folder, name), output_dir)] = os.path.join(folder, name)
        expected = {os.path.join(case, "Visit01", part) for case in ("CASE-9001", "CASE-9002")
                    for part in (f"CT{os.sep}{case}_CT.nii.gz", f"PT{os.sep}{case}_PT.nii.gz", "metadata.json")}
        assert set(written) == expected | {"metadata.csv", "failures.csv"}, sorted(written)
        with open(written["failures.csv"], newline="", encoding="utf-8") as handle:
            failures = list(csv.DictReader(handle))
        assert [(f["case"], f["error"]) for f in failures] == [("CASE-9003", "ConversionError")], failures
        with open(written["metadata.csv"], newline="", encoding="utf-8") as handle:
            table = list(csv.DictReader(handle))
        assert [r["case"] for r in table] == ["CASE-9001", "CASE-9002"] and table[0]["sex"] == "F" and table[1]["sex"] == ""
        assert table[0]["age_years"] == "62" and table[0]["ct_header_agrees"] == "yes" and table[0]["notes"] == "", table[0]
        assert table[1]["age_years"] == "" and "age not derivable" in table[1]["notes"], table[1]
        with open(written[os.path.join("CASE-9001", "Visit01", "metadata.json")], encoding="utf-8") as handle:
            record = json.load(handle)
        assert sorted(record) == ["case", "ct", "notes", "pet", "visit"] and record["case"] == "CASE-9001"
        assert sorted(record["pet"]) == sorted(record["ct"]) == ["age_years", "height_m", "scanner_model", "sex"]
        assert record["notes"] == {"pet": [], "ct": []}, record["notes"]

        for relative, path in written.items():
            assert not re.search(r"\d{8}", relative), f"a date in the name {relative}"
            data = _written_bytes(path)
            leaked = _forbidden_in(data, uids)
            assert not leaked, f"{relative} carries {leaked}"
            if not relative.endswith(".gz"):
                assert not re.search(rb"\d{8}", data), f"{relative} holds something that looks like a date"

        modified = {relative: os.path.getmtime(path) for relative, path in written.items() if relative.endswith(".nii.gz")}
        second = io.StringIO()
        with contextlib.redirect_stdout(second):
            code = driver.main()
        assert code == 1 and second.getvalue().count("(existing,") == 2 and "(converted," not in second.getvalue()
        assert all(os.path.getmtime(written[relative]) == time for relative, time in modified.items()), "a finished case was written again"
    return ("2 of 3 cases converted, the third named in the log and in failures.csv, exit code 1; a second run leaves finished cases alone; "
            f"in {len(written)} files and names no marker, no uid, no date; metadata.json holds only the four derived values")


def test_stage_2_finds_the_output_of_the_front_end():
    """01_convert.py, a mask beside its output, and 02_extract.py: stage 2 finds CT, PET and mask and computes a case.

    One synthetic case is converted from DICOM series by the driver of the front end, under a visit
    folder that is not called "Visit01". A synthetic segmentation is written as
    ``TotalSegmentatorResults/output.nii`` next to the output of the driver, on the grid of the CT. Then
    ``02_extract.py`` has to find, without any change of its CONFIG, the CT in ``CT/``, the SUV image in
    ``PT/`` (which goes through the resampling onto the segmentation grid, like ``PET_SUV_niftii/suv.nii.gz``
    of the frozen runs) and the mask, and to compute the six regions of the case. The three raw regions are
    checked against a second computation from the written files: voxel count, volume and SUVmean. A folder
    "Visit01" beside the other visit is preferred, so that nothing changes for the frozen data.
    """
    import contextlib
    import io

    try:
        import nibabel as nib
    except ImportError:
        return "SKIPPED: nibabel is not installed"

    size = 24
    case, visit = "CASE-9101", "VisitA"
    with tempfile.TemporaryDirectory() as root:
        dicom_root = os.path.join(root, "dicom")
        work = os.path.join(root, "work")
        for folder, modality in (("CT", "CT"), ("PET", "PT")):
            write_dicom_series(os.path.join(dicom_root, case, visit, folder), modality, n_slices=size, rows=size,
                               columns=size, identity={"PatientID": case}, pixel_spacing=(2.0, 2.0), slice_thickness=2.0)
        driver = _load_script(os.path.join(os.path.dirname(os.path.abspath(__file__)), "01_convert.py"), "convert_driver_stage_2")
        driver.CONFIG.update({"root": None, "runs": {"training": {"dicom": dicom_root}}, "output_dir": work,
                              "only_runs": [], "only_cases": [], "max_cases_per_run": 0, "recompute": False})
        with contextlib.redirect_stdout(io.StringIO()):
            assert driver.main() == 0

        # The mask on the grid of the CT: liver, aorta, L3, a heart with a left atrium (labels 44 and 45).
        mask = np.zeros((size,) * 3, dtype=np.int16)
        mask[2:12, 2:12, 2:12] = 5
        mask[14:22, 2:10, 2:10] = 20
        mask[12:22, 12:22, 6:18] = 44
        mask[14:18, 14:18, 8:12] = 45
        mask[2:8, 12:22, 4:20] = 7
        ct_path = os.path.join(work, case, visit, "CT", f"{case}_CT.nii.gz")
        pet_path = os.path.join(work, case, visit, "PT", f"{case}_PT.nii.gz")
        image = sitk.GetImageFromArray(mask.transpose())
        image.CopyInformation(sitk.ReadImage(ct_path))
        mask_path = os.path.join(work, case, visit, "TotalSegmentatorResults", "output.nii")
        os.makedirs(os.path.dirname(mask_path))
        sitk.WriteImage(image, mask_path, imageIO="NiftiImageIO")

        extract = _load_script(CONFIG["extract_script"], "extract_stage_2_front_end")
        run = {"cases": work, "conversions": work}
        assert extract.visit_name(run, case) == visit
        paths = extract.case_paths(run, case)
        assert paths["segmentation"] == mask_path and paths["ct"] == ct_path, paths
        assert paths["pet_resampled"] is None and paths["pet_source"] == pet_path, paths

        parameters = extract.pipeline_parameters(extract.load_parameters(CONFIG["parameter_file"]))
        rows = extract.process_case(run, case, parameters)
        assert [row["region"] for row in rows] == ["liver", "aorta", "vertebrae_L3", "l3 no cortical bone",
                                                  "liver_postprocessed", "aorta_postprocessed_heart_height"], rows
        assert all(row["pet_source_file"] == f"{case}_PT.nii.gz" and row["ct_source_folder"] == "CT" for row in rows)
        assert all(row["count_voxels"] > 0 for row in rows), [(row["region"], row["count_voxels"]) for row in rows]

        pet = np.asanyarray(nib.load(pet_path).dataobj).astype(np.float64)
        by_region = {row["region"]: row for row in rows}
        for label, region in ((5, "liver"), (7, "aorta"), (20, "vertebrae_L3")):
            selected = mask == label
            row = by_region[region]
            assert row["count_voxels"] == int(selected.sum()), (region, row["count_voxels"], int(selected.sum()))
            assert abs(row["volume_ml"] - selected.sum() * 8.0 / 1000.0) < 1e-9, region
            assert abs(row["mean"] - pet[selected].mean()) <= 1e-4 * abs(pet[selected].mean()), (region, row["mean"], pet[selected].mean())

        # A folder "Visit01" beside the other one wins.
        os.makedirs(os.path.join(work, case, "Visit01"))
        assert extract.visit_name(run, case) == "Visit01"
    return (f"the case of the front end (visit '{visit}') found by stage 2: CT in CT/, SUV image in PT/, mask beside them; "
            f"6 regions computed, the raw regions equal a second computation from the written files; Visit01 wins where it exists")


# ============================================================
# PHANTOM BUILDERS
# ============================================================


def build_phantom_V(with_focus=False):
    """Vertebral body phantom: three concentric shells, 64 mm cube, 1 mm voxels.

    +-------------------+-------------+--------+----------------------------+
    | region            | CT indices  | voxels | HU                         |
    +-------------------+-------------+--------+----------------------------+
    | cortical bone     | 20..43 \\ 22..41 |  5824 | 1200                   |
    | boundary shell    | 22..41 \\ 23..40 |  2168 | exactly 800            |
    | marrow            | 23..40      |   5832 | 150                        |
    | object, injected mask | 20..43  |  13824 |                            |
    +-------------------+-------------+--------+----------------------------+

    The boundary shell at exactly 800 HU is what makes the strict and the
    non-strict reading of the threshold distinguishable. The PET field is
    constant, so this phantom tests volumes, not SUV values.

    ``with_focus`` adds a sclerotic focus of 4 x 4 x 4 voxels at 1200 HU in
    the middle of the marrow (indices 30..33). Without it both operation
    orders happen to give the same result and the order test is powerless.
    """
    size = 64
    ct = np.full((size,) * 3, -200.0)
    ct[20:44, 20:44, 20:44] = 1200.0
    ct[22:42, 22:42, 22:42] = 800.0
    ct[23:41, 23:41, 23:41] = 150.0
    if with_focus:
        ct[30:34, 30:34, 30:34] = 1200.0
    segmentation = np.zeros((size,) * 3, dtype=np.int16)
    segmentation[20:44, 20:44, 20:44] = 20  # vertebrae_L3
    pet = np.full((size,) * 3, 4.0)
    return segmentation, ct, pet


def build_phantom_C():
    """Aorta component phantom: one solid cube plus a detached artefact plate.

    Main body: cube 20 x 20 x 20 = 8000 voxels at indices 14..33.
    Artefact:  plate 30 x 30 x 3 = 2700 voxels at [2:32, 2:32, 2:5].
    """
    size = 48
    mask = np.zeros((size,) * 3, dtype=bool)
    mask[14:34, 14:34, 14:34] = True
    mask[2:32, 2:32, 2:5] = True
    return mask


def build_phantom_P(asymmetric=False):
    """End-to-end phantom with analytically predictable SUV values.

    CT grid 96 mm cube at 1 mm, PET grid 48 mm cube at 2 mm, both with origin
    at the corner, so the CT index equals the millimetre coordinate.

    The PET activity field is a polynomial of degree two in z. Cubic B-splines
    reproduce polynomials up to degree three exactly, so the interpolated
    value at every CT voxel centre is the analytic function value and mean,
    median and max are computable in closed form.

    Returns the CT image, the PET image and the injected mask.
    """
    import SimpleITK as sitk

    ct_size, ct_spacing = 96, 1.0
    pet_size, pet_spacing = 48, 2.0
    a0, curvature, z_centre = 10_000.0, 20.0, 47.5

    ct = np.full((ct_size,) * 3, -1000.0, np.float32)
    mask = np.zeros((ct_size,) * 3, dtype=bool)
    if asymmetric:
        # Three pairwise different edge lengths: 40 x 32 x 24 = 30 720 voxels.
        # An axis swap between the numpy (z, y, x) and the SimpleITK (x, y, z)
        # order is invisible on a cube and obvious here.
        box = (slice(20, 60), slice(28, 60), slice(34, 58))
    else:
        box = (slice(28, 68),) * 3
    ct[box] = 60.0
    mask[box] = True

    ct_image = sitk.GetImageFromArray(ct)
    ct_image.SetSpacing((ct_spacing,) * 3)
    ct_image.SetOrigin((0.0,) * 3)

    z = np.arange(pet_size) * pet_spacing
    activity = a0 + curvature * (z - z_centre) ** 2
    pet = np.broadcast_to(activity[:, None, None], (pet_size,) * 3).astype(np.float32)
    pet_image = sitk.GetImageFromArray(np.ascontiguousarray(pet))
    pet_image.SetSpacing((pet_spacing,) * 3)
    pet_image.SetOrigin((0.0,) * 3)

    return ct_image, pet_image, mask


def _resample_like(pet_image, reference_image, interpolator=None):
    import SimpleITK as sitk

    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(reference_image.GetSpacing())
    resample.SetSize(reference_image.GetSize())
    resample.SetOutputDirection(reference_image.GetDirection())
    resample.SetOutputOrigin(reference_image.GetOrigin())
    resample.SetInterpolator(interpolator if interpolator is not None else sitk.sitkBSpline)
    return sitk.GetArrayFromImage(sitk.Cast(resample.Execute(pet_image), sitk.sitkFloat32))


def _close(value, want, relative=None):
    relative = CONFIG["phantom_rel_tolerance"] if relative is None else relative
    return abs(value - want) <= relative * abs(want)


# ============================================================
# TESTS -- EROSION
# ============================================================


def test_erosion_cube_table():
    """Erosion of a solid 20-voxel cube, all four target fractions."""
    cube = np.zeros((40,) * 3, dtype=bool)
    cube[10:30, 10:30, 10:30] = True
    expected = {0.75: (8000, 0), 0.50: (4096, 2), 0.20: (1728, 4), 0.10: (1000, 5)}
    seen = {}
    for tau, (want_voxels, want_steps) in expected.items():
        mask, _, steps = relative_erosion(cube, tau, kernel_size=3)
        assert int(mask.sum()) == want_voxels, (tau, int(mask.sum()), want_voxels)
        assert steps == want_steps, (tau, steps, want_steps)
        seen[tau] = int(mask.sum())
    return f"cube n=20: {seen}"


def test_erosion_tau_one_leaves_mask_untouched():
    cube = np.zeros((40,) * 3, dtype=bool)
    cube[10:30, 10:30, 10:30] = True
    mask, fraction, steps = relative_erosion(cube, 1.0, kernel_size=3)
    assert steps == 0 and fraction == 1.0, (steps, fraction)
    assert np.array_equal(mask, cube)
    return "tau = 1.0: mask identical, zero steps"


def test_erosion_threshold_is_inclusive():
    """Convention C4: a ratio exactly on the threshold is accepted.

    Cube n = 20, tau = 0.125. The fifth step gives 1000 / 8000 = 0.125
    exactly. With ``>`` instead of ``>=`` the step would be rejected and the
    mask would stay at 1728 voxels -- a factor of 1.7 in volume.
    """
    cube = np.zeros((40,) * 3, dtype=bool)
    cube[10:30, 10:30, 10:30] = True
    mask, fraction, steps = relative_erosion(cube, 0.125, kernel_size=3)
    assert int(mask.sum()) == 1000, int(mask.sum())
    assert steps == 5, steps
    assert abs(fraction - 0.125) < 1e-15, fraction
    return "exact threshold accepted: 1000 voxels; a strict > would give 1728"


def test_erosion_border_value():
    """Convention C5: border_value = 0, a mask is eroded from the image edge."""
    from scipy.ndimage import binary_erosion as scipy_erosion

    block = np.zeros((20, 20, 20), dtype=bool)
    block[0:10, 5:15, 5:15] = True  # touches the face x = 0
    kernel = np.ones((3, 3, 3), dtype=bool)
    at_zero = int(scipy_erosion(block, kernel).sum())
    at_one = int(scipy_erosion(block, kernel, border_value=1).sum())
    assert at_zero == 512, at_zero
    assert at_one == 576, at_one
    mask, _, _ = relative_erosion(block, 0.5, kernel_size=3)
    assert int(mask.sum()) == at_zero, (int(mask.sum()), at_zero)
    return f"border_value=0 gives {at_zero} voxels, border_value=1 would give {at_one}"


def test_erosion_bounding_box_is_exact():
    """The bounding box optimisation must not change a single voxel."""
    rng = np.random.default_rng(20260902)
    for trial in range(3):
        mask = np.zeros((60, 55, 50), dtype=bool)
        mask[8:40, 6:44, 10:38] = True
        holes = rng.integers(0, 2, size=(32, 38, 28)).astype(bool)
        mask[8:40, 6:44, 10:38] &= (holes | rng.integers(0, 2, size=(32, 38, 28)).astype(bool))
        mask[0:6, 0:6, 0:6] = True  # a component touching the image corner
        fast = relative_erosion(mask, 0.2, kernel_size=3)
        slow = relative_erosion_uncropped(mask, 0.2, kernel_size=3)
        assert np.array_equal(fast[0], slow[0]), trial
        assert fast[1] == slow[1] and fast[2] == slow[2], (fast[1:], slow[1:])
    return "cropped and uncropped erosion identical on three random masks"


def test_grid_search_selection_matches_pipeline():
    """The grid search and the pipeline must select the same mask.

    They do not share a function. The pipeline erodes with a one-step
    look-ahead (``relative_erosion``); the grid search
    (``gridsearch.precompute_relative_erosions`` plus
    ``select_mask_for_fraction``) builds the whole erosion series first and
    then picks the last mask whose fraction is at or above the target. Two
    implementations of one rule must not drift apart.

    This test runs the released grid search functions and compares them
    against the pipeline on random masks. If it fails, the hyperparameter that
    was selected does not belong to the masks that were measured.
    """
    gridsearch = _import_grid_search()
    if gridsearch is None:
        return "SKIPPED: scikit-learn is not installed"

    rng = np.random.default_rng(20260912)
    comparisons = 0
    for _ in range(20):
        mask = np.zeros((50, 50, 50), dtype=bool)
        extent = rng.integers(12, 30, 3)
        start = rng.integers(3, 15, 3)
        mask[start[0]:start[0] + extent[0],
             start[1]:start[1] + extent[1],
             start[2]:start[2] + extent[2]] = True
        if rng.random() < 0.5:  # an internal hole, as HU de-masking leaves them
            mask[start[0] + 2:start[0] + 5,
                 start[1] + 2:start[1] + 5,
                 start[2] + 2:start[2] + 5] = False
        for tau in (0.1, 0.2, 0.3, 0.5):
            pipeline = relative_erosion(mask, tau, kernel_size=3)
            grid = gridsearch.select_mask_for_fraction(gridsearch.precompute_relative_erosions(mask), tau)
            assert np.array_equal(pipeline[0], grid[0]), (tau, pipeline[2], grid[2])
            assert pipeline[2] == grid[2], (tau, pipeline[2], grid[2])
            comparisons += 1
    return f"identical mask and step count in all {comparisons} comparisons"


# The five validation sets of the search on the 74 cases of the development
# cohort, positions in the sorted case list: the "Validation Indices" of
# the single-fold tables of the three frozen searches, identical in all three runs.
_FROZEN_GRID_FOLDS = (
    (7, 22, 26, 28, 33, 34, 40, 42, 43, 50, 51, 54, 56, 61, 65),
    (2, 4, 6, 11, 27, 45, 48, 49, 53, 55, 57, 59, 66, 69, 73),
    (3, 10, 14, 19, 29, 30, 31, 32, 35, 41, 52, 60, 62, 63, 71),
    (0, 5, 8, 13, 15, 16, 17, 18, 20, 24, 25, 37, 46, 68, 72),
    (1, 9, 12, 21, 23, 36, 38, 39, 44, 47, 58, 64, 67, 70),
)


def _import_grid_search():
    """The grid search module, or None if scikit-learn is not installed."""
    try:
        import sklearn  # noqa: F401
    except ImportError:
        return None
    import gridsearch
    return gridsearch


def test_grid_search_folds_are_the_frozen_ones():
    """The five folds are the ones of the reported search.

    ``split_data`` uses scikit-learn's ``KFold`` (five splits, shuffled,
    ``random_state=0``) on the sorted case list. The folds are positions in
    that list, so a different order of the cases, or a change in how
    scikit-learn shuffles, would move cases between folds and change every
    cross-validated number. The expected folds are written into this test.
    """
    gridsearch = _import_grid_search()
    if gridsearch is None:
        return "SKIPPED: scikit-learn is not installed"
    folds = gridsearch.split_data([{}] * 74)
    validation = tuple(tuple(int(i) for i in held_out) for _, held_out in folds)
    assert validation == _FROZEN_GRID_FOLDS, "the folds differ from the frozen search"
    for training, held_out in folds:
        assert sorted(list(training) + list(held_out)) == list(range(74))
        assert not set(training) & set(held_out)
    return "the five folds of 74 cases equal the frozen ones (sizes 15, 15, 15, 15, 14)"


def test_grid_selection_reproduced_from_shipped_tables():
    """The marked steps of the shipped grid tables follow from their own numbers, without any image.

    Each ``results/figures_input/grid_*.csv`` is the summary of one search with the four columns of
    ``annotate_selection``. The columns are dropped and ``annotate_selection`` is applied again with the
    ``selection`` of ``05_gridsearch.py`` and the target of the table; every mark comes back cell for cell.
    The selected rows are those of the manuscript: aorta tau = 0.20, liver tau = 0.10, L3 800 HU with tau = 0.10.
    """
    import pandas as pd

    grid = _import_grid_search()
    if grid is None:
        return "SKIPPED: scikit-learn is not installed"
    folder = CONFIG["grid_tables_dir"]
    tables = {"aorta_suvmedian": "median", "aorta_suvmean": "mean", "liver_suvmedian": "median",
              "l3_suvmedian": "median", "aorta_suvmax": "max", "liver_suvmax": "max", "l3_suvmax": "max"}
    skip = _skipped_without(*[(name, os.path.join(folder, f"grid_{name}.csv")) for name in tables])
    if skip:
        return skip
    selection = _load_script(CONFIG["grid_script"], "grid_driver").CONFIG["selection"]
    rule = {key: selection[key] for key in ("mae_tolerance", "slope_range", "intercept_abs_max")}
    marks = ["Within tolerance band", "Passes plausibility filter", "Considered for selection", "Selected"]
    chosen = {}
    for name, metric in tables.items():
        shipped = pd.read_csv(os.path.join(folder, f"grid_{name}.csv"), keep_default_na=False)
        numbers = shipped.drop(columns=marks).apply(pd.to_numeric, errors="coerce")
        again = grid.annotate_selection(numbers, metric=metric, **rule)
        for column in marks:
            assert list(again[column]) == list(shipped[column]), (name, column)
        row = again[again["Selected"] == "yes"]
        if metric != "max":
            assert len(row) == 1, (name, len(row))
            chosen[name] = row.iloc[0]
    assert abs(float(chosen["aorta_suvmedian"]["Alpha"]) - 0.20) < 1e-9
    assert abs(float(chosen["liver_suvmedian"]["Alpha"]) - 0.10) < 1e-9
    assert abs(float(chosen["l3_suvmedian"]["Alpha"]) - 0.10) < 1e-9 and float(chosen["l3_suvmedian"]["HU_Cutoff"]) == 800
    return (f"{len(tables)} shipped grid tables, every mark reproduced; aorta 0.20, liver 0.10, L3 800 HU with 0.10")


def _write_grid_search_cohort(root, n_cases=16):
    """A small cohort on disk in the layout the grid search reads.

    Returns the two roots, the reader values and the arrays per case. Besides the
    ``n_cases`` complete cases there is one without a reader value and one without
    a segmentation; ``prepare_data`` has to leave both out.
    """
    import nibabel as nib

    rng = np.random.default_rng(20260920)
    conversions = os.path.join(root, "conversions")
    cases = os.path.join(root, "segmentations")
    shape = (34, 30, 28)
    reference, arrays = {}, {}

    def write(name, with_segmentation=True, with_reference=True):
        segmentation = np.zeros(shape, dtype=np.uint8)
        number = int(name[1:])
        segmentation[3 + number % 3:15 + number % 3 + number % 4, 3:17, 4:16 + number % 5] = 5
        pet = (1.0 + rng.integers(0, 64, shape) / 16.0).astype(np.float32)
        visit_pet = os.path.join(conversions, name, "Visit01", "PET_SUV_interpolated")
        visit_seg = os.path.join(cases, name, "Visit01", "TotalSegmentatorResults")
        os.makedirs(visit_pet)
        os.makedirs(visit_seg)
        nib.save(nib.Nifti1Image(pet, np.eye(4)), os.path.join(visit_pet, "pet.nii.gz"))
        if with_segmentation:
            nib.save(nib.Nifti1Image(segmentation, np.eye(4)), os.path.join(visit_seg, "output.nii"))
        if with_reference:
            reference[name] = 1.5 + int(rng.integers(0, 40)) / 20.0
        arrays[name] = (segmentation, pet.astype(np.float64))

    for number in range(1, n_cases + 1):
        write(f"C{number:02d}")
    write(f"C{n_cases + 1:02d}", with_reference=False)
    write(f"C{n_cases + 2:02d}", with_segmentation=False)
    return conversions, cases, reference, arrays


def test_grid_search_on_a_synthetic_cohort():
    """The cross-validation of the grid search, checked against a second computation.

    Sixteen synthetic cases are written to disk in the layout the search reads. The
    test lists them, makes the folds, runs ``cross_validate_relative`` and compares every
    figure of both result tables with a computation that takes the mask from the pipeline's
    ``relative_erosion`` and the metrics straight from numpy. So this compares the two
    erosion routes as well as the arithmetic of the cross-validation: chosen erosion steps,
    volume fractions, predictions, the mean absolute error, the regression and the mean and
    standard deviation over the folds. It also checks that a case without a reference value
    or without a segmentation is left out and named in the log, and that the per-case
    interim result reproduces the table.
    """
    import contextlib
    import io

    gridsearch = _import_grid_search()
    if gridsearch is None:
        return "SKIPPED: scikit-learn is not installed"
    try:
        import nibabel  # noqa: F401
    except ImportError:
        return "SKIPPED: nibabel is not installed"
    import pandas as pd
    from scipy.stats import linregress

    with tempfile.TemporaryDirectory() as root:
        conversions, cases, reference, arrays = _write_grid_search_cohort(root)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            data = gridsearch.prepare_data(conversions, cases, reference)
        assert [p["PatientID"] for p in data] == [f"C{n:02d}" for n in range(1, 17)], "not the sixteen complete cases in order"
        assert "Skipped C17_Visit01: no reference value" in log.getvalue()
        assert "Skipped C18_Visit01: no segmentation" in log.getvalue()

        folds = gridsearch.split_data(data)
        alphas = [1.0, 0.6, 0.3, 0.1]
        cache_dir = os.path.join(root, "interim")
        with contextlib.redirect_stdout(log):
            single, summary = gridsearch.cross_validate_relative(
                data, folds, alphas, gridsearch.LIVER, [{}], cache_dir=cache_dir)
        assert len(single) == len(alphas) * 5 and len(summary) == len(alphas)
        # A target fraction below the end of the erosion series is refused, with the limit in the message.
        try:
            gridsearch.cross_validate_relative(data, folds, [0.3, 0.05], gridsearch.LIVER, [{}], cache_dir=cache_dir)
        except ValueError as error:
            assert "below 0.1" in str(error) and "0.05" in str(error), str(error)
        else:
            raise AssertionError("a target fraction of 0.05 was accepted")

        reachable = set()
        for alpha in alphas:
            fold_rows = []
            for fold_idx, (_, held_out) in enumerate(folds, 1):
                keys, steps, fractions, means, medians, maxima, refs = [], [], [], [], [], [], []
                for i in held_out:
                    name = data[i]["PatientID"]
                    segmentation, pet = arrays[name]
                    mask, fraction, iterations = relative_erosion(segmentation == 5, alpha, kernel_size=3)
                    values = pet[mask]
                    keys.append(f"{name}_Visit01")
                    steps.append(iterations)
                    fractions.append(float(fraction))
                    means.append(float(values.mean()))
                    medians.append(float(np.median(values)))
                    maxima.append(float(values.max()))
                    refs.append(reference[name])
                reachable.add(tuple(steps))
                row = single[(single["Alpha"] == alpha) & (single["Fold"] == fold_idx)].iloc[0]
                assert row["Used Patient Keys"] == keys
                assert row["Used Erosion Iterations"] == steps, (alpha, fold_idx)
                np.testing.assert_allclose(row["Used Actual Fractions"], fractions, rtol=0, atol=1e-15)
                np.testing.assert_allclose(row["Mean Predictions"], means, rtol=1e-13)
                np.testing.assert_allclose(row["Median Predictions"], medians, rtol=1e-13)
                np.testing.assert_allclose(row["Max Predictions"], maxima, rtol=1e-13)
                assert row["Reference Values"] == refs
                assert row["Validation Indices"] == [int(i) for i in held_out]
                mae_mean = np.mean(np.abs(np.array(means) - refs))
                mae_median = np.mean(np.abs(np.array(medians) - refs))
                slope, intercept, corr, _, _ = linregress(refs, medians)
                mae_max = np.mean(np.abs(np.array(maxima) - refs))
                slope_max, intercept_max, corr_max, _, _ = linregress(refs, maxima)
                for column, value in (("MAE_Mean", mae_mean), ("MAE_Median", mae_median), ("Slope_Median", slope),
                                      ("Intercept_Median", intercept), ("Corr_Median", corr), ("MAE_Max", mae_max),
                                      ("Slope_Max", slope_max), ("Intercept_Max", intercept_max), ("Corr_Max", corr_max)):
                    np.testing.assert_allclose(row[column], value, rtol=1e-12, atol=1e-13, err_msg=column)
                fold_rows.append((mae_mean, mae_median, slope, intercept, corr, mae_max, slope_max, intercept_max, corr_max))
            aggregated = summary[summary["Alpha"] == alpha].iloc[0]
            table = np.array(fold_rows)
            np.testing.assert_allclose(aggregated["MAE_Mean_Mean"], table[:, 0].mean(), rtol=1e-12)
            np.testing.assert_allclose(aggregated["MAE_Mean_SD"], table[:, 0].std(ddof=1), rtol=1e-12)
            np.testing.assert_allclose(aggregated["MAE_Median_Mean"], table[:, 1].mean(), rtol=1e-12)
            np.testing.assert_allclose(aggregated["MAE_Median_SD"], table[:, 1].std(ddof=1), rtol=1e-12)
            np.testing.assert_allclose(aggregated["Slope_Median"], table[:, 2].mean(), rtol=1e-12)
            np.testing.assert_allclose(aggregated["Intercept_Median"], table[:, 3].mean(), rtol=1e-12)
            np.testing.assert_allclose(aggregated["Corr_Median"], table[:, 4].mean(), rtol=1e-12)
            np.testing.assert_allclose(aggregated["MAE_Max_Mean"], table[:, 5].mean(), rtol=1e-12)
            np.testing.assert_allclose(aggregated["MAE_Max_SD"], table[:, 5].std(ddof=1), rtol=1e-12)
            np.testing.assert_allclose(aggregated["Slope_Max"], table[:, 6].mean(), rtol=1e-12)
            np.testing.assert_allclose(aggregated["Intercept_Max"], table[:, 7].mean(), rtol=1e-12)
            np.testing.assert_allclose(aggregated["Corr_Max"], table[:, 8].mean(), rtol=1e-12)
        assert len(reachable) > 1, "the target fractions all pick the same step: the test does not discriminate"

        # A second run reads the interim results and reproduces both tables.
        again_log = io.StringIO()
        with contextlib.redirect_stdout(again_log):
            single_again, summary_again = gridsearch.cross_validate_relative(
                data, folds, alphas, gridsearch.LIVER, [{}], cache_dir=cache_dir)
        assert again_log.getvalue().count("(interim result)") == 16 and "(computed)" not in again_log.getvalue()
        assert single.astype(str).equals(single_again.astype(str)) and summary.astype(str).equals(summary_again.astype(str))
        assert all(os.path.isfile(gridsearch.cache_path(cache_dir, gridsearch.LIVER, {}, p)) for p in data)
    return (f"{len(alphas)} target fractions x 5 folds on 16 cases equal the pipeline erosion and numpy to 1e-12; "
            "2 incomplete cases left out and named; the interim results reproduce the tables; a target fraction of "
            "0.05 is refused")


def test_grid_search_selection_of_the_best_alpha():
    """The rule that picks the configuration: lowest error band, plausible fit, most stable.

    Among the configurations within ``mae_tolerance`` of the lowest MAE of the SUVmedian, those
    whose slope and intercept are plausible are kept and the one with the smallest standard deviation
    over the folds is chosen; nothing plausible is an error, not a silent pick.
    """
    gridsearch = _import_grid_search()
    if gridsearch is None:
        return "SKIPPED: scikit-learn is not installed"
    import pandas as pd

    summary = pd.DataFrame({
        "Alpha": [0.5, 0.4, 0.3, 0.2],
        "MAE_Median_Mean": [0.199, 0.195, 0.190, 0.300],
        "MAE_Median_SD": [0.050, 0.010, 0.030, 0.010],
        "Slope_Median": [1.0, 1.0, 1.0, 1.0],
        "Intercept_Median": [0.0, 0.0, 0.0, 0.0],
    })
    rule = {"mae_tolerance": 0.01, "slope_range": (0.8, 1.2), "intercept_abs_max": 0.25}
    best, candidates = gridsearch.select_best_alpha(summary, **rule)
    assert best["Alpha"] == 0.4 and list(candidates["Alpha"]) == [0.4, 0.3, 0.5], (best["Alpha"], list(candidates["Alpha"]))
    # 0.2 is outside the band, although its SD is small.

    implausible = summary.copy()
    implausible.loc[1, "Slope_Median"] = 1.5
    best, _ = gridsearch.select_best_alpha(implausible, **rule)
    assert best["Alpha"] == 0.3, "an implausible slope must drop the candidate"
    implausible.loc[[0, 2], "Intercept_Median"] = 0.5
    try:
        gridsearch.select_best_alpha(implausible, **rule)
    except RuntimeError:
        pass
    else:
        raise AssertionError("no plausible candidate must raise")
    try:
        gridsearch.select_best_alpha(summary.drop(columns=["Slope_Median"]), **rule)
    except ValueError:
        pass
    else:
        raise AssertionError("a missing column must raise")
    return "band, plausibility and stability order as specified; nothing plausible and missing columns raise"


def test_grid_search_selection_metric():
    """The rule reads the median columns by default and the mean columns on request, and nothing else changes.

    ``metric`` only decides which group of columns is read (MAE_*_Mean, MAE_*_SD, Slope_*, Intercept_*). The default
    and ``"median"`` are the rule of the manuscript, so both give the same row and the same candidates in the
    same order. ``"mean"`` reads the mean columns and ``"max"`` the SUVmax columns (the target of the sensitivity
    analysis) in the same four steps: here each group is built to give another answer than the others, with a slope
    that is implausible in one row, so that a rule that read the wrong group, or applied the plausibility filter to
    the wrong group, would choose differently. A missing column of the chosen group, or an unknown metric, is an error.
    """
    gridsearch = _import_grid_search()
    if gridsearch is None:
        return "SKIPPED: scikit-learn is not installed"
    import pandas as pd

    summary = pd.DataFrame({
        "Alpha": [0.5, 0.4, 0.3, 0.2],
        "MAE_Median_Mean": [0.199, 0.195, 0.190, 0.300],
        "MAE_Median_SD": [0.050, 0.010, 0.030, 0.010],
        "Slope_Median": [1.0, 1.0, 1.0, 1.0],
        "Intercept_Median": [0.0, 0.0, 0.0, 0.0],
        "MAE_Mean_Mean": [0.100, 0.300, 0.105, 0.290],
        "MAE_Mean_SD": [0.020, 0.010, 0.005, 0.010],
        "Slope_Mean": [1.0, 1.0, 1.0, 1.0],
        "Intercept_Mean": [0.0, 0.0, 0.0, 0.0],
        "MAE_Max_Mean": [0.200, 0.100, 0.300, 0.105],
        "MAE_Max_SD": [0.050, 0.020, 0.010, 0.005],
        "Slope_Max": [1.0, 1.0, 1.0, 1.0],
        "Intercept_Max": [0.0, 0.0, 0.0, 0.0],
    })
    rule = {"mae_tolerance": 0.01, "slope_range": (0.8, 1.2), "intercept_abs_max": 0.25}

    default_best, default_kept = gridsearch.select_best_alpha(summary, **rule)
    median_best, median_kept = gridsearch.select_best_alpha(summary, metric="median", **rule)
    assert default_best["Alpha"] == 0.4 and list(default_kept["Alpha"]) == [0.4, 0.3, 0.5]
    assert default_best.equals(median_best) and default_kept.equals(median_kept), "the default is not the median rule"

    mean_best, mean_kept = gridsearch.select_best_alpha(summary, metric="mean", **rule)
    assert mean_best["Alpha"] == 0.3 and list(mean_kept["Alpha"]) == [0.3, 0.5], (mean_best["Alpha"], list(mean_kept["Alpha"]))

    # SUVmax as the target: a third group of columns, built to give a third answer (0.2, then 0.4 in the band).
    max_best, max_kept = gridsearch.select_best_alpha(summary, metric="max", **rule)
    assert max_best["Alpha"] == 0.2 and list(max_kept["Alpha"]) == [0.2, 0.4], (max_best["Alpha"], list(max_kept["Alpha"]))
    off_slope = summary.copy()
    off_slope.loc[3, "Slope_Max"] = 1.5
    assert gridsearch.select_best_alpha(off_slope, metric="max", **rule)[0]["Alpha"] == 0.4, "the filter of the max rule reads Slope_Max"
    assert gridsearch.select_best_alpha(off_slope, metric="mean", **rule)[0]["Alpha"] == 0.3, "and the mean rule does not"

    # The plausibility filter of the mean rule reads the mean columns: an implausible slope of the mean drops the
    # best row, the same slope in the median columns changes nothing.
    implausible = summary.copy()
    implausible.loc[2, "Slope_Mean"] = 1.5
    assert gridsearch.select_best_alpha(implausible, metric="mean", **rule)[0]["Alpha"] == 0.5
    implausible = summary.copy()
    implausible.loc[2, "Slope_Median"] = 1.5
    assert gridsearch.select_best_alpha(implausible, metric="mean", **rule)[0]["Alpha"] == 0.3

    # Each rule needs only its own group of columns.
    median_columns = ["MAE_Median_Mean", "MAE_Median_SD", "Slope_Median", "Intercept_Median"]
    mean_columns = ["MAE_Mean_Mean", "MAE_Mean_SD", "Slope_Mean", "Intercept_Mean"]
    max_columns = ["MAE_Max_Mean", "MAE_Max_SD", "Slope_Max", "Intercept_Max"]
    assert gridsearch.select_best_alpha(summary.drop(columns=median_columns + max_columns), metric="mean", **rule)[0]["Alpha"] == 0.3
    assert gridsearch.select_best_alpha(summary.drop(columns=mean_columns + max_columns), **rule)[0]["Alpha"] == 0.4
    assert gridsearch.select_best_alpha(summary.drop(columns=median_columns + mean_columns), metric="max", **rule)[0]["Alpha"] == 0.2
    for call, error in ((lambda: gridsearch.select_best_alpha(summary.drop(columns=["Slope_Mean"]), metric="mean", **rule), ValueError),
                        (lambda: gridsearch.select_best_alpha(summary.drop(columns=["Slope_Max"]), metric="max", **rule), ValueError),
                        (lambda: gridsearch.select_best_alpha(summary, metric="average", **rule), ValueError)):
        try:
            call()
        except error:
            continue
        raise AssertionError("a missing column or an unknown metric must raise")
    return "default and median give the same rule; mean reads the mean columns (chooses another row, own plausibility filter); bad metric raises"


def _aorta_search_phantom():
    """A small volume with an aorta, a heart with one stray voxel far away, and a left atrium that cuts the aorta ventrally."""
    rng = np.random.default_rng(22)
    segmentation = np.zeros((40, 40, 60), dtype=np.uint8)
    segmentation[5:35, 5:35, 20:40] = 46             # heart, z 20 to 39
    segmentation[10:30, 14:34, 5:55] = 7             # aorta, a box that reaches beyond the heart in z; it takes its voxels from the heart
    segmentation[31:34, 25:30, 25:35] = 45           # left atrium beside the aorta, mean y = 27
    segmentation[2, 2, 55] = 44                      # a stray heart voxel far above: the way of the pipeline ignores it
    pet = rng.uniform(1.0, 5.0, segmentation.shape).astype(np.float32).astype(np.float64)
    return segmentation, pet


def test_grid_search_aorta_follows_the_pipeline():
    """The aorta search measures the mask of the pipeline: same crop, same erosion step, same ventral correction, same numbers.

    On a small volume with a stray heart voxel and a left atrium, written to disk in the layout the search reads:
    ``precompute_patient`` of the aorta erodes the crop of the pipeline (component of the heart map, not the stray
    voxel), corrects ventrally behind the erosion and measures on the corrected mask. At tau = 0.10 the step it
    picks is the erosion step of ``postprocess_aorta`` (the pipeline), its mask is the mask ``postprocess_aorta``
    returns, and count, mean, median and maximum of the PET values are the pipeline's.
    """
    gridsearch = _import_grid_search()
    if gridsearch is None:
        return "SKIPPED: scikit-learn is not installed"
    try:
        import nibabel as nib
    except ImportError:
        return "SKIPPED: nibabel is not installed"

    segmentation, pet = _aorta_search_phantom()
    with tempfile.TemporaryDirectory() as root:
        seg_path, pet_path = os.path.join(root, "seg.nii"), os.path.join(root, "pet.nii.gz")
        nib.save(nib.Nifti1Image(segmentation, np.eye(4)), seg_path)
        nib.save(nib.Nifti1Image(pet.astype(np.float32), np.eye(4)), pet_path)
        patient = {"PatientID": "P", "Visit": "V", "SEG_path": seg_path, "PET_path": pet_path}
        steps = gridsearch.precompute_patient(patient, gridsearch.AORTA, {})["erosions"]

    picked = gridsearch.select_step_for_fraction(steps, 0.10)
    statistics, final_mask, iterations = postprocess_aorta(segmentation, pet, 1.0, 0.10, ventral_correction=True)
    assert iterations >= 3, "the phantom has to erode several steps for the test to say anything"
    assert picked["iteration"] == iterations, (picked["iteration"], iterations)
    assert picked["n_values"] == statistics["count_voxels"], (picked["n_values"], statistics["count_voxels"])
    for key in ("mean", "median", "max"):
        assert abs(picked[key] - statistics[key]) <= 1e-12 * abs(statistics[key]), (key, picked[key], statistics[key])

    series = gridsearch.precompute_relative_erosions(gridsearch.AORTA.raw_mask(segmentation, None, {}))
    mask, fraction, iteration = gridsearch.select_mask_for_fraction(series, 0.10)
    assert iteration == iterations
    assert np.array_equal(gridsearch.AORTA.final_mask(mask, segmentation, {}), final_mask), "the search measures another mask"
    assert int(mask.sum()) > int(final_mask.sum()), "the ventral correction removes voxels in this phantom"

    assert all("max" in step for step in steps), "the SUVmax of each step is kept"
    return (f"tau = 0.10: erosion step {iterations}, {statistics['count_voxels']} voxels, mean, median and maximum equal "
            "the pipeline's")


def test_grid_table_marks_the_steps_of_the_rule():
    """The full grid table shows how the chosen row comes about: band, filter, considered, selected.

    ``annotate_selection`` adds four columns to the summary of a search: ``Within tolerance band`` (the MAE of the target
    is within ``mae_tolerance`` of the lowest one), ``Passes plausibility filter`` (slope and intercept of the target),
    ``Considered for selection`` (every row: the search space holds only the configurations the pipeline realises, no
    row is computed and left out) and ``Selected`` (the one row ``select_best_alpha`` chooses). It reads the columns of the
    target it is given.
    """
    import pandas as pd

    gridsearch = _import_grid_search()
    if gridsearch is None:
        return "SKIPPED: scikit-learn is not installed"
    rule = {"mae_tolerance": 0.01, "slope_range": (0.8, 1.2), "intercept_abs_max": 0.25}

    frame = pd.DataFrame({
        "Alpha": [0.5, 0.4, 0.3, 0.2],
        "MAE_Median_Mean": [0.199, 0.195, 0.190, 0.300], "MAE_Median_SD": [0.050, 0.010, 0.030, 0.010],
        "Slope_Median": [1.0, 1.0, 1.0, 1.0], "Intercept_Median": [0.0, 0.0, 0.0, 0.0],
    })
    marked = gridsearch.annotate_selection(frame, **rule)
    assert list(marked["Within tolerance band"]) == ["yes", "yes", "yes", "no"]
    assert list(marked["Passes plausibility filter"]) == ["yes"] * 4
    assert list(marked["Considered for selection"]) == ["yes"] * 4
    assert list(marked["Selected"]) == ["", "yes", "", ""], list(marked["Selected"])
    assert list(marked.columns[:len(frame.columns)]) == list(frame.columns) and len(marked) == len(frame)
    assert list(frame.columns) == ["Alpha", "MAE_Median_Mean", "MAE_Median_SD", "Slope_Median", "Intercept_Median"], "the input was changed"

    # No row passes the filter: the rule raises, and the table shows the same without a selected row.
    implausible = frame.assign(Slope_Median=2.0)
    marked = gridsearch.annotate_selection(implausible, **rule)
    assert list(marked["Passes plausibility filter"]) == ["no"] * 4 and list(marked["Selected"]) == [""] * 4
    assert list(marked["Within tolerance band"]) == ["yes", "yes", "yes", "no"]
    try:
        gridsearch.select_best_alpha(implausible, **rule)
    except RuntimeError:
        pass
    else:
        raise AssertionError("no plausible candidate must raise")

    return "band, filter and the chosen row are marked on a synthetic table; no plausible candidate raises"


def _grid_column_family(column):
    """Which estimator a column of a grid table belongs to: "Mean", "Median", "Max", or None (folds, keys, fractions, references)."""
    parts = str(column).replace(" ", "_").split("_")
    if str(column).endswith("Predictions"):
        return parts[0]
    if parts[0] in ("MAE", "Corr", "Slope", "Intercept"):
        return parts[1]
    return None


def test_grid_tables_carry_only_the_columns_of_their_reference():
    """A grid table carries the column family of the reference it was scored against, and no other.

    The cross-validation computes error, correlation, slope and intercept for the SUVmean, the SUVmedian and the SUVmax of the
    pipeline. Against the reader's mean only the SUVmean and the SUVmedian mean anything, against the reader's maximum only the
    SUVmax; a column of the other family compares two things that do not measure the same. The driver writes only the meaningful
    families, in the fold table, the summary and the full grid table, and it stops a run whose selection reads the columns of
    another family. On a small cohort written to disk this is run through the driver itself for both references, and
    ``keep_reference_columns`` alone is held against an unknown reference.
    """
    import contextlib
    import io

    gridsearch = _import_grid_search()
    if gridsearch is None:
        return "SKIPPED: scikit-learn is not installed"
    try:
        import nibabel  # noqa: F401
    except ImportError:
        return "SKIPPED: nibabel is not installed"
    import pandas as pd

    with tempfile.TemporaryDirectory() as root:
        conversions, cases, reference, _ = _write_grid_search_cohort(root)
        rows = [{"dataset": "training", "case": name, "region_base": "liver", "reader_metric": statistic,
                 "value": value * factor, "used_in_analysis": True}
                for statistic, factor in (("mean", 1.0), ("max", 1.7)) for name, value in reference.items()]
        table_path = os.path.join(root, "reference.csv")
        pd.DataFrame(rows).to_csv(table_path, index=False)

        def run_driver(reference_metric, selection_metric):
            driver = _load_script(CONFIG["grid_script"], "grid_driver")
            output_dir = os.path.join(root, f"out_{reference_metric}_{selection_metric}")
            driver.CONFIG.update({
                "root": None, "cases": cases, "conversions": conversions, "reference_csv": table_path,
                "reference_dataset": "training", "reference_metric": reference_metric, "organs": ["liver"],
                "target_fractions": [1.0, 0.5, 0.2], "output_dir": output_dir, "workers": 1, "write_plots": False,
                "selection": {**driver.CONFIG["selection"], "metric": selection_metric}})
            with contextlib.redirect_stdout(io.StringIO()):
                code = driver.main()
            assert code == 0
            return os.path.join(output_dir, "liver")

        seen = {}
        for reference_metric, selection_metric, expected in (("mean", "median", {"Mean", "Median"}), ("mean", "mean", {"Mean", "Median"}),
                                                             ("max", "max", {"Max"})):
            folder = run_driver(reference_metric, selection_metric)
            for name in ("single_fold_results.xlsx", "summary_results_with_SD.xlsx", "full_grid_table.xlsx"):
                frame = pd.read_excel(os.path.join(folder, name))
                families = {_grid_column_family(column) for column in frame.columns} - {None}
                assert families == expected, (reference_metric, selection_metric, name, sorted(families))
            seen[reference_metric] = pd.read_excel(os.path.join(folder, "single_fold_results.xlsx"))
        # the reference values of the two searches are the two reader statistics, so the tables really were scored against them
        import ast

        mean_reference = [x for cell in seen["mean"]["Reference Values"] for x in ast.literal_eval(cell)]
        max_reference = [x for cell in seen["max"]["Reference Values"] for x in ast.literal_eval(cell)]
        assert abs(sum(max_reference) / sum(mean_reference) - 1.7) < 1e-9, "the max search was not scored against the reader's maximum"

        for reference_metric, selection_metric in (("mean", "max"), ("max", "median"), ("max", "mean")):
            try:
                run_driver(reference_metric, selection_metric)
            except ValueError:
                continue
            raise AssertionError(f"reference {reference_metric!r} with a selection on {selection_metric!r} must stop")

    frame = pd.DataFrame({"Alpha": [1.0], "MAE_Max_Mean": [1.0], "MAE_Median_SD": [1.0], "Corr_Mean": [1.0], "Max Predictions": [[1.0]],
                          "Used Patient Keys": [["a"]]})
    assert list(gridsearch.keep_reference_columns(frame, "max").columns) == ["Alpha", "MAE_Max_Mean", "Max Predictions", "Used Patient Keys"]
    assert list(gridsearch.keep_reference_columns(frame, "mean").columns) == ["Alpha", "MAE_Median_SD", "Corr_Mean", "Used Patient Keys"]
    try:
        gridsearch.keep_reference_columns(frame, "median")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown reference must raise")
    return ("reader mean: SUVmean and SUVmedian columns only, reader maximum: SUVmax columns only, in the fold table, the summary and the "
            "full grid table; a selection on the other family stops the run")


def test_grid_search_organ_sections():
    """What differs between the three searches sits in three small functions.

    Liver: the plain label. L3: Hounsfield de-masking first, ``ct < cutoff`` so a voxel at the cutoff
    goes, ``None`` keeps the mask. Aorta: the way of the pipeline as the manuscript describes it -- the
    crop to heart height after the selection of the largest component of the heart map
    (``crop_mask_to_heart_height``), the erosion of that crop, and the ventral correction behind the
    erosion, before the measurement (``final_mask``). A stray heart voxel far away does not move the crop.
    """
    gridsearch = _import_grid_search()
    if gridsearch is None:
        return "SKIPPED: scikit-learn is not installed"

    segmentation = np.zeros((10, 10, 20), dtype=np.uint8)
    segmentation[1:9, 1:9, 2:6] = 5
    segmentation[1:5, 1:5, 8:12] = 20
    segmentation[8:10, 8:10, :] = 7
    ct = np.full(segmentation.shape, 100.0)
    ct[1:5, 1:5, 8] = 799.0
    ct[1:5, 1:5, 9] = 800.0
    ct[1:5, 1:5, 10] = 801.0
    ct[1:5, 1:5, 11] = 900.0

    assert np.array_equal(gridsearch.LIVER.raw_mask(segmentation, None, {}), segmentation == 5)

    l3 = gridsearch.L3
    assert l3.needs_ct and not gridsearch.LIVER.needs_ct and not gridsearch.AORTA.needs_ct
    assert np.array_equal(l3.raw_mask(segmentation, ct, {"HU_Cutoff": None}), segmentation == 20)
    demasked = l3.raw_mask(segmentation, ct, {"HU_Cutoff": 800})
    assert set(np.flatnonzero(demasked.any(axis=(0, 1)))) == {8}, "only the slice below 800 HU is kept"
    assert int(demasked.sum()) == 16

    heart = segmentation.copy()
    heart[4:7, 4:7, 6:11] = 45
    one_piece = gridsearch.AORTA.raw_mask(heart, None, {})
    assert sorted(set(np.flatnonzero(one_piece.any(axis=(0, 1))))) == [6, 7, 8, 9]
    assert np.array_equal(one_piece, crop_mask_to_heart_height(heart == 7, heart)), "one heart piece: same crop as the pipeline"

    # A stray heart voxel far away: the way of the pipeline ignores it.
    stray = heart.copy()
    stray[0, 0, 16] = 44
    searched = gridsearch.AORTA.raw_mask(stray, None, {})
    piped = crop_mask_to_heart_height(stray == 7, stray)
    assert np.array_equal(searched, piped), "the aorta search takes the crop of the pipeline"
    assert sorted(set(np.flatnonzero(searched.any(axis=(0, 1))))) == [6, 7, 8, 9]

    # The ventral correction is a step behind the erosion (Organ.final_mask), not part of the raw mask, and only the aorta has one.
    assert gridsearch.LIVER.final_mask is None and gridsearch.L3.final_mask is None
    assert gridsearch.AORTA.final_mask is not None
    atrium = segmentation.copy()
    atrium[4:7, 9, 6:11] = 45                       # the left atrium lies at y = 9: everything ventral of it goes (the aorta at y = 8)
    raw = gridsearch.AORTA.raw_mask(atrium, None, {})
    corrected = gridsearch.AORTA.final_mask(raw, atrium, {})
    assert np.array_equal(corrected, remove_ventral_part_using_left_atrium(raw, atrium))
    assert int(raw.sum()) == 2 * 2 * 4 and int(corrected.sum()) == 1 * 2 * 4, (int(raw.sum()), int(corrected.sum()))
    assert np.array_equal(raw, gridsearch.AORTA.raw_mask(atrium, None, {})), "the correction must not change the raw mask"
    return ("liver plain; L3 keeps ct < cutoff and None keeps all; aorta: the crop of the pipeline (component of the heart map), "
            "the ventral correction behind the erosion; a stray heart voxel does not move the crop")


def test_erosion_of_empty_mask():
    empty = np.zeros((10, 10, 10), dtype=bool)
    mask, fraction, steps = relative_erosion(empty, 0.1, kernel_size=3)
    assert int(mask.sum()) == 0 and steps == 0 and fraction == 0.0
    return "empty mask returns zero steps instead of raising"


# ============================================================
# TESTS -- PHANTOM V, HOUNSFIELD AND ORDER
# ============================================================


def test_phantom_V_hu_demasking():
    """Convention C1: a voxel at exactly 800 HU is removed.

    The code is ``mask & (ct < 800)``, as in section 2.5 of the manuscript
    ("at or above"). On the phantom, the difference between the two readings of
    the threshold is 5832 against 8000 voxels, 37 percent.
    """
    segmentation, ct, _ = build_phantom_V()
    raw = extract_organ_mask(segmentation, 20)
    assert int(raw.sum()) == 13824, int(raw.sum())

    kept = apply_hu_demasking(raw, ct, 800)
    strict = raw & (ct <= 800)
    assert int(kept.sum()) == 5832, int(kept.sum())
    assert int(strict.sum()) == 8000, int(strict.sum())

    unchanged = apply_hu_demasking(raw, ct, None)
    assert np.array_equal(unchanged, raw)
    return "ct < 800 keeps 5832 voxels; the non-strict reading would keep 8000"


def test_phantom_V_tau_reference():
    """Convention C2: V0 is the mask after de-masking, not the raw mask.

    Phantom V, tau = 0.10: 1000 voxels after four erosion steps. Taking the
    raw TotalSegmentator mask as V0 would stop one step earlier at 1728, a
    difference of 73 percent.
    """
    segmentation, ct, pet = build_phantom_V()
    statistics, mask, steps = postprocess_l3(
        segmentation, pet, ct, voxel_volume=1.0, target_fraction=0.10, hu_cutoff=800
    )
    assert int(mask.sum()) == 1000, int(mask.sum())
    assert steps == 4, steps
    assert statistics["count_voxels"] == 1000

    # Counter-check: V0 = raw mask. Same erosion, rescaled target.
    demasked = apply_hu_demasking(extract_organ_mask(segmentation, 20), ct, 800)
    rescaled = 0.10 * 13824 / float(demasked.sum())
    other, _, other_steps = relative_erosion(demasked, rescaled, kernel_size=3)
    assert int(other.sum()) == 1728, int(other.sum())
    return f"V0 = de-masked: 1000 voxels in {steps} steps; V0 = raw would give 1728 in {other_steps}"


def test_phantom_V_focus_order():
    """Convention C3: de-masking first, then erosion.

    With a sclerotic focus inside the marrow the two orders differ:
    de-masking first gives 728 voxels, erosion first gives 1664.
    """
    segmentation, ct, pet = build_phantom_V(with_focus=True)
    _, mask, steps = postprocess_l3(
        segmentation, pet, ct, voxel_volume=1.0, target_fraction=0.10, hu_cutoff=800
    )
    assert int(mask.sum()) == 728, int(mask.sum())
    assert steps == 3, steps

    raw = extract_organ_mask(segmentation, 20)
    eroded, _, reverse_steps = relative_erosion(raw, 0.10, kernel_size=3)
    reverse = apply_hu_demasking(eroded, ct, 800)
    assert int(reverse.sum()) == 1664, int(reverse.sum())
    return f"de-masking first: 728 voxels; erosion first: 1664 (after {reverse_steps} steps)"


def test_phantom_V_constant_field_metrics():
    """A constant PET field must come back exactly, on any mask."""
    segmentation, ct, pet = build_phantom_V()
    statistics, mask, _ = postprocess_l3(
        segmentation, pet, ct, voxel_volume=1.36 * 1.36 * 4.0,
        target_fraction=0.10, hu_cutoff=800,
    )
    for field in ("mean", "median", "min", "max"):
        assert statistics[field] == 4.0, (field, statistics[field])
    want_volume = 1.36 * 1.36 * 4.0 * int(mask.sum()) / 1000.0
    assert abs(statistics["volume_ml"] - want_volume) < 1e-12
    return f"constant field exact; volume_ml = {statistics['volume_ml']:.6f}"


# ============================================================
# TESTS -- PHANTOM C, CONNECTED COMPONENTS
# ============================================================


def test_phantom_C_largest_component_before_erosion():
    """A detached artefact inflates V0 and stops the erosion a step early.

    Largest component first: 1000 voxels. Erosion on the union: 1728 voxels,
    a mask that looks right and is 73 percent too large. This is why the
    component selection has to happen before the erosion, on whichever map it
    is applied to.
    """
    mask = build_phantom_C()
    assert int(mask.sum()) == 10700, int(mask.sum())

    cleaned = keep_largest_component(mask)
    assert int(cleaned.sum()) == 8000, int(cleaned.sum())
    first, _, first_steps = relative_erosion(cleaned, 0.10, kernel_size=3)
    second, _, second_steps = relative_erosion(mask, 0.10, kernel_size=3)
    assert int(first.sum()) == 1000, int(first.sum())
    assert int(second.sum()) == 1728, int(second.sum())
    return (f"component first: 1000 voxels in {first_steps} steps; "
            f"erosion first: 1728 in {second_steps}")


def test_phantom_C_single_component_unchanged():
    """A mask with one component must come back bit for bit identical."""
    solid = np.zeros((30, 30, 30), dtype=bool)
    solid[5:25, 5:25, 5:25] = True
    assert np.array_equal(keep_largest_component(solid), solid)
    assert np.array_equal(keep_largest_component(np.zeros((5, 5, 5), bool)),
                          np.zeros((5, 5, 5), bool))
    return "single component and empty mask returned unchanged"


def test_aorta_component_selection_is_on_the_heart_map():
    """The component selection belongs to the heart map, not to the aorta.

    Locked in here: a
    detached aorta fragment inside the heart z range survives, a stray heart
    voxel far outside the heart does not extend the crop.
    """
    size = 60
    segmentation = np.zeros((size,) * 3, dtype=np.int16)
    # Heart: one solid block plus a single stray voxel high above it.
    segmentation[20:40, 20:40, 20:40] = 44
    segmentation[50, 50, 55] = 44
    segmentation[24:32, 24:32, 24:32] = 45  # left atrium inside the heart
    # Aorta: a main tube plus a small detached fragment, both inside the heart
    # z range.
    segmentation[26:34, 30:38, 10:50] = 7
    segmentation[5:9, 30:34, 22:26] = 7
    pet = np.full((size,) * 3, 3.0)

    aorta = extract_organ_mask(segmentation, 7)
    cropped = crop_mask_to_heart_height(aorta, segmentation)
    # The stray heart voxel at z = 55 must not extend the crop beyond z = 39.
    z = np.argwhere(cropped)[:, 2]
    assert int(z.max()) == 38, int(z.max())
    assert int(z.min()) == 20, int(z.min())
    # The detached aorta fragment must still be there: no component selection
    # is applied to the aorta.
    assert cropped[5:9, 30:34, 22:26].any(), "detached aorta fragment was dropped"
    return f"crop z range {int(z.min())}..{int(z.max())}; detached aorta fragment kept"


def test_heart_crop_slice_convention():
    """The crop includes the lowest heart slice and excludes the highest."""
    size = 30
    segmentation = np.zeros((size,) * 3, dtype=np.int16)
    segmentation[10:20, 10:20, 8:16] = 44   # heart, z from 8 to 15
    segmentation[12:16, 12:16, 0:30] = 7    # aorta over the full z range
    cropped = crop_mask_to_heart_height(extract_organ_mask(segmentation, 7), segmentation)
    z = np.argwhere(cropped)[:, 2]
    assert int(z.min()) == 8, int(z.min())
    assert int(z.max()) == 14, int(z.max())  # slice 15 excluded
    return "min_z included, max_z excluded -- asymmetric"


def test_ventral_correction_uses_left_atrium():
    size = 40
    segmentation = np.zeros((size,) * 3, dtype=np.int16)
    segmentation[10:20, 18:24, 10:20] = 45  # left atrium, mean y = 20
    mask = np.ones((size,) * 3, dtype=bool)
    cleaned = remove_ventral_part_using_left_atrium(mask, segmentation)
    assert not cleaned[:, :20, :].any()
    assert cleaned[:, 20:, :].all()
    # No left atrium: mask unchanged.
    empty = np.zeros((size,) * 3, dtype=np.int16)
    assert np.array_equal(remove_ventral_part_using_left_atrium(mask, empty), mask)
    return "everything ventral of mean y = 20 removed; no atrium leaves the mask alone"


# ============================================================
# TESTS -- PHANTOM P, END TO END
# ============================================================


def test_phantom_P_end_to_end():
    """Resampling, erosion and all three metrics in one test.

    Expected values, derived analytically:
    10 erosion steps, final mask exactly [38, 57] in all three axes and
    20 x 20 x 20 = 8000 voxels, SUVmean 4.2660, SUVmedian 4.2020,
    SUVmax 4.7220, SUVmin 4.0020.
    """
    ct_image, pet_image, mask = build_phantom_P()
    suv = _resample_like(pet_image, ct_image) * 4.0e-4

    eroded, _, steps = relative_erosion(mask, 0.10, kernel_size=3)
    assert steps == 10, steps
    assert int(eroded.sum()) == 8000, int(eroded.sum())
    indices = np.argwhere(eroded)
    assert indices.min(axis=0).tolist() == [38, 38, 38], indices.min(axis=0).tolist()
    assert indices.max(axis=0).tolist() == [57, 57, 57], indices.max(axis=0).tolist()

    statistics, _ = extract_pet_statistics(eroded, suv, voxel_volume=1.0)
    wanted = {"mean": 4.2660, "median": 4.2020, "max": 4.7220, "min": 4.0020}
    for field, want in wanted.items():
        assert _close(statistics[field], want), (field, statistics[field], want)
    assert statistics["count_voxels"] == 8000
    return ("mean {mean:.6f}, median {median:.6f}, max {max:.6f}, min {min:.6f} "
            "on 8000 voxels after 10 steps".format(**statistics))


def test_phantom_P_detects_linear_interpolation():
    """Cubic must not be silently replaced by linear."""
    import SimpleITK as sitk

    ct_image, pet_image, mask = build_phantom_P()
    eroded, _, _ = relative_erosion(mask, 0.10, kernel_size=3)
    linear = _resample_like(pet_image, ct_image, sitk.sitkLinear) * 4.0e-4
    statistics, _ = extract_pet_statistics(eroded, linear, voxel_volume=1.0)
    deviation = abs(statistics["mean"] - 4.2660)
    assert deviation > 10 * CONFIG["phantom_rel_tolerance"] * 4.2660, deviation
    return f"linear interpolation gives mean {statistics['mean']:.6f}, off by {deviation:.4f}"


def test_phantom_P_detects_grid_offset():
    """A half voxel offset of the PET grid must be visible."""
    ct_image, pet_image, mask = build_phantom_P()
    pet_image.SetOrigin((2.0, 2.0, 2.0))
    eroded, _, _ = relative_erosion(mask, 0.10, kernel_size=3)
    shifted = _resample_like(pet_image, ct_image) * 4.0e-4
    statistics, _ = extract_pet_statistics(eroded, shifted, voxel_volume=1.0)
    deviation = abs(statistics["mean"] - 4.2660)
    assert deviation > 0.01, deviation
    return f"a 2 mm origin shift gives mean {statistics['mean']:.6f}, off by {deviation:.4f}"


def test_phantom_P_asymmetric_axes():
    """Three pairwise different edge lengths catch an axis swap.

    Expected: 8 erosion steps, final mask 24 x 16 x 8 = 3072 voxels at
    x 28..51, y 36..51, z 42..49. The volume ratio is exactly 0.100000, so
    this phantom also sits on the inclusive threshold.
    """
    _, _, mask = build_phantom_P(asymmetric=True)
    assert int(mask.sum()) == 30_720, int(mask.sum())
    eroded, fraction, steps = relative_erosion(mask, 0.10, kernel_size=3)
    assert steps == 8, steps
    assert int(eroded.sum()) == 3072, int(eroded.sum())
    indices = np.argwhere(eroded)
    assert indices.min(axis=0).tolist() == [28, 36, 42], indices.min(axis=0).tolist()
    assert indices.max(axis=0).tolist() == [51, 51, 49], indices.max(axis=0).tolist()
    extent = (indices.max(axis=0) - indices.min(axis=0) + 1).tolist()
    assert extent == [24, 16, 8], extent
    assert abs(fraction - 0.10) < 1e-15, fraction
    return f"edge lengths {extent}, 3072 voxels, ratio exactly {fraction}"


# ============================================================
# TESTS -- METRIC CONVENTIONS
# ============================================================


def test_metric_conventions():
    """Mean, median and max on a hand-checkable set of values."""
    values = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    statistics = calculate_statistics(values, voxel_volume=2.0)
    assert statistics["mean"] == 22.0, statistics["mean"]
    assert statistics["median"] == 3.0, statistics["median"]
    assert statistics["max"] == 100.0
    assert statistics["count_voxels"] == 5
    assert statistics["volume_ml"] == 2.0 * 5 / 1000.0

    # Even count: linear interpolation, not the lower of the two.
    even = calculate_statistics(np.array([1.0, 2.0, 3.0, 4.0]), 1.0)
    assert even["median"] == 2.5, even["median"]

    # Population standard deviation, ddof = 0.
    assert abs(statistics["std"] - float(np.std(values))) < 1e-15

    # The robustness claim of the discussion, as a test case.
    tame = calculate_statistics(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 1.0)
    assert tame["median"] == statistics["median"] == 3.0
    assert tame["mean"] == 3.0 and statistics["mean"] == 22.0
    return "mean 22.0, median 3.0 (unchanged by the outlier), even count gives 2.5"


def test_maximum_is_not_clipped():
    """The maximum is the maximum of the values in the mask, not a percentile of them.

    ``percentile_99_5`` is carried in the statistics dictionary as a separate
    column. The maximum itself is never reduced. That no such reduction
    is written into the code is checked by
    ``test_no_trace_of_the_outlier_filter_in_released_files``.
    """
    values = np.concatenate([np.full(999, 2.0), np.array([50.0])])
    statistics = calculate_statistics(values, voxel_volume=1.0)
    assert statistics["max"] == 50.0, statistics["max"]
    assert statistics["percentile_99_5"] < 50.0, statistics["percentile_99_5"]
    assert statistics["max"] > statistics["percentile_99_5"]
    return (f"max {statistics['max']:.1f} against the 99.5th percentile "
            f"{statistics['percentile_99_5']:.3f}")


def test_metrics_of_empty_mask():
    """An empty mask gives NaN, never a silent 0.0."""
    statistics = calculate_statistics(np.array([]), voxel_volume=1.0)
    for field in ("mean", "median", "std", "min", "max"):
        assert np.isnan(statistics[field]), (field, statistics[field])
    assert statistics["count_voxels"] == 0
    return "empty mask gives NaN for every SUV metric and count_voxels = 0"


def test_metrics_reject_mismatched_shapes():
    mask = np.ones((4, 4, 4), dtype=bool)
    pet = np.ones((4, 4, 5))
    try:
        extract_pet_statistics(mask, pet, 1.0)
    except ValueError as exc:
        assert "resampled" in str(exc)
        return "a shape mismatch raises instead of broadcasting silently"
    raise AssertionError("mismatched shapes were accepted")


def test_metrics_are_computed_in_float64():
    """float32 input must not carry its rounding error into the metrics."""
    rng = np.random.default_rng(20260902)
    values32 = rng.uniform(1.0, 9.0, size=200_000).astype(np.float32)
    statistics = calculate_statistics(values32, 1.0)
    want = float(values32.astype(np.float64).mean())
    assert abs(statistics["mean"] - want) < 1e-12, (statistics["mean"], want)
    naive = float(values32.mean())
    return f"float64 mean {statistics['mean']:.12f}, float32 accumulation {naive:.12f}"


# ============================================================
# TESTS -- AGREEMENT STATISTICS (the pingouin replacement)
# ============================================================

# Forty paired values, frozen. Generated once with
# numpy.random.default_rng(20260912) and written out, so that the test needs
# no random number generator at all and cannot drift with numpy.
_ICC_REFERENCE = np.array([1.5519, 3.3085, 2.5054, 3.4551, 1.1051, 1.0671, 1.079, 2.5065, 2.1732, 3.2728, 2.9353, 2.9625, 2.0204, 2.5837, 1.627, 1.8437, 3.4742, 3.0194, 2.3388, 1.8245, 1.0862, 2.8683, 1.1142, 2.8009, 2.9402, 3.4859, 2.3909, 2.0041, 1.896, 2.4265, 2.5929, 2.5955, 1.2978, 2.9856, 2.5247, 1.6482, 3.2651, 1.8323, 2.831, 3.0946])
_ICC_PREDICTION = np.array([1.6936, 3.3199, 2.5163, 3.3355, 1.3441, 0.9842, 1.3029, 2.4978, 2.2839, 3.553, 2.6377, 2.5958, 2.3424, 2.4218, 1.9896, 1.6845, 3.7214, 3.4948, 2.3041, 2.1208, 1.2612, 2.7317, 1.1772, 2.6034, 2.9327, 3.236, 2.6008, 2.0867, 1.7591, 2.2603, 2.7745, 2.7409, 1.4979, 3.0404, 2.5433, 2.0224, 3.1219, 1.9375, 3.0741, 2.7214])

# Verified against pingouin 0.6.1 in a container where it was installed for
# exactly this purpose: over 300 random comparisons the ICC agreed to 1e-15
# and all 600 confidence limits agreed exactly after pingouin's own rounding
# to two decimals. pingouin is not a dependency of this repository -- it is
# GPL-3.0 and would create a copyleft conflict with the Apache-2.0 licence.
_ICC_EXPECTED = {
    "icc": 0.9560987952751123,
    "ci_lower": 0.9186445711358368,
    "ci_upper": 0.9765290273160435,
}
_CCC_EXPECTED = 0.9550237518585108
_WCV_EXPECTED = {
    "SD_dln": 0.09731184489589861,
    "wSD_ln": 0.06880986541566343,
    "wCV_percent": 7.123251143568021,
    "RC_upper_percent": 21.013414366385064,
    "RC_lower_percent": -17.364533077931345,
}


def test_icc_matches_reference_values():
    """ICC(2,1) and its confidence interval, without pingouin.

    The expected values were produced by this implementation and checked
    against pingouin 0.6.1.
    """
    result = icc_2_1(_ICC_REFERENCE, _ICC_PREDICTION)
    assert result.n_subjects == 40 and result.n_raters == 2
    for field, want in _ICC_EXPECTED.items():
        got = getattr(result, field)
        assert abs(got - want) <= 1e-12 * abs(want), (field, got, want)
    assert result.ci_lower < result.icc < result.ci_upper
    return (f"ICC {result.icc:.6f} "
            f"({result.ci_lower:.6f} to {result.ci_upper:.6f}) on 40 pairs")


def test_icc_edge_cases():
    """Perfect agreement, no agreement, and the guards."""
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    perfect = icc_2_1(values, values)
    assert abs(perfect.icc - 1.0) < 1e-12, perfect.icc

    # With two raters, a *noiseless* constant offset leaves no residual
    # variance at all -- the rater effect absorbs it exactly, MS_error is zero
    # and the ICC is degenerate at 1.0. That is arithmetic, not agreement, and
    # the guard above returns it explicitly instead of dividing by zero.
    degenerate = icc_2_1(values, values + 2.0)
    assert degenerate.ms_error == 0.0 and degenerate.icc == 1.0

    # With noise present the offset becomes visible, and this is the property
    # that matters: ICC(2,1) measures absolute agreement, so a systematic bias
    # lowers it. ICC(3,1), consistency, would not notice.
    noise = np.array([0.05, -0.04, 0.03, -0.02, 0.04, -0.06])
    honest = icc_2_1(values, values + noise)
    biased = icc_2_1(values, values + noise + 2.0)
    assert honest.icc > 0.99, honest.icc
    assert biased.icc < 0.70, biased.icc

    for bad, why in (
        ((np.array([1.0, 2.0]), np.array([1.0])), "different lengths"),
        ((np.array([1.0]), np.array([2.0])), "a single pair"),
    ):
        try:
            icc_2_1(*bad)
        except ValueError:
            continue
        raise AssertionError(f"{why} was accepted")

    # An incomplete pair is dropped rather than rejected -- a single missing
    # reader value must not cost the whole region. It is not silent, though:
    # the number of pairs actually used comes back in the result, and a
    # caller that does not look at it gets what it deserves.
    with_gap = np.array(_ICC_REFERENCE, dtype=float).copy()
    with_gap[3] = np.nan
    dropped = icc_2_1(with_gap, _ICC_PREDICTION)
    assert dropped.n_subjects == len(_ICC_REFERENCE) - 1, dropped.n_subjects
    return (f"perfect agreement gives {perfect.icc:.3f}; with noise, a bias of "
            f"2.0 drops it from {honest.icc:.3f} to {biased.icc:.3f}")


def test_concordance_and_repeatability():
    """CCC, wCV and RC against known values."""
    ccc = concordance_correlation_coefficient(_ICC_REFERENCE, _ICC_PREDICTION)
    assert abs(ccc - _CCC_EXPECTED) <= 1e-12 * abs(_CCC_EXPECTED), ccc
    assert abs(concordance_correlation_coefficient(_ICC_REFERENCE, _ICC_REFERENCE) - 1.0) < 1e-12

    metrics = wcv_and_rc_log_percent(_ICC_REFERENCE, _ICC_PREDICTION)
    for field, want in _WCV_EXPECTED.items():
        assert abs(metrics[field] - want) <= 1e-12 * abs(want), (field, metrics[field], want)

    # The repeatability coefficient uses SD(dln), not wSD_ln -- no sqrt(2).
    # Locked in because it looks like an oversight and is not one.
    assert metrics["wSD_ln"] == metrics["SD_dln"] / np.sqrt(2.0)
    assert metrics["RC_lower_percent"] < 0 < metrics["RC_upper_percent"]
    assert abs(metrics["RC_upper_percent"]) != abs(metrics["RC_lower_percent"])

    try:
        wcv_and_rc_log_percent(np.array([1.0, 0.0]), np.array([1.0, 1.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("a non-positive SUV was accepted by the log metrics")
    return f"CCC {ccc:.6f}, wCV {metrics['wCV_percent']:.4f} %, RC {metrics['RC_lower_percent']:.2f} to +{metrics['RC_upper_percent']:.2f} %"


def test_bootstrap_is_seeded():
    """The bootstraps take a seed: the same seed gives the same limits."""
    first = bootstrap_mae_ci(_ICC_REFERENCE, _ICC_PREDICTION)
    second = bootstrap_mae_ci(_ICC_REFERENCE, _ICC_PREDICTION)
    assert first == second, (first, second)
    other = bootstrap_mae_ci(_ICC_REFERENCE, _ICC_PREDICTION, seed=1)
    assert other != first, "the seed had no effect"

    point = float(np.mean(np.abs(_ICC_REFERENCE - _ICC_PREDICTION)))
    assert first[0] < point < first[1], (first, point)

    slope_a, intercept_a = bootstrap_regression_ci(_ICC_REFERENCE, _ICC_PREDICTION)
    slope_b, intercept_b = bootstrap_regression_ci(_ICC_REFERENCE, _ICC_PREDICTION)
    assert slope_a == slope_b and intercept_a == intercept_b
    fit = __import__("scipy.stats", fromlist=["stats"]).linregress(
        _ICC_REFERENCE, _ICC_PREDICTION)
    assert slope_a[0] < fit.slope < slope_a[1], (slope_a, fit.slope)
    return (f"MAE {point:.4f} in ({first[0]:.4f}, {first[1]:.4f}), "
            f"slope {fit.slope:.4f} in ({slope_a[0]:.4f}, {slope_a[1]:.4f}), "
            "identical on repeat")


# ============================================================
# TESTS -- CONFIGURATION AND DATA HYGIENE
# ============================================================


def _tau_measured_figures(measured):
    """Every figure of tau_decision.measured as (route, token); a route is the tuple of keys and list positions."""
    import re

    def leaves(node, path=()):
        if isinstance(node, dict):
            for key, value in node.items():
                yield from leaves(value, path + (key,))
        elif isinstance(node, list):
            for index, value in enumerate(node):
                yield from leaves(value, path + (index,))
        elif isinstance(node, str) and re.fullmatch(r"-?\d+(\.\d+)?(e-?\d+)?", node):
            yield path, node

    return list(leaves(measured))


def _tau_quoted(text, token):
    """The token stands in the text as a number of its own, not as part of a longer one."""
    import re

    return re.search(r"(?<![\d.])" + re.escape(token) + r"(?!\d)", text) is not None


def _tau_figures_quoted_except_listed(decision):
    """Every figure of ``measured`` stands in ``reason``, except those listed in ``not_quoted_in_reason``.

    The list is written down in the parameter file, not derived from the text: a figure that changes in
    ``measured`` or in the text must not drop out of the check unnoticed. Every listed route must exist.
    Returns the number of figures the text has to quote.
    """
    text = " ".join(str(decision["reason"]).split())
    figures = _tau_measured_figures(decision["measured"])
    assert figures, "measured lists no figure"
    listed = decision.get("not_quoted_in_reason")
    assert isinstance(listed, list), "tau_decision.not_quoted_in_reason is missing"
    assert len(set(listed)) == len(listed), "a route is listed twice in not_quoted_in_reason"
    routes = {".".join(str(step) for step in route): token for route, token in figures}
    unknown = sorted(set(listed) - set(routes))
    assert not unknown, f"not_quoted_in_reason names routes that measured does not have: {unknown}"
    missing = [(route, token) for route, token in routes.items() if route not in listed and not _tau_quoted(text, token)]
    assert not missing, f"figures of measured that reason must quote but does not: {missing}"
    return len(routes) - len(listed)


def _tau_measured_equals_recomputation(decision):
    """Every figure of ``measured`` is the one the recomputation (``CONFIG["tau_evidence_json"]``) computed.

    At the number of decimals the figure is written with; quoted in the text or not. Also ``cohort``,
    ``n_cases``, ``table_sha256``, ``n_largest_cases`` and the cohort of ``example_case``. Without the recomputation (a clone
    without data) SKIPPED with the reason. Returns (number of figures, source).
    """
    import json
    import re

    measured = decision["measured"]
    figures = _tau_measured_figures(measured)

    def render(value, token):
        """The value at the number of decimals of the token, exponent without leading zeros."""
        mantissa = token.split("e")[0]
        decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
        if "e" in token:
            return re.sub(r"e([+-])0*(\d)", r"e\1\2", f"{value:.{decimals}e}")
        return f"{value:.{decimals}f}"

    path = _local_path("tau_evidence_json")
    skip = _skipped_without(("recomputation of the figures of tau_decision.reason", path))
    if skip:
        return len(figures), skip
    with open(path, "r", encoding="utf-8") as handle:
        recomputed = json.load(handle)["development"]

    def at(node, route):
        for step in route:
            node = node[step]
        return node

    for route, token in figures:
        value = at(recomputed, route)
        assert render(value, token) == token, (route, token, value)
    for key in ("cohort", "n_cases", "table_sha256"):
        assert recomputed[key] == measured[key], (key, recomputed[key], measured[key])
    assert recomputed["n_largest_cases"] == 2, recomputed["n_largest_cases"]
    assert recomputed["example_case"]["cohort"] == measured["example_case"]["cohort"]
    return len(figures), "equal to the recomputation"


def _tau_reason_figures_checked(decision):
    """What tau_decision.reason may say when it argues for a value the selection rule does not give.

    The reason is then the only place that argues for the value, so it is pinned: every figure in
    ``measured`` stands in the text, the sentences that carry the argument are there, and the test-cohort
    figures are absent. That the figures are the recomputed ones is checked in both
    branches, by _tau_measured_equals_recomputation.
    """
    text = " ".join(str(decision["reason"]).split())
    measured = decision["measured"]
    quoted = lambda token: _tau_quoted(text, token)  # noqa: E731

    figures = _tau_measured_figures(measured)
    assert figures, "measured lists no figure"
    missing = [token for _, token in figures if not quoted(token)]
    assert not missing, f"figures listed in measured but not quoted in reason: {missing}"
    import re

    assert not re.search(r"CASE-\d", text), "reason names a case"
    assert "two cases in the development cohort, one in the test cohort" in text, "the cases of the mechanism"
    assert f"{measured['n_cases']} cases" in text, "the size of the development cohort is not quoted"

    # The sign tests, each with its figures in the sentence they belong to: a figure
    # that merely occurs somewhere in the text would also match a "3" elsewhere.
    fragments = {}
    for key in ("suvmax_sign_test", "suvmedian_sign_test"):
        s = measured[key]
        fragments[key] = (
            f"in {s['worse']} cases farther from the reading, in {s['better']} nearer, in {s['equal']} unchanged",
            f"{s['n_discordant']} discordant pairs, p = {s['p']}",
            f"{s['without_largest_worse']} against {s['without_largest_better']}, p = {s['without_largest_p']}")
        for fragment in fragments[key]:
            assert fragment in text, f"reason lacks the sign-test sentence part: {fragment!r}"
    # The sign test on SUVmax is the FIRST evidence, before MAE and correlation.
    first = text.index(fragments["suvmax_sign_test"][0])
    assert first < text.index("MAE ") and first < text.index("correlation with the reading"), \
        "the SUVmax sign test is not the first evidence in reason"

    for phrase in ("development cohort",
                   "is not used as evidence",
                   "limits this spill-in, it does not remove it",
                   "not separable from noise",
                   "measures the direction and not the size of the single jumps",
                   "speaks weakly but consistently for 0.20",
                   "not because the target speaks for 0.10"):
        assert phrase in text, f"reason lacks the sentence part: {phrase!r}"
    # Test-cohort figures. The selection was made on the development cohort; these
    # figures must not appear in the reason.
    for figure in ("0.5312", "0.6911", "0.1235", "0.1218", "0.449", "0.263"):
        assert not quoted(figure), f"reason quotes {figure}, a test-cohort figure"


def test_config_integrity():
    """config/final_parameters.yaml must state what the code actually does."""
    try:
        import yaml
    except ImportError:
        return "SKIPPED: PyYAML is not installed"

    path = CONFIG["parameter_file"]
    if not os.path.isfile(path):
        raise AssertionError(f"parameter file missing: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        parameters = yaml.safe_load(handle)

    post = parameters["postprocessing"]
    assert post["kernel_size"] == 3
    assert post["liver"]["tau"] == 0.10, post["liver"]["tau"]
    assert post["liver"]["hu_cutoff"] is None
    assert post["l3"]["tau"] == 0.10, post["l3"]["tau"]
    assert post["l3"]["hu_cutoff"] == 800, post["l3"]["hu_cutoff"]
    assert post["l3"]["order"] == ["hu_demasking", "relative_erosion"]
    # tau_aorta is a decision, not a transcription, so the test does not pin a
    # value -- it pins that the decision is written down and consistent. A
    # value that appears in the parameters without a matching tau_decision
    # block is exactly the situation the manuscript must never be in.
    decision = parameters["tau_decision"]
    assert post["aorta"]["tau"] == decision["value"], (post["aorta"]["tau"], decision["value"])
    assert post["aorta"]["tau"] in (0.10, 0.20), post["aorta"]["tau"]
    assert decision["rule_would_give"] in (0.10, 0.20)
    # In both branches: the text quotes every figure of `measured` that the parameter file does not list as
    # unquoted, and every figure equals the recomputation.
    n_quoted = _tau_figures_quoted_except_listed(decision)
    if decision["value"] != decision["rule_would_give"]:
        assert decision["must_be_declared_in_manuscript"] is True
        assert len(str(decision.get("reason", ""))) > 120, "the deviation needs a reason"
        _tau_reason_figures_checked(decision)
    else:
        # The value follows the rule, but the reason must still be the one for this value.
        # A switch of only `tau` and `value` would leave a text written for 0.10 standing unnoticed.
        text = " ".join(str(decision.get("reason", "")).split())
        for phrase in ("The decision falls on 0.10 nevertheless", "resolved on subject-matter",
                    "breaks the tie in favour of the stronger erosion"):
            assert phrase not in text, f"reason carries a wording written for 0.10: {phrase!r}"
        if decision["value"] == 0.20:
            for phrase in ("follows the rule", "0.10 is recommended", "sensitivity analysis",
                           "20 hottest added voxels"):
                assert phrase in text, f"reason lacks the sentence part: {phrase!r}"
            assert "not a single voxel" not in text.lower(), "the calcification finding is 28 voxels in 3 cases"
    n_figures, source = _tau_measured_equals_recomputation(decision)
    assert post["aorta"]["largest_component_on"] == "heart_map"
    assert post["aorta"]["largest_component_on_aorta"] is False
    assert "statistics_mask" not in post["aorta"], "the aorta is measured on the saved mask, there is no switch"

    conventions = parameters["conventions"]
    assert "CT < hu_cutoff" in conventions["hu_comparison"]["rule"]
    assert "AFTER" in conventions["tau_reference_volume"]["rule"]
    assert "border_value=0" in conventions["erosion_border_value"]["rule"]
    assert ">=" in conventions["erosion_stop_rule"]["rule"]

    assert parameters["segmentation"]["version"] == "1.5.6"
    assert parameters["suv_scaling"]["units_supported"] == ["BQML"]
    assert parameters["resampling"]["interpolator"] == "bspline3"
    detail = (f"parameter file consistent; tau_aorta = {post['aorta']['tau']} "
              f"(rule would give {decision['rule_would_give']}, "
              f"{'declared as a deviation' if decision['value'] != decision['rule_would_give'] else 'matches the rule'}); "
              f"reason quotes {n_quoted} of the {n_figures} figures of measured, the rest listed as unquoted")
    if source.startswith("SKIPPED"):
        # Only the recomputation was left out; everything above ran and held.
        return f"{source}; the rest ran: {detail}"
    return f"{detail}, {source}"


def _released_python_files():
    """Python files that end up in the release: root and src, nothing else.

    Not scanned: the virtual environment and the folders that hold data.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    files = [os.path.join(here, name) for name in sorted(os.listdir(here)) if name.endswith(".py")]
    src = os.path.join(here, "src")
    for folder, _, names in os.walk(src):
        files += [os.path.join(folder, name) for name in sorted(names) if name.endswith(".py")]
    return files


def test_no_pingouin_in_released_code():
    """No released module may import ``pingouin``.

    ``pingouin`` is GPL-3.0, the repository is Apache-2.0; ``src/icc.py``
    replaces it. Docstrings and
    comments that name ``pingouin`` to explain the replacement are not imports
    and are not counted.
    """
    import ast

    files = _released_python_files()
    offenders = []
    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename=path)
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            if any(name == "pingouin" or name.startswith("pingouin.") for name in names):
                offenders.append(f"{os.path.relpath(path)}:{node.lineno}")
    assert not offenders, "pingouin is imported at: " + ", ".join(offenders)
    return f"no pingouin import in {len(files)} released files"


def test_signature_defaults_agree_with_table_1():
    """A default in a signature must not contradict the parameters of Table 1.

    A reader of the code sees a default next to Table 1. This repository has
    no defaults for these parameters; the test keeps it that way. Allowed: no default, or the value in
    ``config/final_parameters.yaml``.
    """
    try:
        import yaml
    except ImportError:
        return "SKIPPED: PyYAML is not installed"
    import ast

    with open(CONFIG["parameter_file"], "r", encoding="utf-8") as handle:
        post = yaml.safe_load(handle)["postprocessing"]
    allowed = {
        "target_fraction": {post["liver"]["tau"], post["l3"]["tau"], post["aorta"]["tau"]},
        "hu_cutoff": {post["l3"]["hu_cutoff"], post["liver"]["hu_cutoff"], None},
    }

    files = _released_python_files()
    offenders = []
    checked = 0
    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename=path)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            positional = node.args.posonlyargs + node.args.args
            pairs = list(zip(positional[len(positional) - len(node.args.defaults):],
                             node.args.defaults))
            pairs += [(arg, default) for arg, default
                      in zip(node.args.kwonlyargs, node.args.kw_defaults) if default is not None]
            for arg, default in pairs:
                if arg.arg not in allowed:
                    continue
                checked += 1
                try:
                    value = ast.literal_eval(default)
                except ValueError:
                    offenders.append(f"{os.path.relpath(path)}:{node.lineno} {node.name}"
                                     f"({arg.arg}=<not a literal>)")
                    continue
                if value not in allowed[arg.arg]:
                    offenders.append(f"{os.path.relpath(path)}:{node.lineno} {node.name}"
                                     f"({arg.arg}={value!r})")
    assert not offenders, "default contradicts Table 1: " + "; ".join(offenders)
    return f"{checked} defaults of target_fraction/hu_cutoff in {len(files)} files, all consistent"


# The patterns are assembled from pieces on purpose: this file is one of the
# files that are scanned, and it must not contain what it looks for.
_SECOND_MASK_VARIANT_PATTERNS = {
    "a switch or a name for a second mask variant": r"mask" + r"[_ ]?clean",
    "a function or a series of that variant": r"clean" + r"(?:ed)?[_ ]?(?:seg|erosion|mask)",
    "a report column of that variant": "Removed" + " Voxels|Filled" + " Voxels|Mask" + " Changed",
}


def _second_mask_variant_traces(text, filename="<string>"):
    """Every trace of a second mask variant in one text, comments and docstrings included."""
    import re

    found = []
    for description, pattern in _SECOND_MASK_VARIANT_PATTERNS.items():
        for match in re.finditer(pattern, text, re.IGNORECASE):
            line = text.count("\n", 0, match.start()) + 1
            found.append(f"{filename}:{line} {description}")
    return found


def test_grid_search_has_only_one_mask_variant():
    """The grid search code has one mask per case and nothing else.

    The mask a search erodes is the organ mask (cropped for the aorta, de-masked for
    L3). Released code carries no second variant of it: no switch, no constant, no function,
    no series and no report column. The check reads every released file, comments and
    docstrings included, and it looks for the names of such a variant;
    the patterns are planted below so the scan is known to find them.
    """
    baits = ["use_" + "mask_" + "cleaning = False\n",
             "def search(use_" + "mask_" + "cleaning_options=(False,)):\n    pass\n",
             "mask = clean" + "_segmentation_mask(raw)\n",
             "store['clean" + "ed_erosions'] = series\n",
             "row = {'Removed" + " Voxels': 0}\n",
             "Mask" + "Cleaning=False\n"]
    for bait in baits:
        assert _second_mask_variant_traces(bait), f"the scan misses: {bait!r}"
    assert not _second_mask_variant_traces("cleaned = keep_largest_component(mask)\nclean_organ_mask: false\n"
                                           "cleaned[:, :mean_y, :] = 0\n"), "the scan flags legitimate code"

    files = _released_text_files()
    names = {os.path.basename(path) for path in files}
    assert {"gridsearch.py", "05_gridsearch.py"} <= names, "the grid search files are not among the scanned files"
    offenders = []
    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            offenders += _second_mask_variant_traces(handle.read(), os.path.relpath(path))
    assert not offenders, "second mask variant: " + "; ".join(offenders)
    return f"no trace of a second mask variant in {len(files)} released files; the scan finds {len(baits)} planted ones"


_BROAD_EXCEPTIONS = {"Exception", "BaseException"}


def _exception_names(node):
    """The names in the ``except`` clause of a handler; None for a bare ``except:``."""
    import ast

    if node is None:
        return None
    if isinstance(node, ast.Tuple):
        return [name for element in node.elts for name in (_exception_names(element) or [])]
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        return [node.attr]
    return []


def _swallowing_handlers(source, filename="<string>"):
    """Handlers that swallow an exception: bare ``except:``, or a broad one that neither raises nor
    reports, or one that stands an empty container or None in for the result.

    A narrow handler (``except ImportError``, ``except ValueError``) is a targeted exception and
    is not looked at. A broad handler (``Exception``, ``BaseException``) is allowed when it raises
    or when it reports the failure, that is calls something (a log, ``print``, ``append`` to a list
    of failures), and when it does not at the same time replace the result by an empty container or
    None (a message on the console and an empty dictionary).
    """
    import ast

    def stands_in_empty(body):
        for statement in body:
            for node in ast.walk(statement):
                value = getattr(node, "value", None)
                if isinstance(node, (ast.Assign, ast.AnnAssign, ast.Return)):
                    if isinstance(node, ast.Return) and value is None:
                        return True
                    if isinstance(value, ast.Constant) and value.value is None:
                        return True
                    if isinstance(value, (ast.Dict, ast.List, ast.Set)) and not (getattr(value, "elts", None) or getattr(value, "keys", None)):
                        return True
                    if isinstance(value, ast.Call) and getattr(value.func, "id", "") in ("dict", "list", "set") and not value.args:
                        return True
        return False

    found = []
    for node in ast.walk(ast.parse(source, filename=filename)):
        if not isinstance(node, ast.ExceptHandler):
            continue
        names = _exception_names(node.type)
        if names is None:
            found.append(f"{filename}:{node.lineno} bare except")
            continue
        if not _BROAD_EXCEPTIONS & set(names):
            continue
        raises = any(isinstance(inner, ast.Raise) for statement in node.body for inner in ast.walk(statement))
        reports = any(isinstance(inner, ast.Call) for statement in node.body for inner in ast.walk(statement))
        if raises:
            continue
        if not reports:
            found.append(f"{filename}:{node.lineno} broad except that neither raises nor reports")
        elif stands_in_empty(node.body):
            found.append(f"{filename}:{node.lineno} broad except that stands an empty value in for the result")
    return found


def test_no_silent_exception_handling_in_released_code():
    """No released file swallows an exception: no bare ``except:``, no broad one that stays silent.

    Such a handler would print one line and put an empty dictionary in the place of the result; the
    case would then count as processed, with a column of empty cells. Failures are raised as
    targeted exceptions (``ConversionError``, ``SegmentationError``) and a driver that goes on after one
    names it in the log and in a file of failures. The check reads the syntax tree of every released
    Python file; the patterns it must find are planted below, and the handlers that are there
    (a driver that records a failure and goes on) must pass.
    """
    bait_bare = ("try:\n    stats = handle()\nexcept:\n    print('could not be processed')\n    stats = {}\n")
    bait_pass = "try:\n    handle()\nexcept Exception:\n    pass\n"
    bait_console_only = "try:\n    stats = handle()\nexcept Exception:\n    print('failed')\n    stats = {}\n"
    bait_tuple = "try:\n    handle()\nexcept (ValueError, Exception):\n    return None\n"
    bait_return = "def f():\n    try:\n        return handle()\n    except BaseException:\n        log('x')\n        return\n"
    for bait in (bait_bare, bait_pass, bait_console_only, bait_tuple, bait_return):
        assert _swallowing_handlers(bait), f"the scan misses: {bait!r}"
    good = ("try:\n    handle()\nexcept ImportError:\n    return None\n"
            "try:\n    handle()\nexcept ValueError as error:\n    raise RuntimeError('x') from error\n"
            "try:\n    handle()\nexcept Exception as error:\n    failures.append(str(error))\n    continue\n"
            "try:\n    handle()\nexcept Exception as error:\n    log(error)\n    raise\n")
    assert not _swallowing_handlers(good), _swallowing_handlers(good)

    files = _released_python_files()
    offenders = []
    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            offenders += _swallowing_handlers(handle.read(), os.path.relpath(path))
    assert not offenders, "swallowed exception: " + "; ".join(offenders)
    return f"no bare or silent broad exception handler in {len(files)} released files; the scan finds 5 planted patterns and passes 4 good ones"


def _released_text_files():
    """Everything that is published as text: the Python files, the parameters, the readme."""
    here = os.path.dirname(os.path.abspath(__file__))
    files = list(_released_python_files())
    config_dir = os.path.join(here, "config")
    for folder, _, names in os.walk(config_dir):
        files += [os.path.join(folder, n) for n in sorted(names) if n.endswith((".yaml", ".yml"))]
    for name in ("README.md", "CITATION.cff", "requirements.txt", "requirements-segmentation.txt", "Dockerfile"):
        path = os.path.join(here, name)
        if os.path.isfile(path):
            files.append(path)
    return files


# The patterns are assembled from pieces on purpose: this file is one of the
# files that are scanned, and it must not contain the trace it looks for.
_FILTER_TRACE_PATTERNS = {
    "a clip of a value at a quantile or percentile":
        r"cl" + r"ip\s*\([^\n]*(?:quan" + r"tile|percen" + r"tile)",
    "the quantile level of that clip": r"0\.99" + r"5",
    "a nan-quantile": "nan" + "quan" + "tile",
    "the clipped-maximum key": r"\bclipped" + r"_max\b",
    "a plot name with a filter prefix": "OUTLIER" + "_FILTERED",
    "a result file with a filter suffix": r"[A-Za-z0-9]" + "_fil" + r"tered(?:\.|\b)",
}
_FILTER_FOLDER_NAME = "No" + "Filtering"
_FILTER_FOLDER_ALLOWED = ("02_extract.py",)      # the local CONFIG of stage 2, two paths


def _filter_traces(source, filename="<string>", python=True):
    """Every match of the filter patterns in one text, comments included."""
    import ast
    import re

    found = []
    for description, pattern in _FILTER_TRACE_PATTERNS.items():
        for match in re.finditer(pattern, source, re.IGNORECASE):
            line = source.count("\n", 0, match.start()) + 1
            found.append(f"{filename}:{line} {description}")
    if python:
        for node in ast.walk(ast.parse(source, filename=filename)):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if name != "clip":
                continue
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call):
                    inner_name = (inner.func.attr if isinstance(inner.func, ast.Attribute)
                                  else getattr(inner.func, "id", ""))
                    if inner_name in ("quan" + "tile", "nan" + "quan" + "tile", "percen" + "tile",
                                      "nan" + "percen" + "tile"):
                        found.append(f"{filename}:{node.lineno} a clip whose bound is a quantile (syntax tree)")
                        break
    return found


def test_no_trace_of_the_outlier_filter_in_released_files():
    """No filter code in the released files, and the maximum is never clipped.

    The released pipeline applies no outlier filtering. It looks for result files with a filter suffix, plot names with a filter prefix and a line that
    clips the maximum of a mask at a high quantile, in all released files, comments and docstrings included, and
    in the syntax tree of the Python files, so a clip that is written over several lines is found as well.

    The 99.5th percentile itself is not such code: ``percentile_99_5`` is a statistic of the mask, and the
    a separate column. Only a clip whose bound is a quantile counts.

    A folder name that carries the searched word may stand in nothing that is released.
    """
    import re

    bait_lines = [
        "        #\"clipped" + "_max\":  np.clip(pet_values, None, np." + "quan" + "tile(pet_values, 0.99" + "5)),",
        "        #\"max\": np.max(np.clip(pet_values, None, np.nan" + "quan" + "tile(pet_values, 0.99" + "5))),",
    ]
    for bait in bait_lines:
        assert _filter_traces(bait, python=False), f"the scan misses the original line: {bait}"
    assert _filter_traces("x = np.clip(\n    values,\n    None,\n    np.percen" + "tile(values, 99.5),\n)\n"), (
        "the scan misses a clip over several lines")
    assert _filter_traces("plot = 'OUTLIER" + "_FILTERED-' + name\n", python=False)
    assert _filter_traces("path = 'statistics" + "_fil" + "tered.xlsx'\n", python=False)
    # What must stay allowed.
    assert not _filter_traces("values = np.clip(values, floor, None)\n"
                              "stat = float(np.percentile(values, 99.5))\n"
                              "out['percentile_99_5'] = stat\n"), "the scan flags legitimate code"

    files = _released_text_files()
    offenders = []
    folder_hits = []
    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
        offenders += _filter_traces(text, os.path.relpath(path), python=path.endswith(".py"))
        if _FILTER_FOLDER_NAME in text:
            allowed = os.path.basename(path) in _FILTER_FOLDER_ALLOWED
            count = len(re.findall(_FILTER_FOLDER_NAME, text))
            folder_hits.append((os.path.relpath(path), count, allowed))
    assert not offenders, "filter code in a released file: " + "; ".join(offenders)
    stray = [f"{name} ({count}x)" for name, count, allowed in folder_hits if not allowed or count > 2]
    assert not stray, "the local folder name appears outside the two local paths: " + ", ".join(stray)
    return (f"no filter code in {len(files)} released files; the scan catches the "
            f"original lines and a multi-line clip; the folder name stands in {sum(c for _, c, _ in folder_hits)} "
            "local paths")


# ============================================================
# TESTS -- THE READER MEASUREMENTS AS AN INPUT
# ============================================================
#
# The reader measurements are one frozen input file, apart from every output of
# the pipeline, so that no run can overwrite them. Four tests keep it that way.


def _load_script(path, name):
    """Import a numbered script (03_join_ground_truth.py) as a module.

    The scripts start with a digit and cannot be imported by name. Importing
    runs their top level, which for 02_extract.py changes the working
    directory; it is put back.
    """
    import importlib.util

    cwd = os.getcwd()
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        os.chdir(cwd)
    return module


# Names that mean a write to disk. Left out on purpose: replace, copy and
# rename, which are also plain string and pandas methods and would flag
# harmless code.
_VALIDATION_WRITERS = {
    "to_csv", "to_excel", "to_parquet", "to_json", "to_pickle", "write_text", "write_bytes",
    "write", "writelines", "save", "dump", "ExcelWriter", "copy2", "copyfile", "move",
}


def _functions_that_write_validation_values(source, filename="<string>"):
    """Functions that contain a ``validation_...`` string and also write something.

    Such a function would put ``validation_mean`` and ``validation_max`` into a file
    that every pipeline run rewrites. Reading such a value is harmless; a function that
    reads it and writes in the same body is what this looks for. Deliberately blunt:
    a new function that trips it is rewritten or explicitly discussed.
    """
    import ast

    offenders = []
    for node in ast.walk(ast.parse(source, filename=filename)):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        marked = any(isinstance(item, ast.Constant) and isinstance(item.value, str)
                     and item.value.startswith("validation_") for item in ast.walk(node))
        if not marked:
            continue
        writes = set()
        for item in ast.walk(node):
            if not isinstance(item, ast.Call):
                continue
            name = item.func.attr if isinstance(item.func, ast.Attribute) else getattr(item.func, "id", None)
            if name in _VALIDATION_WRITERS:
                writes.add(name)
            if name == "open":
                modes = [arg.value for arg in item.args[1:2]
                         if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
                modes += [kw.value.value for kw in item.keywords if kw.arg == "mode"
                          and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)]
                if any(set(mode) & set("wax") for mode in modes):
                    writes.add("open")
        if writes:
            offenders.append(f"{filename}:{node.lineno} {node.name} ({', '.join(sorted(writes))})")
    return offenders


def test_reference_is_never_written_into_pipeline_output():
    """No released code may put reader values into a file a pipeline run rewrites.

    Two parts. Static: no function of the released code both mentions a
    ``validation_`` value and writes; the rule is shown to catch such a
    function and to let a read-only comparison pass. Behavioural: the join script refuses an
    output folder under one of the protected folder names (``CONFIG["geschuetzte_ordnernamen"]``,
    here two names for the test) and both scripts write into folders that pass that rule.
    """
    import pathlib

    bait = (
        "def enlargePETStatisticsResults(path, reference):\n"
        "    frame = pandas.read_excel(path)\n"
        "    frame.loc['validation_mean', 20] = reference\n"
        "    frame.to_excel(path)\n"
    )
    harmless = (
        "def compare(joined, golden):\n"
        "    g = golden[['case', 'validation_mean']]\n"
        "    return joined.merge(g, on='case')\n"
    )
    assert _functions_that_write_validation_values(bait), "the scan missed the known pattern"
    assert not _functions_that_write_validation_values(harmless), "the scan flags a plain read"

    files = [path for path in _released_python_files()
             if os.path.basename(path) != "run_tests.py"]
    offenders = []
    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            offenders += _functions_that_write_validation_values(handle.read(), os.path.relpath(path))
    assert not offenders, "writes reader values: " + "; ".join(offenders)

    join = _load_script(CONFIG["join_script"], "join_ground_truth")
    protected = ["pipeline_run", "case_results"]
    elsewhere = pathlib.Path(tempfile.gettempdir(), "no_run_here")
    for forbidden in (elsewhere / "pipeline_run" / "stage3", elsewhere / "PIPELINE_RUN" / "stage3",
                      elsewhere / "case_results" / "x"):
        try:
            join.guard(forbidden, protected)
        except SystemExit:
            continue
        raise AssertionError(f"the join script accepted the output folder {forbidden}")
    join.guard(elsewhere / "stage3", protected)
    join.guard(pathlib.Path(join.CONFIG["output_dir"]), protected)
    extract = _load_script(CONFIG["extract_script"], "extract_stage2")
    join.guard(pathlib.Path(extract.CONFIG["output_dir"]), protected)
    return (f"no function writes reader values in {len(files)} files; the join script refuses the "
            "protected folder names and both scripts write outside them")


def test_reference_plausibility_checks_catch_the_known_error():
    """Both checks must find a known kind of data entry error in the reference.

    The pattern: one case carries its liver mean as its
    L3 SUVmean, and that value lies above its L3 SUVmax. A mean above the maximum
    and a value copied from another organ must both be caught, and a corrected
    value must not be. The values below are made up and show only the pattern. The second wrong value (the liver value
    of its case) is caught by the second check only, the third by neither -- which
    is why checking against the source stays necessary. The data is synthetic
    (a made-up case name); this test needs no patient file.
    """
    import pandas as pd

    def case(l3_mean):
        rows = [("liver", "mean", 2.50), ("liver", "max", 4.00),
                ("aorta", "mean", 2.11), ("aorta", "max", 3.00),
                ("vertebra_L3", "mean", l3_mean), ("vertebra_L3", "max", 2.00)]
        return pd.DataFrame([{"dataset": "training", "case": "CASE-9101", "region_base": organ,
                              "reader_metric": metric, "value": value}
                             for organ, metric, value in rows])

    flagged = run_all_checks(case(2.50))
    assert "mean > max" in set(flagged["check"]), "a mean above the maximum was not caught"
    assert "liver == vertebra_L3 (mean)" in set(flagged["check"]), "a copied liver value was not caught"
    assert run_all_checks(case(1.40)).empty, "the corrected value was flagged"

    # A finding is only set aside when it is exactly the confirmed one.
    strict, _ = split_confirmed(flagged)
    assert len(strict) == len(flagged), "an unrelated finding was set aside as confirmed"
    return f"flagged value: {sorted(set(flagged['check']))}; corrected value: no finding"


# ============================================================
# TESTS -- THE AGGREGATION
# ============================================================


def _synthetic_casewise(n_cases=24, seed=3):
    """A case-wise table with the columns stage 3 delivers, for one cohort."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    rows = []
    for region, _ in aggregation.REGIONS:
        for index in range(n_cases):
            reference_mean = rng.uniform(1.2, 3.0)
            mean = reference_mean * (1 + 0.06 * rng.standard_normal()) + 0.05
            maximum = mean * (1.8 + 0.3 * rng.random())
            rows.append({
                "dataset": "training", "case": f"C{index:03d}", "region": region,
                "mean": mean, "median": mean - 0.03 + 0.02 * rng.standard_normal(),
                "max": maximum, "percentile_99_5": maximum * 0.85,
                "volume_ml": rng.uniform(5.0, 50.0),
                "reference_mean": reference_mean, "reference_max": reference_mean * 1.6,
            })
    return pd.DataFrame(rows)


def test_anderson_darling_reproduces_known_values():
    """The Anderson-Darling p-value and statistic follow known values.

    Wanted values are (A^2, p-value) pairs with n = 74, one for each of the four branches of the piecewise p-value
    formula. The statistic is compared with ``scipy.stats.anderson`` on data
    where the numerically stable and the direct form agree.
    """
    from scipy import stats

    published = [  # (A^2, p-value), n = 74
        (0.139369, 0.973467),    # corrected statistic below 0.2
        (0.237906, 0.775431),    # 0.2 to 0.34
        (0.462533, 0.250614),    # 0.34 to 0.6
        (0.910280, 0.019406),    # from 0.6 on
    ]
    for a2, wanted in published:
        got = aggregation.ad_p_value(a2, 74)
        assert abs(got - wanted) < 2e-6, (a2, got, wanted)

    rng = np.random.default_rng(11)
    sample = rng.standard_normal(80)
    statistic, p_value, stable = aggregation.normal_ad(sample)
    assert not stable
    assert abs(statistic - stats.anderson(sample, dist="norm").statistic) < 1e-9
    assert 0.0 < p_value <= 1.0

    skewed = np.exp(rng.standard_normal(80) * 1.2)
    assert aggregation.normal_ad(skewed)[1] < 0.05 < aggregation.normal_ad(sample)[1]
    return "p-value of all four branches matches the known values; statistic matches scipy"


def test_paired_test_selection_follows_normality():
    """The reported test is the t-test only where normality is supported (section 2.8)."""
    rng = np.random.default_rng(5)
    reference = rng.uniform(1.0, 3.0, 70)

    normal = aggregation.paired_agreement_row(reference + 0.05 + 0.1 * rng.standard_normal(70), reference)
    assert normal["Normality ok (diff) @ alpha"]
    assert normal["test used"] == "paired t-test"
    assert normal["reported p-value"] == normal["Paired t-test p"]

    skewed = aggregation.paired_agreement_row(reference + rng.exponential(0.3, 70), reference)
    assert not skewed["Normality ok (diff) @ alpha"]
    assert skewed["test used"] == "Wilcoxon signed-rank test"
    assert skewed["reported p-value"] == skewed["Wilcoxon signed-rank p"]

    # Both raw tests and both Anderson-Darling values stay in the row.
    for column in ("Paired t-test p", "Wilcoxon signed-rank p", "AD statistic (diff)",
                   "AD p-value (diff)", "reported p-value", "test used"):
        assert column in normal, column
    return (f"normal differences -> {normal['test used']}, skewed differences -> "
            f"{skewed['test used']}; the reported p-value is the raw p-value of that test")


def test_aggregation_keeps_its_conventions():
    """The conventions the manuscript does not state are kept, not tidied up.

    The sign of ``*_diff_GT`` differs between the blocks (reader minus pipeline
    in the mean block, pipeline minus reader in the other two), the standard
    deviations follow the ddof they are given, the pipeline median is paired with the
    reader mean. Changing any of them would move reported numbers.
    """
    rng = np.random.default_rng(2)
    reference = rng.uniform(1.0, 3.0, 40)
    pipeline = reference + 0.5 + 0.05 * rng.standard_normal(40)
    values = {short: aggregation.block_metrics(reference, pipeline, short, 1, 2, 50, ddof=0)
              for _, _, _, short in aggregation.BLOCKS}
    assert values["mean"]["_diff_GT"] < -0.4, values["mean"]["_diff_GT"]
    assert values["median"]["_diff_GT"] > 0.4 and values["max"]["_diff_GT"] > 0.4

    difference = pipeline - reference
    assert abs(values["mean"]["_std_GT"] - difference.std(ddof=0)) < 1e-12
    assert abs(values["mean"]["std"] - pipeline.std(ddof=0)) < 1e-12
    assert abs(values["mean"]["absolut_diff_SD"] - np.abs(difference).std(ddof=1)) < 1e-12
    assert abs(values["mean"]["_rel_mae"] - np.abs(difference).mean() / reference.mean() * 100) < 1e-12

    pairing = {short: (pipeline_column, reader_column)
               for _, pipeline_column, reader_column, short in aggregation.BLOCKS}
    assert pairing == {"mean": ("mean", "mean"), "median": ("median", "mean"), "max": ("max", "max")}
    return "diff_GT sign, ddof and the median-to-mean pairing are kept"


def test_spread_convention_is_the_sample_sd():
    """No reported SD over patients of the pipeline uses ddof = 0.

    Three parts. (1) The parameter file states ddof = 1 (``conventions.spread_over_patients``), and
    it is the value of ``aggregation.SPREAD_DDOF``. (2) No standard deviation in ``src/aggregation.py`` is computed with a fixed
    ddof = 0 or without a ddof: each ``.std(`` call takes the ddof it is handed or 1;
    ``04_aggregate.py`` hands its ddof to ``statistics_table``. (3) On a synthetic cohort, ddof = 1
    moves exactly the SD rows of the statistics table (``SPREAD_ROWS`` and the ``std`` /
    ``_std_GT`` rows of each block), against ddof = 0, to the sample SD, and nothing else. The SD
    inside a mask (stage 2) and Lin's CCC are outside the convention by decision.
    """
    import ast

    import yaml

    assert aggregation.SPREAD_DDOF == 1, aggregation.SPREAD_DDOF
    with open(CONFIG["parameter_file"], "r", encoding="utf-8") as handle:
        stated = yaml.safe_load(handle)["conventions"]["spread_over_patients"]
    assert stated == 1 == aggregation.SPREAD_DDOF, ("parameter file and code disagree", stated)

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "src", "aggregation.py"), "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    calls = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("std", "var"):
            calls += 1
            given = {kw.arg: kw.value for kw in node.keywords}
            assert "ddof" in given, f"src/aggregation.py:{node.lineno}: a standard deviation without ddof"
            value = given["ddof"]
            fixed_zero = isinstance(value, ast.Constant) and value.value == 0
            assert not fixed_zero, f"src/aggregation.py:{node.lineno}: a standard deviation with a fixed ddof = 0"
            assert (isinstance(value, ast.Name) and value.id == "ddof") or (
                isinstance(value, ast.Constant) and value.value == 1), f"src/aggregation.py:{node.lineno}"
    assert calls >= 7, calls
    # No parameter ddof of src/aggregation.py has a default: every call states its convention.
    with_default = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            positional = node.args.posonlyargs + node.args.args
            with_default += [f"{node.name}:{node.lineno}" for arg in positional[len(positional) - len(node.args.defaults):]
                             if arg.arg == "ddof"]
            with_default += [f"{node.name}:{node.lineno}" for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults)
                             if arg.arg == "ddof" and default is not None]
    assert not with_default, "a parameter ddof with a default in src/aggregation.py: " + ", ".join(with_default)
    with open(CONFIG["aggregate_script"], "r", encoding="utf-8") as handle:
        driver = ast.parse(handle.read())
    handed = [node for node in ast.walk(driver) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "statistics_table"]
    assert handed and all(any(kw.arg == "ddof" for kw in node.keywords) for node in handed), \
        "04_aggregate.py does not hand its ddof to statistics_table"

    frame = _synthetic_casewise()
    population = aggregation.statistics_table(frame, seed=7, cohort_index=0, n_boot=40, ddof=0)
    sample = aggregation.statistics_table(frame, seed=7, cohort_index=0, n_boot=40,
                                          ddof=aggregation.SPREAD_DDOF)
    spread_rows = set(aggregation.SPREAD_ROWS)
    for prefix, _, _, short in aggregation.BLOCKS:
        spread_rows |= {f"{prefix}_std", f"{short}_std_GT"}
    changed = {row for row in population.index
               if not np.allclose(population.loc[row], sample.loc[row], rtol=0, atol=0)}
    assert changed == spread_rows, (sorted(changed - spread_rows), sorted(spread_rows - changed))
    for region, column in aggregation.REGIONS:
        rows = frame[frame["region"] == region].sort_values("case")
        n = len(rows)
        for ddof, table in ((0, population), (1, sample)):
            assert abs(table.loc["std_volume_ml", column] - rows["volume_ml"].std(ddof=ddof)) < 1e-12
            assert abs(table.loc["reference_based_std_of_mean", column] - rows["reference_mean"].to_numpy().std(ddof=ddof)) < 1e-12
            assert abs(table.loc["reference_based_std_of_max", column] - rows["reference_max"].to_numpy().std(ddof=ddof)) < 1e-12
        for prefix, pipeline_column, reader_column, short in aggregation.BLOCKS:
            factor = sample.loc[f"{prefix}_std", column] / population.loc[f"{prefix}_std", column]
            assert abs(factor - np.sqrt(n / (n - 1))) < 1e-12, (region, prefix, factor)
            factor = sample.loc[f"{short}_std_GT", column] / population.loc[f"{short}_std_GT", column]
            assert abs(factor - np.sqrt(n / (n - 1))) < 1e-12, (region, short, factor)
    assert "sample standard deviation (ddof = 1)" in " ".join(aggregation.CONVENTIONS.split())
    assert "ddof = 0" not in aggregation.CONVENTIONS.replace("Lin's CCC", "")
    return (f"parameter file ddof = {stated}, the value of SPREAD_DDOF; {calls} SD calls in "
            f"src/aggregation.py, none with a fixed ddof = 0, no parameter ddof with a default; ddof = 1 moves exactly the "
            f"{len(spread_rows)} SD rows "
            f"by sqrt(n/(n-1))")


def test_aggregation_bootstraps_are_seeded():
    """Same seed, same table; another seed moves the bootstrap rows and nothing else."""
    frame = _synthetic_casewise()
    first = aggregation.statistics_table(frame, seed=7, cohort_index=0, n_boot=60, ddof=1)
    again = aggregation.statistics_table(frame, seed=7, cohort_index=0, n_boot=60, ddof=1)
    assert first.equals(again), "the same seed gave a different table"
    other = aggregation.statistics_table(frame, seed=8, cohort_index=0, n_boot=60, ddof=1)
    bootstrap_rows = [row for row in first.index
                      if any(marker in row for marker in aggregation.BOOTSTRAP_ROW_MARKERS)]
    assert len(bootstrap_rows) == 18, len(bootstrap_rows)
    assert not first.loc[bootstrap_rows].equals(other.loc[bootstrap_rows]), "the seed had no effect"
    deterministic = [row for row in first.index if row not in bootstrap_rows]
    assert first.loc[deterministic].equals(other.loc[deterministic]), "a seed moved a deterministic row"
    return f"{len(bootstrap_rows)} bootstrap rows are seeded; the other {len(deterministic)} rows do not depend on the seed"


# ============================================================
# TESTS -- THE COMPARISON OF THE ESTIMATORS
# ============================================================


def test_holm_adjustment_on_a_known_example():
    """The Holm-Bonferroni adjustment on examples whose solution is known.

    By the definition (worked out by hand): of four p-values 0.01, 0.04, 0.03 and 0.005 the smallest is multiplied
    by 4, the next by 3, the next by 2 and the largest by 1, and the running maximum keeps the adjusted values in
    the order of the raw ones: 0.02, 0.03, 0.06 and 0.04 become 0.02, 0.03, 0.06 and 0.06. A product above 1 is
    cut at 1, equal p-values get equal adjusted values, the result stays in the order of the input, and input that
    is not a p-value is refused. The last example is the block of nine comparisons of the development cohort (the
    post-processed regions, pipeline) with the adjusted values printed to four digits.
    """
    got = aggregation.holm_adjust([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(got, [0.03, 0.06, 0.06, 0.02], rtol=0, atol=1e-15)
    np.testing.assert_allclose(aggregation.holm_adjust([0.6, 0.3, 0.9]), [1.0, 0.9, 1.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(aggregation.holm_adjust([0.01, 0.2, 0.01]), [0.03, 0.2, 0.03], rtol=0, atol=1e-15)
    np.testing.assert_allclose(aggregation.holm_adjust([0.02]), [0.02], rtol=0, atol=1e-15)

    rng = np.random.default_rng(4)
    raw = rng.uniform(0.0, 1.0, 25) ** 3
    adjusted = aggregation.holm_adjust(raw)
    assert adjusted.shape == raw.shape and (adjusted >= raw).all() and (adjusted <= 1.0).all()
    order = np.argsort(raw, kind="stable")
    assert (np.diff(adjusted[order]) >= 0).all(), "the adjusted values must not fall in the order of the raw ones"

    raw = [0.06084, 5.815e-13, 4.521e-13, 0.03494, 8.580e-13, 8.580e-13, 0.9335, 2.353e-07, 8.185e-08]
    printed = [0.1217, 4.652e-12, 4.069e-12, 0.1048, 6.006e-12, 6.006e-12, 0.9335, 9.411e-07, 4.093e-07]
    np.testing.assert_allclose(aggregation.holm_adjust(raw), printed, rtol=1e-3, atol=0)

    for bad in ([], [0.5, float("nan")], [0.5, 1.2], [-0.1, 0.5]):
        try:
            aggregation.holm_adjust(bad)
        except ValueError:
            continue
        raise AssertionError(f"the Holm adjustment accepted {bad!r}")
    return "hand-worked examples, the cap at 1, ties, the order of the input and the nine-comparison block agree; bad input is refused"


def test_estimator_comparison_table_on_a_synthetic_cohort():
    """The comparison of the estimators on a case-wise table of known content.

    6 rows, one per region in the order of ``aggregation.REGIONS``, each SUVmean against SUVmedian (section 2.8). The
    paired samples are the case-wise absolute errors ``|pipeline - reader|``, both against the reader's mean
    (``same_reference``); the difference is the error of the SUVmean minus the error of the SUVmedian. Every test
    column is the row of ``paired_agreement_row`` on those errors, and the reported test follows the rule of section
    2.8: the paired t-test if the Anderson-Darling p-value of the differences exceeds 0.05, otherwise the Wilcoxon
    test. The Wilcoxon rank sums: W+ + W- = m(m + 1)/2 for the m non-zero differences, W = min(W+, W-) is the
    statistic of scipy.stats.wilcoxon. Median, quartiles and the MAE of both estimators are those of the errors.
    ``p_holm`` is the Holm-Bonferroni adjustment within each family of three (post-processed and plain regions). The
    order of the input rows does not matter.
    """
    import pandas as pd
    from scipy import stats

    rng = np.random.default_rng(31)
    frame = _synthetic_casewise(n_cases=30, seed=5)
    # One region gets a skewed shift, so that the rule has both outcomes to decide: normal differences (t-test) and
    # skewed ones (Wilcoxon).
    liver = frame["region"] == "liver"
    frame.loc[liver, "median"] = frame.loc[liver, "mean"] + rng.exponential(0.4, int(liver.sum()))
    aorta = frame["region"] == "aorta"
    frame.loc[aorta, "median"] = frame.loc[aorta, "mean"] + 0.1 * rng.standard_normal(int(aorta.sum()))

    differences = {}
    table = aggregation.estimator_comparison_table(frame, differences=differences)
    columns = ["region", "comparison", "same_reference", "n (paired)", "median difference of the absolute errors",
               "Q1 difference of the absolute errors", "Q3 difference of the absolute errors", "MAE SUVmean",
               "MAE SUVmedian", "Paired t-test p", "Paired t-test interpretation", "Wilcoxon signed-rank p",
               "Wilcoxon interpretation", "AD statistic (diff)", "AD p-value (diff)", "Normality ok (diff) @ alpha",
               "reported p-value", "test used", "Wilcoxon W", "Wilcoxon W+", "Wilcoxon W-", "Wilcoxon z",
               "n nonzero differences", "p_holm"]
    assert list(table.columns) == columns, list(table.columns)
    assert len(table) == 6
    assert list(table["region"]) == [region for region, _ in aggregation.REGIONS]
    assert list(table["comparison"]) == ["mean vs median"] * 6
    assert list(table["same_reference"]) == [True] * 6
    assert (table["n (paired)"] == 30).all()
    assert set(differences) == {f"{r} {c}" for r, c in zip(table["region"], table["comparison"])}

    reader = {"mean": "reference_mean", "median": "reference_mean", "max": "reference_max"}
    for _, row in table.iterrows():
        part = frame[frame["region"] == row["region"]].sort_values("case")
        first, second = row["comparison"].split(" vs ")
        error = {name: np.abs(part[name].to_numpy(dtype=float) - part[reader[name]].to_numpy(dtype=float))
                 for name in (first, second)}
        wanted = aggregation.paired_agreement_row(error[first], error[second])
        for key, value in wanted.items():
            if isinstance(value, float):
                assert abs(row[key] - value) <= 1e-12 * max(1.0, abs(value)), (row["region"], row["comparison"], key)
            else:
                assert row[key] == value, (row["region"], row["comparison"], key, row[key], value)
        difference = error[first] - error[second]
        assert abs(row["median difference of the absolute errors"] - np.median(difference)) < 1e-12
        assert abs(row["Q1 difference of the absolute errors"] - np.percentile(difference, 25)) < 1e-12
        assert abs(row["Q3 difference of the absolute errors"] - np.percentile(difference, 75)) < 1e-12
        assert abs(row[f"MAE SUV{first}"] - error[first].mean()) < 1e-12
        assert abs(row[f"MAE SUV{second}"] - error[second].mean()) < 1e-12
        m = int((difference != 0).sum())
        assert row["n nonzero differences"] == m
        assert row["Wilcoxon W+"] + row["Wilcoxon W-"] == m * (m + 1) / 2, (row["region"], "rank sums")
        assert row["Wilcoxon W"] == min(row["Wilcoxon W+"], row["Wilcoxon W-"])
        assert row["Wilcoxon W"] == float(stats.wilcoxon(difference).statistic), row["region"]
        assert row["Wilcoxon z"] <= 0.0
        np.testing.assert_allclose(differences[f"{row['region']} {row['comparison']}"], error[first] - error[second],
                                   rtol=0, atol=1e-12)
        normal = row["AD p-value (diff)"] > 0.05
        assert row["test used"] == ("paired t-test" if normal else "Wilcoxon signed-rank test")
        assert row["reported p-value"] == (row["Paired t-test p"] if normal else row["Wilcoxon signed-rank p"])
    chosen = dict(zip(zip(table["region"], table["comparison"]), table["test used"]))
    assert chosen[("aorta", "mean vs median")] == "paired t-test", chosen[("aorta", "mean vs median")]
    assert chosen[("liver", "mean vs median")] == "Wilcoxon signed-rank test", chosen[("liver", "mean vs median")]

    families = 0
    for _, regions in aggregation.ESTIMATOR_HOLM_FAMILIES:
        member = table["region"].isin(regions)
        assert int(member.sum()) == 3
        np.testing.assert_allclose(table.loc[member, "p_holm"], aggregation.holm_adjust(table.loc[member, "reported p-value"]),
                                   rtol=0, atol=0)
        assert (table.loc[member, "p_holm"] >= table.loc[member, "reported p-value"]).all()
        families += 1
    assert families == 2 and (table["p_holm"] <= 1.0).all()

    shuffled = aggregation.estimator_comparison_table(frame.sample(frac=1.0, random_state=1))
    pd.testing.assert_frame_equal(shuffled, table)

    return ("6 rows SUVmean against SUVmedian in the order of the regions; test columns equal "
            "paired_agreement_row on the absolute errors; the reported test follows the normality rule "
            f"({int((table['test used'] == 'paired t-test').sum())} t-tests, "
            f"{int((table['test used'] != 'paired t-test').sum())} Wilcoxon); W+ + W- = m(m + 1)/2, W as in scipy; "
            "Holm within the two families of three")



# ============================================================
# TESTS -- THE CODE DOES WHAT THE MANUSCRIPT DESCRIBES
# ============================================================
# One test per statement of the manuscript about the method that no other test pins down
# already; see the docstring of each for the statement.


def _pipeline_python_files():
    """The released pipeline code: the numbered drivers and src/, without run_tests.py."""
    return [path for path in _released_python_files() if os.path.basename(path) != "run_tests.py"]


def _calls_by_function(path):
    """{function name: set of names it calls} for the top-level functions of a file, plus "<module>"."""
    import ast

    with open(path, "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    calls = {}

    def called(node):
        names = set()
        for inner in ast.walk(node):
            if isinstance(inner, ast.Call):
                function = inner.func
                if isinstance(function, ast.Name):
                    names.add(function.id)
                elif isinstance(function, ast.Attribute):
                    names.add(function.attr)
        return names

    module_level = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            calls[node.name] = called(node)
        else:
            module_level |= called(node)
    calls["<module>"] = module_level
    return calls, tree


def test_reader_values_come_only_from_the_reference_table():
    """The reader measurements are the target, and they come from data/reference_measurements.csv alone.

    Static: no released pipeline file reads ``pet_statistics.xlsx``, and no function reads the columns
    ``validation_mean`` or ``validation_max``. (``src/aggregation.py`` uses the words only in the row labels of the
    statistics tables.) Behavioural: the join puts the value of the reference table into
    ``reference_mean``/``reference_max``.
    """
    import ast
    import re

    import pandas as pd

    readers = []
    for path in _pipeline_python_files():
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
        tree = ast.parse(text)
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            body = ast.get_source_segment(text, node) or ""
            body_without_doc = body.replace(ast.get_docstring(node) or "", "")
            if re.search(r"pet_statistics\.xlsx", body_without_doc) and re.search(r"read_|open\(", body_without_doc):
                readers.append((os.path.basename(path), node.name, "pet_statistics.xlsx"))
            for node_inner in ast.walk(node):
                if isinstance(node_inner, ast.Constant) and node_inner.value in ("validation_mean", "validation_max"):
                    readers.append((os.path.basename(path), node.name, node_inner.value))
    places = sorted({(f, fn) for f, fn, _ in readers})
    assert places == [], places

    join = _load_script(CONFIG["join_script"], "join_m1")
    reference = pd.DataFrame({
        "dataset": ["training"] * 4, "case": ["C001", "C001", "C002", "C002"],
        "region_base": ["vertebra_L3"] * 4, "reader_metric": ["mean", "max", "mean", "max"],
        "value": [1.40, 2.9, 1.30, 2.00], "used_in_analysis": [True] * 4})
    biomarker = pd.DataFrame({"case": ["C001", "C002"], "dataset": ["training"] * 2,
                              "region": ["l3 no cortical bone"] * 2, "mean": [1.4, 1.3], "median": [1.38, 1.31],
                              "max": [2.5, 2.0]})
    joined = join.join(biomarker, reference, join.CONFIG)
    assert list(joined["reference_mean"]) == [1.40, 1.30] and list(joined["reference_max"]) == [2.9, 2.00]
    return "pet_statistics.xlsx and validation_mean/_max are read nowhere; the join takes the reader values from the reference table"


def test_pipeline_median_is_paired_with_the_reader_mean():
    """The pipeline SUVmedian is held against the reader's SUVmean (syngo.via gives no median for a VOI).

    The pairing is a table in the code, ``PAIRING`` of ``03_join_ground_truth.py``: mean with mean, median with mean,
    max with max; the join writes it out as ``paired_reference_for_<metric>``, and the aggregation pairs the same way
    (``aggregation.BLOCKS``).
    """
    import pandas as pd

    join = _load_script(CONFIG["join_script"], "join_m4")
    assert join.PAIRING == {"mean": "mean", "median": "mean", "max": "max"}, join.PAIRING
    assert {short: reader for _, _, reader, short in aggregation.BLOCKS} == {"mean": "mean", "median": "mean", "max": "max"}
    reference = pd.DataFrame({"dataset": ["training"] * 2, "case": ["C001"] * 2, "region_base": ["liver"] * 2,
                              "reader_metric": ["mean", "max"], "value": [2.0, 3.5], "used_in_analysis": [True] * 2})
    biomarker = pd.DataFrame({"case": ["C001"], "dataset": ["training"], "region": ["liver_postprocessed"],
                              "mean": [2.1], "median": [2.05], "max": [3.0]})
    joined = join.join(biomarker, reference, join.CONFIG).iloc[0]
    assert joined["paired_reference_for_median"] == 2.0 and joined["paired_reference_for_mean"] == 2.0
    assert joined["paired_reference_for_max"] == 3.5
    assert abs(joined["difference_median"] - 0.05) < 1e-12
    return "pairing mean-mean, median-mean, max-max in the join and in the aggregation"


def _aorta_volume(stray_heart=True, second_aorta_component=True):
    """A small segmentation: heart in z 10..19, a left atrium, an aorta in two pieces, a stray heart voxel."""
    segmentation = np.zeros((24, 24, 34), dtype=np.int16)
    segmentation[4:12, 4:14, 10:20] = 44                 # heart
    segmentation[6:10, 6:10, 12:16] = 45                 # left atrium
    segmentation[16:20, 2:6, 4:30] = 7                   # aorta, main piece
    if second_aorta_component:
        segmentation[16:20, 10:14, 12:18] = 7            # aorta, detached piece inside the heart range
    if stray_heart:
        segmentation[2, 2, 31] = 46                      # a single heart voxel far above the heart
    return segmentation


def test_component_selection_only_on_the_heart_map():
    """Section 2.5: the largest connected component is kept of the heart map, never of an organ mask.

    It exists so that the crop limits are right: TotalSegmentator occasionally gives single heart labels far outside
    the heart, and without it the aorta would be cropped to a much too long z range. Static: in the released pipeline
    ``keep_largest_component`` is called in ``crop_mask_to_heart_height`` and nowhere else. Behavioural: an aorta in two
    pieces goes through ``postprocess_aorta`` (no erosion, no ventral correction) and both pieces come out; the crop
    ends at the heart, not at the stray heart voxel; a segmentation without heart voxels leaves the aorta mask as it is.
    """
    from scipy.ndimage import label as connected

    callers = []
    for path in _pipeline_python_files():
        calls, _ = _calls_by_function(path)
        callers += [(os.path.basename(path), name) for name, names in calls.items() if "keep_largest_component" in names]
    assert callers == [("postprocessing.py", "crop_mask_to_heart_height")], callers

    segmentation = _aorta_volume()
    pet = np.ones(segmentation.shape, dtype=np.float32)
    _, mask, steps = postprocess_aorta(segmentation, pet, 1.0, target_fraction=1.0, ventral_correction=False)
    assert steps == 0
    _, pieces = connected(mask)
    assert pieces == 2, f"the aorta lost a component: {pieces} left"
    z = np.argwhere(mask)[:, 2]
    assert z.min() == 10 and z.max() == 18, (z.min(), z.max())
    no_heart = np.where(np.isin(segmentation, [44, 45, 46, 47, 48]), 0, segmentation)
    raw = extract_organ_mask(no_heart, 7)
    assert np.array_equal(crop_mask_to_heart_height(raw, no_heart), raw)
    return ("keep_largest_component only in crop_mask_to_heart_height; an aorta in two pieces keeps both, the crop is "
            "z 10..18 of the heart (stray voxel at z 31 ignored), no heart leaves the mask unchanged")


def test_parameters_reach_the_pipeline_from_the_parameter_file():
    """tau, the Hounsfield cutoff and the aorta switches come from config/final_parameters.yaml, not from the code.

    Statements: aorta erosion to tau of the remaining volume (section 2.6, now 0.20), ventral correction over the left
    atrium with the statistics on the mask after it, L3 de-masking at theta_HU = 800 before the erosion, the threshold
    applied to the CT and not to the PET. ``extract_case`` is run on a small volume with unusual parameters (tau 0.37,
    0.41, 0.53, cutoff 777) and the values the organ functions receive are recorded; the parameter file gives aorta tau
    0.20 and the ventral correction. L3: a block half above 800 HU in the CT and half
    above 800 in the PET keeps exactly the half that is low in the CT.
    """
    import extraction

    extract = _load_script(CONFIG["extract_script"], "extract_m8")
    with open(CONFIG["parameter_file"], "r", encoding="utf-8") as handle:
        import yaml
        parameters_file = yaml.safe_load(handle)
    revision = extract.pipeline_parameters(parameters_file)
    assert revision == parameters_file["postprocessing"]
    assert revision["aorta"]["tau"] == 0.20
    assert revision["aorta"]["ventral_correction"] is True
    assert revision["l3"]["hu_cutoff"] == 800 and revision["l3"]["order"] == ["hu_demasking", "relative_erosion"]

    received = {}
    originals = {name: getattr(extraction, name) for name in ("postprocess_l3", "postprocess_liver", "postprocess_aorta")}

    def recorder(name):
        def call(*args, **kwargs):
            received[name] = kwargs
            return originals[name](*args, **kwargs)
        return call

    unusual = {"l3": {"tau": 0.53, "hu_cutoff": 777}, "liver": {"tau": 0.41},
               "aorta": {"tau": 0.37, "ventral_correction": True}}
    segmentation = _aorta_volume(stray_heart=False)
    segmentation[2:8, 16:22, 2:8] = 5                    # liver
    segmentation[14:22, 16:22, 20:28] = 20               # L3
    pet = np.random.default_rng(3).uniform(1.0, 3.0, segmentation.shape).astype(np.float32)
    ct = np.zeros(segmentation.shape, dtype=np.float32)
    try:
        for name in originals:
            setattr(extraction, name, recorder(name))
        extraction.extract_case(segmentation, pet, ct, 1.0, unusual)
    finally:
        for name, function in originals.items():
            setattr(extraction, name, function)
    assert received["postprocess_aorta"] == {"target_fraction": 0.37, "ventral_correction": True}
    assert received["postprocess_liver"] == {"target_fraction": 0.41}
    assert received["postprocess_l3"] == {"target_fraction": 0.53, "hu_cutoff": 777.0}

    segmentation = np.zeros((12, 12, 12), dtype=np.int16)
    segmentation[2:10, 2:10, 2:10] = 20
    ct = np.zeros(segmentation.shape, dtype=np.float32)
    ct[:, :, 6:] = 1000.0                                # dense bone in the upper half of the CT
    pet = np.ones(segmentation.shape, dtype=np.float32)
    pet[:, :, :6] = 900.0                                # a high PET value in the lower half
    statistics, mask, _ = postprocess_l3(segmentation, pet, ct, 1.0, target_fraction=1.0, hu_cutoff=800)
    assert int(mask.sum()) == 8 * 8 * 4 and mask[:, :, 6:].sum() == 0, int(mask.sum())
    assert statistics["mean"] == 900.0
    return ("tau, cutoff and switches arrive from the parameters as given (aorta 0.37, liver 0.41, L3 0.53 / 777); the "
            "parameter file: aorta 0.20, ventral correction, statistics on the final mask; L3 de-masks on the CT")


def test_resampling_kernel_comes_from_the_parameter_file():
    """The kernel that brings the PET onto the CT grid is ``resampling.interpolator`` of the parameter file.

    The parameter file sets ``bspline3``, the kernel of the numbers of the article (``sitkBSpline``). A synthetic case
    without a frozen resampled PET (only ``PET_SUV_niftii/..._suv.nii.gz`` on a coarser grid) is run through
    ``run_extraction`` of ``02_extract.py`` once with the parameter file as it is and once each with the kernel set
    to ``linear`` and ``nearest``: the SUVmean of the raw liver region must equal, to the last bit, the mean over the
    same mask of the PET resampled directly with the SimpleITK interpolator the name stands for, and the three kernels
    must give three different values. An unknown name stops the run before the first case.
    """
    import contextlib
    import copy
    import io

    import yaml

    import extraction

    try:
        import nibabel  # noqa: F401
    except ImportError:
        return "SKIPPED: nibabel is not installed"

    with open(CONFIG["parameter_file"], "r", encoding="utf-8") as handle:
        parameters_file = yaml.safe_load(handle)
    assert parameters_file["resampling"]["interpolator"] == "bspline3", parameters_file["resampling"]["interpolator"]
    assert extraction.DEFAULT_INTERPOLATOR == "bspline3"
    assert extraction.INTERPOLATORS == {"bspline3": "sitkBSpline", "linear": "sitkLinear",
                                        "nearest": "sitkNearestNeighbor"}, extraction.INTERPOLATORS

    extract = _load_script(CONFIG["extract_script"], "extract_resampling_kernel")
    unknown = copy.deepcopy(parameters_file)
    unknown["resampling"]["interpolator"] = "cubic"
    try:
        extract.resampling_interpolator(unknown)
    except SystemExit as exc:
        assert "allowed" in str(exc) and "bspline3" in str(exc), str(exc)
    else:
        raise AssertionError("an unknown resampling.interpolator was accepted")

    case = "CASE-9102"
    means = {}
    with tempfile.TemporaryDirectory() as base:
        root = os.path.join(base, "cohort")
        visit = os.path.join(root, case, "Visit01")
        segmentation = np.zeros((24, 24, 24), dtype=np.int16)
        segmentation[3:13, 4:14, 5:15] = 5
        segmentation[14:21, 3:9, 4:20] = 7
        segmentation[4:12, 15:22, 14:21] = 20
        seg_image = sitk.GetImageFromArray(segmentation.transpose())
        seg_image.SetSpacing((2.0, 2.0, 2.0))
        seg_image.SetOrigin((0.0, 0.0, 0.0))
        ct_image = sitk.GetImageFromArray(np.zeros((24, 24, 24), dtype=np.float32))
        ct_image.CopyInformation(seg_image)
        x, y, z = np.meshgrid(*(np.arange(9) * 6.0,) * 3, indexing="ij")
        field = 2.0 + 0.002 * (x - 20.0) ** 2 + np.sin(y / 7.0) + 0.5 * np.cos(z / 5.0)
        pet_image = sitk.GetImageFromArray(field.transpose().astype(np.float32))
        pet_image.SetSpacing((6.0, 6.0, 6.0))
        pet_image.SetOrigin((-1.0, -1.0, -1.0))
        files = {os.path.join(visit, "TotalSegmentatorResults", "output.nii"): seg_image,
                 os.path.join(visit, "CT_niftii", f"{case}_ct.nii.gz"): ct_image,
                 os.path.join(visit, "PET_SUV_niftii", f"{case}_suv.nii.gz"): pet_image}
        for path, image in files.items():
            os.makedirs(os.path.dirname(path), exist_ok=True)
            sitk.WriteImage(image, path)
        run = {"cases": root, "conversions": root}
        paths = extract.case_paths(run, case)
        assert paths["pet_resampled"] is None and paths["pet_source"] is not None, paths

        liver = segmentation == 5
        for kernel in ("bspline3", "linear", "nearest"):
            settings = copy.deepcopy(parameters_file)
            if kernel != "bspline3":
                settings["resampling"]["interpolator"] = kernel
            extract.CONFIG.update({"runs": {"training": run}, "only_runs": [], "only_cases": [], "max_cases_per_run": 0,
                                   "cache_per_case": False, "recompute": True})
            output = os.path.join(base, f"output_{kernel}")
            os.makedirs(output)
            with contextlib.redirect_stdout(io.StringIO()):
                frame, code = extract.run_extraction("probe", extract.pipeline_parameters(settings), settings,
                                                     output)
            assert code == 0 and len(frame) == 6, (kernel, code, len(frame))
            row = frame[frame["region"] == "liver"].iloc[0]
            resample = sitk.ResampleImageFilter()
            resample.SetReferenceImage(seg_image)
            resample.SetInterpolator(getattr(sitk, extraction.INTERPOLATORS[kernel]))
            direct = sitk.GetArrayFromImage(sitk.Cast(resample.Execute(pet_image), sitk.sitkFloat32)).transpose()
            want = float(np.mean(direct.astype(np.float64)[liver]))
            assert row["mean"] == want, (kernel, row["mean"], want)
            fingerprint = extract.parameter_fingerprint(extract.pipeline_parameters(settings), kernel)
            assert row["parameter_fingerprint"] == fingerprint, (kernel, row["parameter_fingerprint"], fingerprint)
            means[kernel] = want
    assert len(set(means.values())) == 3, means
    default_fingerprint = extract.parameter_fingerprint(extract.pipeline_parameters(parameters_file))
    assert default_fingerprint == extract.parameter_fingerprint(extract.pipeline_parameters(parameters_file), "bspline3")
    return ("the parameter file sets bspline3; through 02_extract.py the liver SUVmean of a case without a frozen "
            "resampled PET is " + ", ".join(f"{k} {v:.6f}" for k, v in means.items())
            + ", each equal to the direct SimpleITK resampling with that kernel; an unknown name stops the run")


def test_no_undescribed_step_in_the_pipeline():
    """No step that the methods do not describe: no hole filling, no component selection of an organ mask.

    An extra step that tidies the organ mask is not varied in any reported grid and is not in any methods paragraph; that no trace of it is in any released file is held by test_grid_search_has_only_one_mask_variant.
    Here: ``fill_holes`` is defined in ``src/postprocessing.py`` and called nowhere; the organ handlers and
    ``extract_case`` call no ``keep_largest_component`` and no ``fill_holes``. The parameter file says the same for
    liver and L3.
    """
    import yaml

    found = []
    for path in _pipeline_python_files():
        calls, tree = _calls_by_function(path)
        called = set().union(*calls.values())
        if "fill_holes" in called:
            found.append((os.path.basename(path), "fill_holes called"))
        for handler in ("postprocess_liver", "postprocess_l3", "postprocess_aorta", "extract_case"):
            if handler in calls:
                extra = calls[handler] & {"keep_largest_component", "fill_holes"}
                found += [(os.path.basename(path), f"{handler} calls {e}") for e in extra]
    assert not found, found
    with open(CONFIG["parameter_file"], "r", encoding="utf-8") as handle:
        post = yaml.safe_load(handle)["postprocessing"]
    for organ in ("liver", "l3"):
        assert post[organ]["largest_component"] is False and post[organ]["fill_holes"] is False, organ
    assert post["aorta"]["largest_component_on_aorta"] is False
    return "fill_holes never called, organ handlers without component selection or hole filling"


def test_bland_altman_difference_and_limits():
    """Bland-Altman: the difference is reading minus pipeline (c - pp), the limits mean +- 1.96 SD (ddof of the convention).

    Hand example: reading 2, 3, 4, 5, pipeline 1, 3, 3, 6 give differences 1, 0, 1, -1, mean 0.25; the SD is
    sqrt(2.75 / 3) = 0.957427 with ddof = 1 and sqrt(2.75 / 4) = 0.829156 with ddof = 0. The figure driver draws the
    limits from ``aggregation.bland_altman`` and computes no SD of its own.
    """
    import ast

    reading, pipeline = np.array([2.0, 3.0, 4.0, 5.0]), np.array([1.0, 3.0, 3.0, 6.0])
    for ddof, sd in ((1, np.sqrt(2.75 / 3)), (0, np.sqrt(2.75 / 4))):
        result = aggregation.bland_altman(reading, pipeline, ddof)
        assert abs(result["bias"] - 0.25) < 1e-15 and abs(result["sd"] - sd) < 1e-15, (ddof, result)
        assert abs(result["loa_upper"] - (0.25 + 1.96 * sd)) < 1e-15 and abs(result["loa_lower"] - (0.25 - 1.96 * sd)) < 1e-15
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "06_figures.py"), "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    own_sd = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr in ("std", "var")]
    uses = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "bland_altman"]
    assert not own_sd and uses, (own_sd, uses)
    return "c - pp, bias 0.25, limits bias +- 1.96 SD (ddof 1: 0.957427, ddof 0: 0.829156); 06_figures.py uses it"


def test_production_path_has_no_mode():
    """The production path knows one way: no second mode in 02, 03, 04 and the parameter file.

    A switch between two states in the production code is ballast and invites confusion for anyone who builds on
    this repository. The check reads the source text of the three stage scripts and of the parameter file,
    comments included, and checks that none of the three takes a mode from its CONFIG and that the parameter file
    carries no second post-processing block.
    """
    import yaml

    here = os.path.dirname(os.path.abspath(__file__))
    word = "published" + "_baseline"
    files = ["02_extract.py", "03_join_ground_truth.py", "04_aggregate.py", os.path.join("config", "final_parameters.yaml")]
    hits = []
    for name in files:
        with open(os.path.join(here, name), "r", encoding="utf-8") as handle:
            hits += [f"{name}:{number}" for number, line in enumerate(handle, start=1) if word in line]
    assert not hits, f"{word} in the production path: {hits}"
    for name, script in (("02_extract.py", CONFIG["extract_script"]), ("03_join_ground_truth.py", CONFIG["join_script"]),
                         ("04_aggregate.py", CONFIG["aggregate_script"])):
        module = _load_script(script, "no_mode_" + name[:2])
        assert not {"mode", "modus"} & set(module.CONFIG), f"{name} takes a mode from its CONFIG"
    with open(CONFIG["parameter_file"], "r", encoding="utf-8") as handle:
        parameters = yaml.safe_load(handle)
    blocks = [key for key in parameters if key.startswith("postprocessing")]
    assert blocks == ["postprocessing"], blocks
    assert isinstance(parameters["conventions"]["spread_over_patients"], int)
    return f"no {word} in {len(files)} files of the production path; no mode in a CONFIG; one post-processing block"


def test_readme_has_one_source():
    """README.md is the only README of the tree.

    A second copy of the same text (a template from which a released README is built) drifts: a change at the visible
    place does not reach the place that takes effect. The check lists every file of the tree whose name is a README,
    outside the environments and the output folders.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    skip = {".git", ".venv", "venv", "__pycache__", "output", "figures_output", ".idea", ".vscode"}
    found = []
    for root, folders, names in os.walk(here):
        folders[:] = [f for f in folders if f not in skip]
        found += [os.path.relpath(os.path.join(root, n), here) for n in names if n.lower().startswith("readme")]
    assert found == ["README.md"], f"more than one README source: {sorted(found)}"
    return "README.md is the only README of the tree"


TESTS = [
    test_bqml_reference_factor,
    test_fallback_without_start_datetime,
    test_midnight_case,
    test_cnts_and_gml_are_not_implemented,
    test_unknown_units_raise,
    test_missing_values_raise,
    test_rescale_applied_by_simpleitk,
    test_ct_conversion_is_lossless_dateless_and_carries_no_identity,
    test_pet_conversion_is_the_verified_scaling_written_under_a_dateless_name,
    test_patient_metadata_is_derived_only,
    test_segmentation_call_requires_the_pinned_version,
    test_series_folders_are_found_by_modality_or_refused,
    test_convert_driver_on_a_synthetic_cohort,
    test_stage_2_finds_the_output_of_the_front_end,
    # erosion
    test_erosion_cube_table,
    test_erosion_tau_one_leaves_mask_untouched,
    test_erosion_threshold_is_inclusive,
    test_erosion_border_value,
    test_erosion_bounding_box_is_exact,
    test_grid_search_selection_matches_pipeline,
    test_grid_search_folds_are_the_frozen_ones,
    test_grid_selection_reproduced_from_shipped_tables,
    test_grid_search_on_a_synthetic_cohort,
    test_grid_search_selection_of_the_best_alpha,
    test_grid_search_selection_metric,
    test_grid_table_marks_the_steps_of_the_rule,
    test_grid_tables_carry_only_the_columns_of_their_reference,
    test_grid_search_aorta_follows_the_pipeline,
    test_grid_search_organ_sections,
    test_erosion_of_empty_mask,
    # phantom V -- Hounsfield de-masking, tau reference, order
    test_phantom_V_hu_demasking,
    test_phantom_V_tau_reference,
    test_phantom_V_focus_order,
    test_phantom_V_constant_field_metrics,
    # phantom C -- connected components, aorta anatomy
    test_phantom_C_largest_component_before_erosion,
    test_phantom_C_single_component_unchanged,
    test_aorta_component_selection_is_on_the_heart_map,
    test_heart_crop_slice_convention,
    test_ventral_correction_uses_left_atrium,
    # phantom P -- end to end
    test_phantom_P_end_to_end,
    test_phantom_P_detects_linear_interpolation,
    test_phantom_P_detects_grid_offset,
    test_phantom_P_asymmetric_axes,
    # metrics
    test_metric_conventions,
    test_maximum_is_not_clipped,
    test_metrics_of_empty_mask,
    test_metrics_reject_mismatched_shapes,
    test_metrics_are_computed_in_float64,
    # agreement statistics -- the pingouin replacement
    test_icc_matches_reference_values,
    test_icc_edge_cases,
    test_concordance_and_repeatability,
    test_bootstrap_is_seeded,
    # configuration and data hygiene
    test_config_integrity,
    test_no_pingouin_in_released_code,
    test_signature_defaults_agree_with_table_1,
    test_no_silent_exception_handling_in_released_code,
    test_grid_search_has_only_one_mask_variant,
    test_no_trace_of_the_outlier_filter_in_released_files,
    test_readme_has_one_source,
    # stage 3: the reader measurements as an input
    test_reference_is_never_written_into_pipeline_output,
    test_reference_plausibility_checks_catch_the_known_error,
    # stage 4: the aggregation
    test_anderson_darling_reproduces_known_values,
    test_paired_test_selection_follows_normality,
    test_aggregation_keeps_its_conventions,
    test_spread_convention_is_the_sample_sd,
    test_aggregation_bootstraps_are_seeded,
    test_holm_adjustment_on_a_known_example,
    test_estimator_comparison_table_on_a_synthetic_cohort,
    test_production_path_has_no_mode,
    # stage 5: the difference report
    # stage 6: the figures from the shipped tables
    # the code does what the manuscript describes
    test_reader_values_come_only_from_the_reference_table,
    test_pipeline_median_is_paired_with_the_reader_mean,
    test_component_selection_only_on_the_heart_map,
    test_parameters_reach_the_pipeline_from_the_parameter_file,
    test_resampling_kernel_comes_from_the_parameter_file,
    test_no_undescribed_step_in_the_pipeline,
    test_bland_altman_difference_and_limits,
]


def main():
    print(f"pydicom {pydicom.__version__} | SimpleITK {sitk.Version_VersionString()} | numpy {np.__version__}")
    print("=" * 70)
    failures = skipped = pending = 0
    skipped_tests = []
    for test in TESTS:
        try:
            detail = test()
        except Exception:
            failures += 1
            print(f"FAIL  {test.__name__}")
            traceback.print_exc()
        else:
            # A test that hands back SKIPPED or PENDING did not check what its
            # name says. Both are counted apart from the passes, so that "all
            # tests passed" cannot hide them.
            status = "ok"
            if isinstance(detail, str) and detail.startswith("SKIPPED"):
                skipped += 1
                skipped_tests.append((test.__name__, detail))
                status = "SKIP"
            elif isinstance(detail, str) and detail.startswith("PENDING"):
                pending += 1
                status = "PEND"
            print(f"{status:<6}{test.__name__}")
            if CONFIG["verbose"] and detail:
                print(f"      {detail}")
    print("=" * 70)
    passed = len(TESTS) - failures - skipped - pending
    print(f"{passed} of {len(TESTS)} tests passed, {failures} failed, "
          f"{skipped} skipped, {pending} pending")
    if skipped_tests:
        print("Skipped tests and their reasons:")
        for name, reason in skipped_tests:
            print(f"  {name}: {reason[len('SKIPPED: '):] if reason.startswith('SKIPPED: ') else reason}")
    if failures:
        return 1
    if skipped and not CONFIG["allow_skips"]:
        print("A skipped test is not allowed here (CONFIG['allow_skips'] is False): the run fails.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
