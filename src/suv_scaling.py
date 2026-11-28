"""SUV(bw) scaling for PET DICOM series.

The SUV scaling of the PET/CT post-processing pipeline.

Scope
-----
Only ``Units == "BQML"`` is implemented and tested. ``CNTS`` and ``GML``
raise :class:`UnsupportedUnitsError`; see README, section "Limitations".

Two properties are covered by ``run_tests.py``:

1. The injection time stamp is read from (0018,1078) Radiopharmaceutical
   Start DateTime, which carries a full date. Combining the *series* date
   with the time-only element (0018,1072) would give a wrong decay correction
   when injection and acquisition fall on different sides of midnight.
2. Rescale Slope (0028,1053) and Rescale Intercept (0028,1052) are *not*
   applied here. SimpleITK's ``ImageSeriesReader`` already applies them when
   the series is read; applying them a second time would double-correct the
   image. See ``test_rescale_applied_by_simpleitk`` in ``run_tests.py``.

Missing or implausible header values raise. They are never silently replaced
by defaults.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

import SimpleITK as sitk
import pydicom

__all__ = [
    "UnsupportedUnitsError",
    "SuvScaling",
    "suv_bw_scaling",
    "suv_bw_scale_factor",
    "read_pet_series_as_suv",
]

# Radiopharmaceutical Information Sequence and its items.
_TAG_RADIOPHARM_SEQ = (0x0054, 0x0016)
_TAG_TOTAL_DOSE = (0x0018, 0x1074)
_TAG_HALF_LIFE = (0x0018, 0x1075)
_TAG_START_TIME = (0x0018, 0x1072)
_TAG_START_DATETIME = (0x0018, 0x1078)

# Sanity bound for the uptake time. FDG protocols use 60 to 90 minutes; a
# value beyond this bound means the time stamps were misread, not that the
# patient waited that long.
_MAX_UPTAKE_SECONDS = 6 * 3600


class UnsupportedUnitsError(NotImplementedError):
    """Raised for PET series whose Units this module does not implement."""


@dataclass(frozen=True)
class SuvScaling:
    """Result of the scale factor computation, including its provenance."""

    factor: float
    uptake_seconds: float
    decay_fraction: float
    injection_time_source: str  # "0018,1078" or "SeriesDate+0018,1072"


def _parse_dicom_datetime(date_text: str, time_text: str) -> _dt.datetime:
    date_text = str(date_text).strip()
    time_text = str(time_text).strip()
    if len(date_text) != 8:
        raise ValueError(f"DICOM date '{date_text}' is not YYYYMMDD")
    seconds_fraction = 0.0
    if "." in time_text:
        time_text, fraction = time_text.split(".", 1)
        seconds_fraction = float("0." + fraction) if fraction else 0.0
    time_text = time_text.ljust(6, "0")[:6]
    stamp = _dt.datetime.strptime(date_text + time_text, "%Y%m%d%H%M%S")
    return stamp + _dt.timedelta(seconds=seconds_fraction)


def _parse_dicom_datetime_combined(text: str) -> _dt.datetime:
    text = str(text).strip()
    if len(text) < 14:
        raise ValueError(f"DICOM datetime '{text}' is shorter than YYYYMMDDHHMMSS")
    return _parse_dicom_datetime(text[:8], text[8:])


def _required(dataset, tag, name: str):
    if tag not in dataset:
        raise ValueError(f"{name} {tag} is missing")
    value = dataset[tag].value
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{name} {tag} is empty")
    return value


def suv_bw_scaling(dcm: pydicom.Dataset) -> SuvScaling:
    """Compute the SUV(bw) scale factor from one slice of a PET series.

    The factor converts activity concentration in Bq/mL to SUV(bw) in g/mL:

        SUV = pixel_value_in_Bq_per_mL * factor
        factor = weight_in_grams / (decay_fraction * injected_dose_in_Bq)

    where ``decay_fraction = 2 ** (-uptake_time / half_life)`` is the share of
    the injected activity still present at acquisition time.
    """
    units = str(getattr(dcm, "Units", "")).strip().upper()
    if units in ("CNTS", "GML"):
        raise UnsupportedUnitsError(
            f"Units '{units}' is not implemented. This release covers BQML only; "
            "see README, section 'Limitations'."
        )
    if units != "BQML":
        raise ValueError(
            f"Unknown PET Units '{units}' -- none of BQML, CNTS, GML found"
        )

    weight_kg = float(_required(dcm, (0x0010, 0x1030), "Patient's Weight"))
    if weight_kg <= 0:
        raise ValueError(f"Patient's Weight is {weight_kg} kg")

    sequence = _required(dcm, _TAG_RADIOPHARM_SEQ, "Radiopharmaceutical Information Sequence")
    if len(sequence) == 0:
        raise ValueError("Radiopharmaceutical Information Sequence is empty")
    item = sequence[0]

    total_dose_bq = float(_required(item, _TAG_TOTAL_DOSE, "Radionuclide Total Dose"))
    if total_dose_bq <= 0:
        raise ValueError(f"Radionuclide Total Dose is {total_dose_bq} Bq")

    half_life_s = float(_required(item, _TAG_HALF_LIFE, "Radionuclide Half Life"))
    if half_life_s <= 0:
        raise ValueError(f"Radionuclide Half Life is {half_life_s} s")

    series_date = _required(dcm, (0x0008, 0x0021), "Series Date")
    series_time = _required(dcm, (0x0008, 0x0031), "Series Time")
    series_dt = _parse_dicom_datetime(series_date, series_time)

    if _TAG_START_DATETIME in item and str(item[_TAG_START_DATETIME].value or "").strip():
        injection_dt = _parse_dicom_datetime_combined(item[_TAG_START_DATETIME].value)
        source = "0018,1078"
    else:
        start_time = _required(item, _TAG_START_TIME, "Radiopharmaceutical Start Time")
        injection_dt = _parse_dicom_datetime(series_date, start_time)
        source = "SeriesDate+0018,1072"

    uptake_s = (series_dt - injection_dt).total_seconds()
    if uptake_s < 0:
        raise ValueError(
            f"Negative uptake time ({uptake_s:.1f} s) from source {source}: the "
            "injection time stamp lies after acquisition."
        )
    if uptake_s > _MAX_UPTAKE_SECONDS:
        raise ValueError(
            f"Implausible uptake time ({uptake_s / 3600.0:.2f} h) from source {source}."
        )

    decay_fraction = 2.0 ** (-uptake_s / half_life_s)
    factor = (weight_kg * 1000.0) / (decay_fraction * total_dose_bq)
    return SuvScaling(
        factor=factor,
        uptake_seconds=uptake_s,
        decay_fraction=decay_fraction,
        injection_time_source=source,
    )


def suv_bw_scale_factor(dcm: pydicom.Dataset) -> float:
    """Convenience wrapper returning only the scale factor."""
    return suv_bw_scaling(dcm).factor


def read_pet_series_as_suv(series_dir: str):
    """Read a PET DICOM series and return it as a SUV(bw) image (float32).

    Rescale Slope and Intercept are applied by ``ImageSeriesReader`` and must
    not be applied again here.
    """
    reader = sitk.ImageSeriesReader()
    file_names = reader.GetGDCMSeriesFileNames(series_dir)
    if not file_names:
        raise ValueError(f"No DICOM series found in {series_dir}")
    reader.SetFileNames(file_names)
    image = sitk.Cast(reader.Execute(), sitk.sitkFloat32)

    header = pydicom.dcmread(file_names[0], stop_before_pixels=True)
    scaling = suv_bw_scaling(header)
    return sitk.Multiply(image, scaling.factor), scaling
