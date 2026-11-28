"""DICOM series to NIfTI: the front of the chain.

Everything downstream of this module -- segmentation, post-processing,
extraction -- reads NIfTI images. This module makes them from the DICOM series,
using only building blocks that are already verified elsewhere in this
repository: ``SimpleITK``'s ``ImageSeriesReader`` to read a series, as in
``suv_scaling.read_pet_series_as_suv``, and ``SimpleITK.WriteImage`` with
``imageIO="NiftiImageIO"`` to write it, as in ``extraction``. Nothing is
computed on the CT: the voxels are written as they were read. The PET side is
``suv_scaling.read_pet_series_as_suv`` itself, not a second implementation of
it; what this module adds there is only the file name and the write.

The name of a written file is ``<pseudonym>_<modality>.nii.gz`` and nothing
else. The frozen conversions carried the acquisition date in the name; that is
gone.

The DICOM header of the first slice is open during the conversion anyway (the SUV
scaling reads it too), and four values are read from it on the way: the height, the
sex and the scanner model of the patient, and the age in whole years. The age is
computed in memory from the birth date and the acquisition date; neither date, nor
anything else that identifies a person, an institution, a visit or a study, leaves
this module. What is returned and what a driver may write is a
:class:`PatientMetadata` with exactly those four derived fields, and, for a value that
is in the header but not usable, a note that says so and repeats no value. A value that
is unusable never stops a conversion of the images: it is None, and the note is logged.
"""

from __future__ import annotations

import datetime as _dt
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pydicom
import SimpleITK as sitk

from suv_scaling import SuvScaling, read_pet_series_as_suv

__all__ = [
    "ConversionError",
    "ConvertedSeries",
    "PatientMetadata",
    "convert_ct_series",
    "convert_pet_series",
    "find_series_folders",
    "nifti_name",
    "patient_age_years",
    "read_patient_metadata",
    "series_file_names",
]

_PSEUDONYM = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")
_MODALITIES = ("CT", "PT")


class ConversionError(Exception):
    """A series that cannot be converted, for a reason the caller can name."""


@dataclass(frozen=True)
class PatientMetadata:
    """The four values that travel with a series, all derived: nothing here identifies anyone.

    ``height_m`` is the patient's size in metres as recorded, ``sex`` is ``M``, ``F`` or ``O``,
    ``scanner_model`` the model name of the scanner, ``age_years`` the age in whole years at
    acquisition. A value that is not in the header is ``None``; so is one that is there but
    unusable, and ``read_patient_metadata`` then returns a note.
    """

    height_m: Optional[float]
    sex: Optional[str]
    scanner_model: Optional[str]
    age_years: Optional[int]


@dataclass(frozen=True)
class ConvertedSeries:
    """What a conversion returns: where the NIfTI file is, its modality, and the derived values.

    ``suv_scaling`` is the scale factor of a PET series with its provenance; a CT has none.
    ``notes`` names each value of the header that was there and unusable (and is None above).
    """

    path: str
    modality: str
    metadata: PatientMetadata
    suv_scaling: Optional[SuvScaling] = None
    notes: Tuple[str, ...] = ()


def nifti_name(pseudonym: str, modality: str) -> str:
    """The file name ``<pseudonym>_<modality>.nii.gz``.

    The pseudonym is a study pseudonym: letters, digits and hyphens. A run of eight or
    more digits is refused, because that is what a date looks like, and a file name
    must not carry one.
    """
    if not _PSEUDONYM.fullmatch(pseudonym):
        raise ConversionError("the pseudonym may only hold letters, digits and hyphens")
    if re.search(r"\d{8}", pseudonym):
        raise ConversionError("the pseudonym holds a run of eight digits, which is what a date looks like")
    if modality not in _MODALITIES:
        raise ConversionError(f"modality '{modality}' is none of {', '.join(_MODALITIES)}")
    return f"{pseudonym}_{modality}.nii.gz"


def series_file_names(series_dir: str) -> List[str]:
    """The file names of the one DICOM series in a folder, in slice order.

    ``ImageSeriesReader.GetGDCMSeriesFileNames`` on its own returns the first series it
    finds and says nothing about the others. A folder that holds more than one series, or
    none, is refused here instead.
    """
    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(series_dir)
    if len(series_ids) != 1:
        raise ConversionError(f"{len(series_ids)} DICOM series in {series_dir}, expected exactly one")
    return list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(series_dir))


def _modality(dcm: pydicom.Dataset, expected: str) -> str:
    value = str(getattr(dcm, "Modality", "")).strip()
    if value != expected:
        raise ConversionError(f"the series has modality '{value}', expected '{expected}'")
    return value


def _folder_modality(folder: str) -> Optional[str]:
    """The modality of the first file in ``folder`` that is DICOM; None if none is (a text file next to the slices is skipped)."""
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        try:
            header = pydicom.dcmread(path, stop_before_pixels=True)
        except pydicom.errors.InvalidDicomError:
            continue
        return str(getattr(header, "Modality", "")).strip() or None
    return None


def find_series_folders(visit_dir: str) -> Dict[str, str]:
    """The one CT and the one PT series folder of a visit, by the modality in their headers.

    A visit with none or with more than one folder of a modality is refused: which of several series
    is the one to convert is a decision, and it is not made here silently.
    """
    found: Dict[str, List[str]] = {modality: [] for modality in _MODALITIES}
    for name in sorted(os.listdir(visit_dir)):
        folder = os.path.join(visit_dir, name)
        if os.path.isdir(folder):
            modality = _folder_modality(folder)
            if modality in found:
                found[modality].append(folder)
    for modality, folders in found.items():
        if len(folders) != 1:
            raise ConversionError(f"{len(folders)} {modality} series folders in {visit_dir}, expected exactly one")
    return {modality: folders[0] for modality, folders in found.items()}


def _as_date(value, what: str) -> _dt.date:
    """A DICOM date (YYYYMMDD, or a date object if pydicom converted it). The message never holds the value."""
    if isinstance(value, _dt.datetime):
        return value.date()
    if isinstance(value, _dt.date):
        return value
    try:
        return _dt.datetime.strptime(str(value).strip(), "%Y%m%d").date()
    except ValueError:
        raise ValueError(f"the {what} is not a DICOM date (YYYYMMDD)") from None


def patient_age_years(birth_date, acquisition_date) -> int:
    """Age in completed years on the acquisition date, from the two dates, in memory.

    A birthday that falls on the acquisition date counts as reached. An age outside 0 to 120 years
    means one of the two dates is wrong and raises; the message does not repeat either date.
    """
    born = _as_date(birth_date, "birth date")
    taken = _as_date(acquisition_date, "acquisition date")
    years = taken.year - born.year - ((taken.month, taken.day) < (born.month, born.day))
    if not 0 <= years <= 120:
        raise ValueError("the age from birth date and acquisition date lies outside 0 to 120 years")
    return years


def _text(dcm: pydicom.Dataset, keyword: str) -> Optional[str]:
    if keyword not in dcm:
        return None
    value = str(getattr(dcm, keyword)).strip()
    return value or None


def read_patient_metadata(dcm: pydicom.Dataset) -> Tuple[PatientMetadata, Tuple[str, ...]]:
    """The four derived values from an open DICOM header, and notes; nothing else of the header is kept.

    The acquisition date for the age is (0008,0022) Acquisition Date, or, if that is absent,
    (0008,0020) Study Date. A value that is absent is None. A value that is there but unusable is
    None as well, and a note says which and why, without repeating any value: a size outside
    0.5 to 2.5 m (DICOM gives it in metres, so 168 is a size in centimetres), a sex that is none
    of M, F, O, an age that cannot be derived (the birth date is not a date, lies after the
    acquisition, or gives more than 120 years).
    """
    notes: List[str] = []

    height = None
    size = _text(dcm, "PatientSize")
    if size is not None:
        try:
            height = float(size)
            if not 0.5 <= height <= 2.5:
                raise ValueError
        except ValueError:
            height = None
            notes.append("Patient's Size is unusable (not a number of metres between 0.5 and 2.5)")

    sex = _text(dcm, "PatientSex")
    if sex is not None:
        sex = sex.upper()
        if sex not in ("M", "F", "O"):
            sex = None
            notes.append("Patient's Sex is unusable (none of M, F, O)")

    age = None
    birth = _text(dcm, "PatientBirthDate")
    taken = _text(dcm, "AcquisitionDate") or _text(dcm, "StudyDate")
    if birth is not None and taken is not None:
        try:
            age = patient_age_years(birth, taken)
        except ValueError as error:
            notes.append(f"age not derivable: {error}")

    metadata = PatientMetadata(height_m=height, sex=sex, scanner_model=_text(dcm, "ManufacturerModelName"), age_years=age)
    return metadata, tuple(notes)


def convert_ct_series(series_dir: str, output_dir: str, pseudonym: str) -> ConvertedSeries:
    """Write a CT series as ``<pseudonym>_CT.nii.gz`` into ``output_dir``, voxels unchanged."""
    name = nifti_name(pseudonym, "CT")
    file_names = series_file_names(series_dir)
    header = pydicom.dcmread(file_names[0], stop_before_pixels=True)
    modality = _modality(header, "CT")
    metadata, notes = read_patient_metadata(header)

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(file_names)
    image = reader.Execute()

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, name)
    sitk.WriteImage(image, path, imageIO="NiftiImageIO")
    return ConvertedSeries(path=path, modality=modality, metadata=metadata, notes=notes)


def convert_pet_series(series_dir: str, output_dir: str, pseudonym: str) -> ConvertedSeries:
    """Write a PET series as ``<pseudonym>_PT.nii.gz`` into ``output_dir``, in SUV(bw), float32.

    The reading and the scaling are ``suv_scaling.read_pet_series_as_suv``, which is accepted
    against the frozen conversions and is not rewritten here. The image stays on the PET
    grid; it is not resampled onto the CT grid.
    """
    name = nifti_name(pseudonym, "PT")
    file_names = series_file_names(series_dir)
    header = pydicom.dcmread(file_names[0], stop_before_pixels=True)
    modality = _modality(header, "PT")
    metadata, notes = read_patient_metadata(header)

    image, scaling = read_pet_series_as_suv(series_dir)

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, name)
    sitk.WriteImage(image, path, imageIO="NiftiImageIO")
    return ConvertedSeries(path=path, modality=modality, metadata=metadata, suv_scaling=scaling, notes=notes)
