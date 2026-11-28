"""Per-case biomarker extraction from a frozen segmentation mask.

Stage 2 of the verification chain: NIfTI images plus the frozen
``output.nii`` of TotalSegmentator go in, one row per case and region comes
out. No inference runs here, so the stage is fast and, unlike the network,
bit-for-bit deterministic.

The module reads images and returns tables. It contains no path and no
configuration; ``02_extract.py`` supplies both.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from postprocessing import (
    LABEL_AORTA,
    LABEL_LIVER,
    LABEL_VERTEBRA_L3,
    extract_organ_mask,
    extract_pet_statistics,
    postprocess_aorta,
    postprocess_l3,
    postprocess_liver,
)

__all__ = [
    "DEFAULT_INTERPOLATOR",
    "INTERPOLATORS",
    "REGIONS",
    "STATISTIC_FIELDS",
    "extract_case",
    "interpolator_from_name",
    "load_volume",
    "resample_pet_to_segmentation_grid",
    "voxel_volume_from_nifti",
]

# The interpolation kernels that ``resampling.interpolator`` of config/final_parameters.yaml accepts, by name,
# with the SimpleITK interpolator each one stands for. The numbers of the article were produced with "bspline3".
INTERPOLATORS: Dict[str, str] = {
    "bspline3": "sitkBSpline",          # cubic B-spline (sitkBSpline is sitkBSpline3)
    "linear": "sitkLinear",
    "nearest": "sitkNearestNeighbor",
}
DEFAULT_INTERPOLATOR = "bspline3"

# Label number -> (region name in the output table,
#                  mask variant, label of the region the reader measured)
REGIONS: Dict[int, Tuple[str, str, int]] = {
    5:    ("liver", "original", 5),
    7:    ("aorta", "original", 7),
    20:   ("vertebrae_L3", "original", 20),
    1001: ("l3 no cortical bone", "postprocessed", 20),
    1002: ("liver_postprocessed", "postprocessed", 5),
    1003: ("aorta_postprocessed_heart_height", "postprocessed", 7),
}

# The numeric fields of the output table.
STATISTIC_FIELDS: Tuple[str, ...] = (
    "mean", "median", "std", "min", "max", "sum", "count_voxels", "volume_ml",
)


def load_volume(path: str) -> np.ndarray:
    """Load a NIfTI volume as float64 in (x, y, z) index order.

    ``nibabel.get_fdata`` returns float64 in the storage order of the file.
    Segmentation, CT and the resampled PET are read the same way, so the
    arrays line up voxel by voxel and every metric is computed in double
    precision.
    """
    import nibabel as nib

    return nib.load(path).get_fdata()


def voxel_volume_from_nifti(path: str) -> float:
    """Voxel volume in cubic millimetres, taken from the NIfTI header.

    The header stores it as float32. Only
    ``volume_ml`` depends on it; ``count_voxels`` and every SUV value do not.
    """
    import nibabel as nib

    zooms = nib.load(path).header.get_zooms()[:3]
    return float(zooms[0]) * float(zooms[1]) * float(zooms[2])


def interpolator_from_name(name: object) -> int:
    """The SimpleITK interpolator for a kernel name of ``resampling.interpolator``.

    An unknown name raises ``ValueError`` and names the allowed values; there is no fallback to a default.
    """
    if not isinstance(name, str) or name not in INTERPOLATORS:
        raise ValueError(
            f"unknown resampling.interpolator {name!r} in config/final_parameters.yaml; "
            f"allowed: {', '.join(INTERPOLATORS)}"
        )
    import SimpleITK as sitk

    return getattr(sitk, INTERPOLATORS[name])


def resample_pet_to_segmentation_grid(
    pet_path: str,
    segmentation_path: str,
    output_path: Optional[str] = None,
    interpolator: str = DEFAULT_INTERPOLATOR,
) -> np.ndarray:
    """Resample a PET volume onto the segmentation grid with the kernel ``interpolator``.

    The geometry of the segmentation image is copied exactly, the default
    interpolation is ``sitkBSpline`` (``"bspline3"``), and the result is cast to float32
    before it is written. ``interpolator`` is a name of ``INTERPOLATORS``, as
    set in ``resampling.interpolator`` of the parameter file.

    Only needed when the frozen ``rescaled_suv.nii.gz`` of a case is missing.
    In the runs of this study it is present for every case and is used as the
    frozen input, so this function does not run.
    """
    import SimpleITK as sitk

    kernel = interpolator_from_name(interpolator)
    pet_image = sitk.ReadImage(pet_path)
    segmentation_image = sitk.ReadImage(segmentation_path)

    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(segmentation_image.GetSpacing())
    resample.SetSize(segmentation_image.GetSize())
    resample.SetOutputDirection(segmentation_image.GetDirection())
    resample.SetOutputOrigin(segmentation_image.GetOrigin())
    resample.SetInterpolator(kernel)

    resampled = sitk.Cast(resample.Execute(pet_image), sitk.sitkFloat32)
    if output_path is not None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        sitk.WriteImage(resampled, output_path, imageIO="NiftiImageIO")
    return sitk.GetArrayFromImage(resampled).transpose()


def extract_case(
    segmentation: np.ndarray,
    pet_image: np.ndarray,
    ct_image: np.ndarray,
    voxel_volume: float,
    parameters: Dict[str, object],
) -> List[Dict[str, object]]:
    """All six region rows of one case.

    ``parameters`` is the ``postprocessing`` block of
    ``config/final_parameters.yaml``.
    """
    rows: List[Dict[str, object]] = []

    def add(label: int, statistics: Dict[str, object], erosion_steps: Optional[int]) -> None:
        name, variant, reference_label = REGIONS[label]
        row: Dict[str, object] = {
            "region_label": label,
            "region": name,
            "mask_variant": variant,
            "reference_label": reference_label,
            "erosion_steps": erosion_steps,
        }
        for field in STATISTIC_FIELDS:
            row[field] = statistics[field]
        # The 99.5th percentile of the mask, a separate column next to the maximum.
        row["percentile_99_5"] = statistics["percentile_99_5"]
        rows.append(row)

    # --- raw TotalSegmentator masks -------------------------------------
    for label in (LABEL_LIVER, LABEL_AORTA, LABEL_VERTEBRA_L3):
        mask = extract_organ_mask(segmentation, label)
        statistics, _ = extract_pet_statistics(mask, pet_image, voxel_volume)
        add(label, statistics, None)

    # --- post-processed masks -------------------------------------------
    l3 = parameters["l3"]
    statistics, _, steps = postprocess_l3(
        segmentation, pet_image, ct_image, voxel_volume,
        target_fraction=float(l3["tau"]),
        hu_cutoff=None if l3["hu_cutoff"] is None else float(l3["hu_cutoff"]),
    )
    add(1001, statistics, steps)

    liver = parameters["liver"]
    statistics, _, steps = postprocess_liver(
        segmentation, pet_image, voxel_volume,
        target_fraction=float(liver["tau"]),
    )
    add(1002, statistics, steps)

    aorta = parameters["aorta"]
    statistics, _, steps = postprocess_aorta(
        segmentation, pet_image, voxel_volume,
        target_fraction=float(aorta["tau"]),
        ventral_correction=bool(aorta["ventral_correction"]),
    )
    add(1003, statistics, steps)

    return rows
