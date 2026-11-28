"""Post-processing of TotalSegmentator masks and PET statistics extraction.

The module is pure: it takes arrays, it returns arrays and numbers. It reads no file, writes no file and
contains no path.

The three conventions that the manuscript leaves open are written down in
``config/final_parameters.yaml``.
They are locked in by the phantom tests V1/V1', V2/V2' and V-focus in
``run_tests.py``:

C1  Hounsfield de-masking is *not* strict. A voxel is kept when its CT value
    is strictly below the threshold, so a voxel at exactly 800 HU is
    **removed**: ``mask & (ct < hu_cutoff)``.

C2  The reference volume V0 of the relative erosion is the mask **after**
    Hounsfield de-masking, not the raw TotalSegmentator mask: the mask is
    de-masked first and the result is passed to ``relative_erosion``.

C3  The order of operations for the vertebral body is de-masking, then
    erosion.

Two further conventions that behave the same way but are equally undocumented:

C4  The erosion stop rule is a one-step look-ahead and accepts a step while
    ``V_next / V_0 >= tau``, so a ratio exactly on the threshold is accepted.

C5  ``scipy.ndimage.binary_erosion`` is used with its default
    ``border_value=0``: everything outside the array counts as background and
    a mask touching the image edge is eroded from there as well.

The aorta is measured on the mask after the ventral correction, the mask that is
also saved.
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import scipy.stats
from scipy.ndimage import binary_erosion, binary_fill_holes, label

__all__ = [
    "HEART_LABELS",
    "LABEL_AORTA",
    "LABEL_LEFT_ATRIUM",
    "LABEL_LIVER",
    "LABEL_VERTEBRA_L3",
    "apply_hu_demasking",
    "calculate_statistics",
    "crop_mask_to_heart_height",
    "extract_organ_mask",
    "extract_pet_statistics",
    "keep_largest_component",
    "postprocess_aorta",
    "postprocess_l3",
    "postprocess_liver",
    "relative_erosion",
    "remove_ventral_part_using_left_atrium",
]

# TotalSegmentator 1.5.6, task "total". See Resources/TotalSegmentator/
# Label_Region_Table.xlsx.
LABEL_LIVER = 5
LABEL_AORTA = 7
LABEL_VERTEBRA_L3 = 20
LABEL_LEFT_ATRIUM = 45
HEART_LABELS: Tuple[int, ...] = (44, 45, 46, 47, 48)


# ============================================================
# GENERIC MASK OPERATIONS
# ============================================================


def extract_organ_mask(segmentation: np.ndarray, label_value: int) -> np.ndarray:
    """Binary mask of one TotalSegmentator label."""
    return segmentation == label_value


def apply_hu_demasking(
    mask: np.ndarray,
    ct: np.ndarray,
    hu_cutoff: Optional[float],
) -> np.ndarray:
    """Remove voxels whose CT value reaches the threshold.

    Convention C1: the comparison is ``ct < hu_cutoff``, so a voxel at exactly
    ``hu_cutoff`` Hounsfield units is **removed**. ``hu_cutoff=None`` disables
    de-masking and returns the mask unchanged.
    """
    if hu_cutoff is None:
        return mask
    return mask & (ct < hu_cutoff)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component of a binary mask.

    A mask with zero or one component is returned unchanged.
    """
    labeled, num = label(mask)
    if num <= 1:
        return mask
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return labeled == int(np.argmax(sizes))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill internal holes of a binary mask.

    Not part of the pipeline for any of the three organs. Kept because the
    manuscript mentions hole filling and the phantom tests compare against it.
    """
    return binary_fill_holes(mask).astype(bool)


def _bounding_box_slices(mask: np.ndarray, pad: int) -> Tuple[slice, ...]:
    coords = np.argwhere(mask)
    lo = np.maximum(coords.min(axis=0) - pad, 0)
    hi = np.minimum(coords.max(axis=0) + 1 + pad, np.array(mask.shape))
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def relative_erosion(
    mask: np.ndarray,
    target_fraction: float,
    kernel_size: int = 3,
) -> Tuple[np.ndarray, float, int]:
    """Erode until the next step would fall below ``target_fraction`` of V0.

    Returns the eroded mask, the achieved volume fraction and the number of
    accepted erosion steps.

    Convention C4: one-step look-ahead, a step is accepted while
    ``V_next / V_0 >= target_fraction``. Convention C5: ``border_value=0``.

    The mask is cropped to its bounding box plus one voxel of zero padding
    before the erosion loop. That is not an approximation: an all-zero border
    reproduces ``border_value=0`` exactly, and the erosion only ever shrinks
    the mask, so it can never reach the crop boundary again.
    ``test_erosion_bounding_box_is_exact`` compares against the uncropped
    implementation.
    """
    kernel = np.ones((kernel_size,) * mask.ndim, dtype=bool)
    original = float(mask.sum())
    if original == 0:
        return mask, 0.0, 0

    box = _bounding_box_slices(mask, pad=1)
    current = np.zeros_like(mask[box], dtype=bool)
    current[...] = mask[box]
    iterations = 0

    while True:
        next_mask = binary_erosion(current, kernel)
        next_volume = float(next_mask.sum())
        next_fraction = next_volume / original
        current_fraction = float(current.sum()) / original
        if next_volume == 0 or next_fraction < target_fraction:
            out = np.zeros_like(mask, dtype=bool)
            out[box] = current
            return out, current_fraction, iterations
        current = next_mask
        iterations += 1


def relative_erosion_uncropped(
    mask: np.ndarray,
    target_fraction: float,
    kernel_size: int = 3,
) -> Tuple[np.ndarray, float, int]:
    """The erosion loop on the full grid, without the bounding box.

    Only used by ``run_tests.py`` to show that the cropped implementation is
    identical. Not used in production because it is orders of magnitude slower
    on a full body CT grid.
    """
    kernel = np.ones((kernel_size,) * mask.ndim, dtype=bool)
    original = float(mask.sum())
    if original == 0:
        return mask, 0.0, 0
    current = mask.copy()
    iterations = 0
    while True:
        next_mask = binary_erosion(current, kernel)
        next_volume = float(next_mask.sum())
        next_fraction = next_volume / original
        current_fraction = float(current.sum()) / original
        if next_volume == 0 or next_fraction < target_fraction:
            return current, current_fraction, iterations
        current = next_mask
        iterations += 1


# ============================================================
# METRICS
# ============================================================


def calculate_statistics(pet_values: np.ndarray, voxel_volume: float) -> Dict[str, object]:
    """Statistics of the PET values inside a mask.

    ``numpy`` uses the population standard deviation (``ddof=0``) and the
    linearly interpolated median.

    An empty mask returns ``NaN`` for every value and ``count_voxels = 0``
    instead of raising: a single empty L3 mask must not abort a cohort run.
    The caller decides what to do with it.
    """
    values = np.asarray(pet_values, dtype=np.float64).ravel()
    if values.size == 0:
        nan = float("nan")
        return {
            "region": None,
            "mean": nan,
            "median": nan,
            "std": nan,
            "relative_std": nan,
            "skewness": nan,
            "kurtosis": nan,
            "5to95th_percentile": np.array([nan, nan]),
            "25to75th_percentile": np.array([nan, nan]),
            "min": nan,
            "max": nan,
            "percentile_99_5": nan,
            "sum": 0.0,
            "count_voxels": 0,
            "volume_ml": 0.0,
        }

    mean = float(np.mean(values))
    # ddof = 0 on purpose, also in the pipeline: a spread over the voxels of one
    # mask, not over patients, and the value class A is held against. The unified
    # ddof = 1 applies to the reported SDs over patients only
    # (aggregation.SPREAD_DDOF).
    std = float(np.std(values))
    with warnings.catch_warnings():
        # A constant or near-constant mask (a phantom, or a very small L3
        # mask) makes the moment calculation lose precision. The warning is
        # correct and irrelevant: skewness and kurtosis are carried along for
        # completeness, no reported number depends on them.
        warnings.simplefilter("ignore", RuntimeWarning)
        skewness = float(scipy.stats.skew(values))
        kurtosis = float(scipy.stats.kurtosis(values))
    return {
        "region": None,
        "mean": mean,
        "median": float(np.median(values)),
        "std": std,
        "relative_std": std / mean if mean != 0 else float("nan"),
        "skewness": skewness,
        "kurtosis": kurtosis,
        "5to95th_percentile": np.percentile(values, [5, 95]),
        "25to75th_percentile": np.percentile(values, [25, 75]),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        # The 99.5th percentile, a separate field next to the maximum.
        "percentile_99_5": float(np.percentile(values, 99.5)),
        "sum": float(np.sum(values)),
        "count_voxels": int(values.size),
        "volume_ml": voxel_volume * int(values.size) / 1000.0,
    }


def extract_pet_statistics(
    mask: np.ndarray,
    pet_image: np.ndarray,
    voxel_volume: float,
) -> Tuple[Dict[str, object], np.ndarray]:
    """PET values inside ``mask`` and their statistics."""
    if mask.shape != pet_image.shape:
        raise ValueError(
            f"mask shape {mask.shape} and PET shape {pet_image.shape} differ; "
            "the PET image must have been resampled onto the segmentation grid"
        )
    coords = np.where(mask)
    if coords[0].size == 0:
        values = np.array([], dtype=np.float64)
    else:
        values = np.asarray(pet_image[coords], dtype=np.float64)
    return calculate_statistics(values, voxel_volume), values


# ============================================================
# AORTA-SPECIFIC ANATOMICAL STEPS
# ============================================================


def crop_mask_to_heart_height(
    organ_mask: np.ndarray,
    full_segmentation: np.ndarray,
    heart_labels: Sequence[int] = HEART_LABELS,
) -> np.ndarray:
    """Crop a mask in z to the extent of the heart.

    The component selection described in section 2.5 of the manuscript is
    applied to the **heart map**, not to the aorta. TotalSegmentator occasionally labels single
    voxels far outside the heart; without this step the aorta would be cropped
    to a much too long z range.

    Note the asymmetric slice convention:
    the lowest heart slice ``min_z`` is included, the highest ``max_z`` is
    excluded. A mask without any heart voxel is returned unchanged.
    """
    heart_mask = np.isin(full_segmentation, list(heart_labels))
    heart_mask = keep_largest_component(heart_mask)

    coords = np.argwhere(heart_mask)
    if coords.size == 0:
        return organ_mask

    min_z = int(coords[:, 2].min())
    max_z = int(coords[:, 2].max())

    cropped = organ_mask.copy()
    cropped[:, :, :min_z] = 0
    cropped[:, :, max_z:] = 0
    return cropped


def remove_ventral_part_using_left_atrium(
    organ_mask: np.ndarray,
    full_segmentation: np.ndarray,
    left_atrium_label: int = LABEL_LEFT_ATRIUM,
) -> np.ndarray:
    """Discard everything ventral of the mean y position of the left atrium.

    A segmentation without a left atrium returns the mask unchanged.
    """
    coords = np.argwhere(full_segmentation == left_atrium_label)
    if coords.size == 0:
        return organ_mask
    mean_y = int(coords[:, 1].mean())
    cleaned = organ_mask.copy()
    cleaned[:, :mean_y, :] = 0
    return cleaned


# ============================================================
# ORGAN HANDLERS
# ============================================================


def postprocess_liver(
    segmentation: np.ndarray,
    pet_image: np.ndarray,
    voxel_volume: float,
    target_fraction: float,
) -> Tuple[Dict[str, object], np.ndarray, int]:
    """Liver: relative erosion only. Returns statistics, mask, erosion steps."""
    mask = extract_organ_mask(segmentation, LABEL_LIVER)
    eroded, _, iterations = relative_erosion(mask, target_fraction, kernel_size=3)
    statistics, _ = extract_pet_statistics(eroded, pet_image, voxel_volume)
    return statistics, eroded, iterations


def postprocess_l3(
    segmentation: np.ndarray,
    pet_image: np.ndarray,
    ct_image: np.ndarray,
    voxel_volume: float,
    target_fraction: float,
    hu_cutoff: Optional[float],
) -> Tuple[Dict[str, object], np.ndarray, int]:
    """Third lumbar vertebra: Hounsfield de-masking, then relative erosion.

    Conventions C1, C2 and C3 apply: ``ct < hu_cutoff`` is kept, V0 is the
    de-masked mask, and de-masking comes first.
    """
    if ct_image.shape != segmentation.shape:
        raise ValueError(
            f"CT shape {ct_image.shape} and segmentation shape {segmentation.shape} differ"
        )
    mask = extract_organ_mask(segmentation, LABEL_VERTEBRA_L3)
    mask = apply_hu_demasking(mask, ct_image, hu_cutoff)
    eroded, _, iterations = relative_erosion(mask, target_fraction, kernel_size=3)
    statistics, _ = extract_pet_statistics(eroded, pet_image, voxel_volume)
    return statistics, eroded, iterations


def postprocess_aorta(
    segmentation: np.ndarray,
    pet_image: np.ndarray,
    voxel_volume: float,
    target_fraction: float,
    ventral_correction: bool = True,
) -> Tuple[Dict[str, object], np.ndarray, int]:
    """Aorta: crop to heart height, relative erosion, ventral correction.

    The statistics are taken from the mask that is also returned and saved, that is
    after the ventral correction: the volume of interest described in the manuscript.
    ``ventral_correction=False`` skips step 3.
    """
    raw_mask = extract_organ_mask(segmentation, LABEL_AORTA)
    heart_cropped = crop_mask_to_heart_height(raw_mask, segmentation)
    eroded, _, iterations = relative_erosion(heart_cropped, target_fraction, kernel_size=3)

    if ventral_correction:
        final_mask = remove_ventral_part_using_left_atrium(eroded, segmentation)
    else:
        final_mask = eroded

    statistics, _ = extract_pet_statistics(final_mask, pet_image, voxel_volume)
    return statistics, final_mask, iterations
