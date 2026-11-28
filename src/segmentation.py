"""The call of TotalSegmentator, with a runtime check of its version.

The masks of this study were made with TotalSegmentator 1.5.6, and the number is in
``config/final_parameters.yaml`` (``segmentation.version``). It is pinned exactly and
checked before every run, because a different version changes two things at once: the
masks, and with them every number downstream, and, from version 2 on, the licence
situation, since the heart chambers that the aorta post-processing needs move into a
licensed task.

The check compares the installed distribution with the pinned number and refuses to
go on if they differ or if TotalSegmentator is not installed at all. It runs before
anything of TotalSegmentator, and of ``torch``, is imported.

The frozen segmentations (``output.nii`` of each case) remain the input of everything
downstream. Running this module again makes masks with the installed version on the
installed hardware; that they equal the frozen ones is not claimed here.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
from typing import Callable, Optional

__all__ = [
    "SegmentationError",
    "SegmentationVersionError",
    "installed_version",
    "pinned_version",
    "require_pinned_version",
    "run_totalsegmentator",
]


class SegmentationError(Exception):
    """A segmentation that did not produce what it should, for a reason the caller can name."""


class SegmentationVersionError(SegmentationError):
    """The installed TotalSegmentator is not the pinned version, or is not installed."""


def pinned_version(parameter_file: str) -> str:
    """``segmentation.version`` from the parameter file, as text of the form 1.5.6."""
    import yaml

    with open(parameter_file, "r", encoding="utf-8") as handle:
        parameters = yaml.safe_load(handle)
    version = str(parameters["segmentation"]["version"]).strip()
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise SegmentationVersionError(f"segmentation.version '{version}' is not of the form 1.5.6 (quote it in the YAML)")
    return version


def installed_version() -> Optional[str]:
    """The version of the installed TotalSegmentator distribution, or None if there is none."""
    try:
        return importlib.metadata.version("TotalSegmentator")
    except importlib.metadata.PackageNotFoundError:
        return None


def require_pinned_version(expected: str, installed: Optional[str]) -> None:
    """Raise ``SegmentationVersionError`` unless ``installed`` is exactly ``expected``."""
    if installed is None:
        raise SegmentationVersionError(
            f"TotalSegmentator is not installed; the segmentations of this study need version {expected} "
            f"(pip install TotalSegmentator=={expected}, see the Dockerfile)"
        )
    if installed != expected:
        raise SegmentationVersionError(
            f"TotalSegmentator {installed} is installed, the pinned version is {expected}. Another version "
            "changes the masks and with them every number downstream; from version 2 on the heart chambers "
            "also move into a licensed task. Install the pinned version, do not change the pin."
        )


def _call_totalsegmentator(input_path: str, output_path: str, preview: bool) -> None:
    """The call of TotalSegmentator: one multilabel file, task ``total`` (the default)."""
    from totalsegmentator.python_api import totalsegmentator

    totalsegmentator(input_path, output_path, ml=True, preview=preview)


def run_totalsegmentator(
    ct_path: str,
    results_dir: str,
    expected_version: str,
    version_lookup: Callable[[], Optional[str]] = installed_version,
    runner: Optional[Callable[[str, str, bool], None]] = None,
    preview: bool = True,
) -> str:
    """Segment a CT NIfTI and return the path of ``output.nii`` in ``results_dir``.

    The version is checked first; nothing of TotalSegmentator is imported or run if it is not
    the pinned one. With ``ml=True`` and an output path without a suffix, TotalSegmentator
    writes one multilabel file, ``output.nii``, and the preview ``preview_total.png`` into that
    folder (the layout of the frozen results). If the file is not there afterwards the run
    raises. ``runner`` and ``version_lookup`` are for the tests; the defaults are the real call
    and the installed distribution.
    """
    if not os.path.isfile(ct_path):
        raise SegmentationError(f"CT image not found: {ct_path}")
    require_pinned_version(expected_version, version_lookup())

    os.makedirs(results_dir, exist_ok=True)
    output_stem = os.path.join(results_dir, "output")
    (runner or _call_totalsegmentator)(ct_path, output_stem, preview)

    result = output_stem + ".nii"
    if not os.path.isfile(result):
        raise SegmentationError(f"TotalSegmentator returned without writing {result}")
    return result
