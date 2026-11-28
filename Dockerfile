# syntax=docker/dockerfile:1
#
# Documentation of the environments of this study, written as a Dockerfile so that it is
# exact and can be read by a machine. NO IMAGE WAS BUILT for this release; nothing here
# has been run. Build one only on request:
#
#   docker build --target segmentation -t suv-segmentation .
#   docker build --target analysis     -t suv-analysis .
#
# There are TWO environments, and they are not the same:
#
#   segmentation   The environment in which the frozen segmentations were made:
#                  TotalSegmentator 1.5.6, torch 2.3.1+cu118, SimpleITK 2.3.1, numpy 1.26.1,
#                  pydicom 2.2.0, CUDA 11.8. It is the environment for 01b_segment.py.
#   analysis       The environment in which everything downstream of the masks was verified
#                  (run_tests.py, 01_convert.py and stages 2 to 4): SimpleITK 2.5.6, numpy 2.2.6,
#                  pydicom 3.0.2, scipy 1.15.3, pandas 2.3.3, Python 3.10.11.
#
# Two things this file does NOT say.
#   1. It does not recreate the machine that made the frozen masks. That was a Windows
#      workstation with Python 3.10.9; this file names the same package versions on Linux.
#      TotalSegmentator is deterministic only at a pinned version, and the same masks on other
#      hardware or with other drivers are not guaranteed. The frozen masks stay the input of
#      stages 2 to 4, which is why the analysis environment needs no GPU and no TotalSegmentator.
#   2. It does not pin what the packages pull in. The lists below are curated; pip resolves the
#      rest, as it did when the frozen environment was made.
#
# The conversion (01_convert.py) was verified in the analysis environment only, against the
# frozen conversions of the DICOM series; see the README, section "Front end". Build from the
# released tree: it holds no image data, and the image data are
# mounted at run time, never copied into an image.

# ---------------------------------------------------------------------------
# Environment 1: segmentation
# ---------------------------------------------------------------------------
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04 AS segmentation

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

# Python 3.10 is the interpreter of Ubuntu 22.04. xvfb and the GL libraries are for the
# preview image (preview_total.png), which draws with vtk on a virtual display.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        python3.10 python3-pip python-is-python3 \
        xvfb libgl1 libglib2.0-0 libxrender1 libxext6 libsm6 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-segmentation.txt /app/requirements-segmentation.txt
RUN python -m pip install --upgrade pip \
 && python -m pip install -r requirements-segmentation.txt

# TotalSegmentator 1.5.6 sends a usage record (a random id, a counter and the options of the
# run; no image and no patient data) to an external server after every run unless it is switched
# off in its config file. It is switched off here, because nothing of this study leaves the
# house. The weights (five parts for the task "total") are downloaded on the first run into
# /root/.totalsegmentator; mount that folder as a volume to keep them.
RUN mkdir -p /root/.totalsegmentator \
 && printf '{"totalseg_id": "totalseg_00000000", "send_usage_stats": false, "prediction_counter": 0}\n' \
    > /root/.totalsegmentator/config.json

COPY . /app
CMD ["python", "01b_segment.py"]

# ---------------------------------------------------------------------------
# Environment 2: analysis (the verified one)
# ---------------------------------------------------------------------------
FROM python:3.10.11-slim AS analysis

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg

WORKDIR /app

# The exact versions of the environment in which run_tests.py and the stages were run. The
# ranges of requirements.txt are wider on purpose; these are the ones that were tested.
RUN python -m pip install \
        numpy==2.2.6 \
        scipy==1.15.3 \
        pandas==2.3.3 \
        matplotlib==3.10.9 \
        nibabel==5.4.2 \
        pydicom==3.0.2 \
        SimpleITK==2.5.6 \
        PyYAML==6.0.3 \
        openpyxl==3.1.5 \
        scikit-learn==1.7.2

COPY . /app
# Without patient data the tests that need it report SKIPPED and say what is missing.
CMD ["python", "run_tests.py"]
