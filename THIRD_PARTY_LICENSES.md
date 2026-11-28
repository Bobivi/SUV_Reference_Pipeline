# Third-party licenses

This table lists every package pinned in requirements.txt and requirements-segmentation.txt, with its licence as
stated in the installed package metadata. Packages marked * are not imported by this code: openpyxl is used by
pandas to read and write the Excel files; the others belong to the segmentation environment in which
TotalSegmentator and nnU-Net run. No third-party package is redistributed with this repository.

| Package | Version requirement | Licence (package metadata) | Environment file |
|---|---|---|---|
| numpy | >=1.24,<3 | BSD License | `requirements.txt` |
| pydicom | >=2.4,<4 | MIT License | `requirements.txt` |
| SimpleITK | ==2.5.6 | Apache | `requirements.txt` |
| nibabel | >=5.0,<6 | MIT | `requirements.txt` |
| scipy | >=1.11,<2 | BSD License | `requirements.txt` |
| pandas | >=2.0,<4 | BSD License | `requirements.txt` |
| matplotlib | >=3.7,<4 | Python Software Foundation License | `requirements.txt` |
| PyYAML | >=6.0,<7 | MIT | `requirements.txt` |
| openpyxl* | >=3.1,<4 | MIT | `requirements.txt` |
| scikit-learn | >=1.5,<2 | BSD-3-Clause | `requirements.txt` |
| torch* | ==2.3.1+cu118 | BSD-3 | `requirements-segmentation.txt` |
| torchvision* | ==0.18.1+cu118 | BSD | `requirements-segmentation.txt` |
| torchaudio* | ==2.3.1+cu118 | BSD License | `requirements-segmentation.txt` |
| TotalSegmentator | ==1.5.6 | Apache 2.0 | `requirements-segmentation.txt` |
| nnunet-customized* | ==1.2 | Apache License Version 2.0, January 2004 | `requirements-segmentation.txt` |
| nnunetv2* | ==2.4.2 | Apache Software License | `requirements-segmentation.txt` |
| batchgenerators* | ==0.21 | Apache License Version 2.0, January 2004 | `requirements-segmentation.txt` |
| numpy | ==1.26.1 | BSD License | `requirements-segmentation.txt` |
| scipy | ==1.13.1 | BSD License | `requirements-segmentation.txt` |
| SimpleITK | ==2.3.1 | Apache | `requirements-segmentation.txt` |
| pydicom | ==2.2.0 | MIT | `requirements-segmentation.txt` |
| nibabel | ==5.2.1 | MIT License | `requirements-segmentation.txt` |
| scikit-image* | ==0.23.2 | BSD License | `requirements-segmentation.txt` |
| scikit-learn | ==1.5.0 | new BSD | `requirements-segmentation.txt` |
| pandas | ==2.2.2 | BSD License | `requirements-segmentation.txt` |
| tifffile* | ==2024.5.22 | BSD | `requirements-segmentation.txt` |
| MedPy* | ==0.5.1 | GNU General Public License (GPL) | `requirements-segmentation.txt` |
| dicom2nifti* | ==2.4.8 | MIT | `requirements-segmentation.txt` |
| rt-utils* | ==1.2.7 | MIT License | `requirements-segmentation.txt` |
| requests* | ==2.27.1 | Apache 2.0 | `requirements-segmentation.txt` |
| tqdm* | ==4.66.4 | MPL-2.0 AND MIT | `requirements-segmentation.txt` |
| p-tqdm* | ==1.4.0 | MIT | `requirements-segmentation.txt` |
| psutil* | ==6.0.0 | BSD-3-Clause | `requirements-segmentation.txt` |
| vtk* | ==9.3.0 | BSD | `requirements-segmentation.txt` |
| fury* | ==0.10.0 | MIT License | `requirements-segmentation.txt` |
| xvfbwrapper* | ==0.2.9 | MIT | `requirements-segmentation.txt` |

The TotalSegmentator model weights are not part of this repository. Where to obtain them, and the terms under which
they may be used, are stated by the TotalSegmentator project.
