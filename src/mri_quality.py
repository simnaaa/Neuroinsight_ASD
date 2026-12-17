"""Structural MRI technical quality assessment."""

import numpy as np
import nibabel as nib


def assess_mri_quality(file_path):

    # Initialize result dictionary
    result = {
        "status": "REVIEW REQUIRED",
        "error": None
    }

    try:
        # Load structural MRI
        image = nib.load(file_path)

        # Validate dimensions
        if image.ndim != 3 or any(
            dim <= 0 for dim in image.shape
        ):
            raise ValueError("Invalid MRI dimensions")

        # Validate spatial metadata
        spacing = image.header.get_zooms()[:3]

        if not all(
            np.isfinite(s) and s > 0 for s in spacing
        ):
            raise ValueError("Invalid voxel spacing")

        if not np.isfinite(image.affine).all():
            raise ValueError("Invalid affine matrix")

        if abs(np.linalg.det(
            image.affine[:3, :3]
        )) <= 1e-8:
            raise ValueError("Degenerate affine matrix")

        # Record original metadata
        result["original_shape"] = tuple(image.shape)
        result["original_orientation"] = "".join(
            nib.aff2axcodes(image.affine)
        )

        # Standardize orientation
        canonical = nib.as_closest_canonical(image)
        data = canonical.get_fdata(dtype=np.float32)

        # Record canonical metadata
        result["canonical_shape"] = tuple(data.shape)
        result["canonical_orientation"] = "".join(
            nib.aff2axcodes(canonical.affine)
        )

        result["voxel_spacing"] = tuple(
            float(s)
            for s in canonical.header.get_zooms()[:3]
        )

        # Numerical quality checks
        result["nan_count"] = int(np.isnan(data).sum())
        result["inf_count"] = int(np.isinf(data).sum())

        if not np.isfinite(data).all():
            raise ValueError("Non-finite voxel intensities")

        if result["canonical_orientation"] != "RAS":
            raise ValueError("Orientation check failed")

        if np.std(data, dtype=np.float64) == 0:
            raise ValueError("Constant-intensity image")

        # Extract non-zero intensities
        foreground = data[data != 0]

        if foreground.size == 0:
            raise ValueError("Empty MRI volume")

        # Calculate quantitative indicators
        result["total_voxels"] = int(data.size)

        result["zero_percentage"] = float(
            100 * (data.size - foreground.size) / data.size
        )

        result["nonzero_percentage"] = float(
            100 * foreground.size / data.size
        )

        result["minimum_intensity"] = float(data.min())
        result["maximum_intensity"] = float(data.max())

        result["foreground_mean"] = float(
            np.mean(foreground, dtype=np.float64)
        )

        result["foreground_std"] = float(
            np.std(foreground, dtype=np.float64)
        )

        # Calculate intensity percentiles
        p1, p25, p50, p75, p99 = np.percentile(
            foreground, [1, 25, 50, 75, 99]
        )

        result["p1"] = float(p1)
        result["p25"] = float(p25)
        result["p50"] = float(p50)
        result["p75"] = float(p75)
        result["p99"] = float(p99)

        result["robust_range"] = float(p99 - p1)
        result["iqr"] = float(p75 - p25)

        result["status"] = "BASIC CHECKS PASSED"

    except Exception as error:
        result["error"] = type(error).__name__ + ": " + str(error)

    return result

