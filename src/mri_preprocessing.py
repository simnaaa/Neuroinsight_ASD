Mounted at /content/drive
"""Structural MRI preprocessing for NEUROINSIGHT ASD."""

from pathlib import Path

import shutil
import subprocess
import tempfile

import numpy as np
import nibabel as nib

from nibabel.processing import (
    resample_to_output,
    resample_from_to
)


def validate_brain_extraction(
    original_image,
    brain_image,
    mask_image
):
    """Validate brain extraction numerical and spatial integrity."""

    original = original_image.get_fdata(dtype=np.float32)
    brain = brain_image.get_fdata(dtype=np.float32)
    mask = mask_image.get_fdata(dtype=np.float32)

    if original.ndim != 3:
        raise ValueError("MRI must be three-dimensional")

    if not original.shape == brain.shape == mask.shape:
        raise ValueError("MRI and mask shape mismatch")

    for image in [brain_image, mask_image]:

        if not np.allclose(
            original_image.affine,
            image.affine,
            atol=1e-4,
            rtol=0
        ):
            raise ValueError("Spatial affine mismatch")

    if not all(
        np.isfinite(data).all()
        for data in [original, brain, mask]
    ):
        raise ValueError("Non-finite intensity values")

    if not np.isin(mask, [0, 1]).all():
        raise ValueError("Non-binary brain mask")

    mask = mask == 1

    if not mask.any() or mask.all():
        raise ValueError("Invalid brain mask coverage")

    if not np.allclose(
        brain[~mask],
        0,
        atol=1e-6,
        rtol=0
    ):
        raise ValueError("Nonzero outside-mask intensities")

    if not np.allclose(
        brain[mask],
        original[mask],
        atol=1e-4,
        rtol=1e-5
    ):
        raise ValueError("Inside-mask intensities changed")

    if brain[mask].std(dtype=np.float64) <= 1e-8:
        raise ValueError("Insufficient intensity variation")

    return True


def extract_brain(
    input_path,
    brain_path,
    mask_path,
    device="cpu",
    disable_tta=True,
    overwrite=False
):
    """Run HD-BET and preserve validated extraction outputs."""

    input_path = Path(input_path)
    brain_path = Path(brain_path)
    mask_path = Path(mask_path)

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    if len({
        input_path.resolve(),
        brain_path.resolve(),
        mask_path.resolve()
    }) != 3:
        raise ValueError("Input and output paths must differ")

    if device not in ["cpu", "cuda", "mps"]:
        raise ValueError("Unsupported computational device")

    original_image = nib.load(input_path)

    if (
        brain_path.is_file()
        and mask_path.is_file()
        and not overwrite
    ):
        validate_brain_extraction(
            original_image,
            nib.load(brain_path),
            nib.load(mask_path)
        )

        return brain_path, mask_path

    executable = shutil.which("hd-bet")

    if executable is None:
        raise RuntimeError("HD-BET is not installed")

    brain_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    mask_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_dir = Path(temp_dir)

        temp_input = temp_dir / "input.nii.gz"
        temp_brain = temp_dir / "brain.nii.gz"

        shutil.copy2(input_path, temp_input)

        command = [
            executable,
            "-i", str(temp_input),
            "-o", str(temp_brain),
            "-device", device,
            "--save_bet_mask"
        ]

        if disable_tta:
            command.append("--disable_tta")

        result = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            raise RuntimeError(
                "HD-BET execution failed: "
                + result.stderr
            )

        if not temp_brain.is_file():
            raise RuntimeError(
                "Brain-extracted MRI missing"
            )

        candidates = [
            path
            for path in temp_dir.glob("*.nii.gz")
            if path not in [temp_input, temp_brain]
        ]

        if len(candidates) != 1:
            raise RuntimeError(
                "Unable to identify brain mask"
            )

        temp_mask = candidates[0]

        validate_brain_extraction(
            original_image,
            nib.load(temp_brain),
            nib.load(temp_mask)
        )

        shutil.copy2(temp_brain, brain_path)
        shutil.copy2(temp_mask, mask_path)

    return brain_path, mask_path


def resample_brain(
    brain_image,
    mask_image,
    target_spacing=(1.5, 1.5, 1.5)
):
    """Resample MRI and mask onto a shared spatial grid."""

    target_spacing = tuple(target_spacing)

    if (
        len(target_spacing) != 3
        or not np.isfinite(target_spacing).all()
        or not all(v > 0 for v in target_spacing)
    ):
        raise ValueError("Invalid target spacing")

    brain_image = nib.as_closest_canonical(
        brain_image
    )

    mask_image = nib.as_closest_canonical(
        mask_image
    )

    if brain_image.shape != mask_image.shape:
        raise ValueError("Brain and mask shape mismatch")

    if not np.allclose(
        brain_image.affine,
        mask_image.affine,
        atol=1e-4,
        rtol=0
    ):
        raise ValueError("Brain and mask affine mismatch")

    brain_data = brain_image.get_fdata(
        dtype=np.float32
    )

    mask_data = mask_image.get_fdata(
        dtype=np.float32
    )

    if not np.isfinite(brain_data).all():
        raise ValueError("Invalid MRI intensities")

    if not np.isin(mask_data, [0, 1]).all():
        raise ValueError("Invalid binary mask")

    if not np.any(mask_data == 1):
        raise ValueError("Empty brain mask")

    float_image = nib.Nifti1Image(
        brain_data,
        brain_image.affine
    )

    resampled_image = resample_to_output(
        float_image,
        voxel_sizes=target_spacing,
        order=1,
        mode="constant",
        cval=0
    )

    resampled_mask_image = resample_from_to(
        mask_image,
        (
            resampled_image.shape,
            resampled_image.affine
        ),
        order=0,
        mode="constant",
        cval=0
    )

    data = resampled_image.get_fdata(
        dtype=np.float32
    )

    mask = (
        resampled_mask_image.get_fdata(
            dtype=np.float32
        ) == 1
    )

    if not mask.any():
        raise ValueError("Empty resampled mask")

    data[~mask] = 0

    if not np.isfinite(data).all():
        raise ValueError("Invalid resampled intensities")

    return data, mask, resampled_image.affine


def clip_intensities(
    data,
    mask,
    lower_percentile=0.5,
    upper_percentile=99.5
):
    """Clip intensities within the brain mask."""

    if not (
        0 <= lower_percentile
        < upper_percentile <= 100
    ):
        raise ValueError("Invalid percentile configuration")

    if data.shape != mask.shape:
        raise ValueError("Data and mask shape mismatch")

    mask = mask.astype(bool)

    values = data[mask]

    if values.size == 0:
        raise ValueError("Empty brain mask")

    if not np.isfinite(values).all():
        raise ValueError("Invalid intensity values")

    lower, upper = np.percentile(
        values,
        [lower_percentile, upper_percentile]
    )

    if upper <= lower:
        raise ValueError("Invalid clipping thresholds")

    clipped = np.zeros_like(
        data,
        dtype=np.float32
    )

    clipped[mask] = np.clip(
        values,
        lower,
        upper
    )

    return clipped, float(lower), float(upper)


def normalize_intensities(data, mask):
    """Apply brain mask-based Z-score normalization."""

    if data.shape != mask.shape:
        raise ValueError("Data and mask shape mismatch")

    mask = mask.astype(bool)

    values = data[mask]

    if values.size == 0:
        raise ValueError("Empty brain mask")

    mean = float(
        values.mean(dtype=np.float64)
    )

    std = float(
        values.std(dtype=np.float64)
    )

    if (
        not np.isfinite(mean)
        or not np.isfinite(std)
        or std <= 1e-8
    ):
        raise ValueError(
            "Invalid normalization statistics"
        )

    normalized = np.zeros_like(
        data,
        dtype=np.float32
    )

    normalized[mask] = (
        values.astype(np.float64) - mean
    ) / std

    return normalized, mean, std


def standardize_shape(
    data,
    mask,
    affine,
    target_shape=(160, 192, 192)
):
    """Crop or pad without removing brain mask voxels."""

    target_shape = tuple(target_shape)

    if (
        data.ndim != 3
        or data.shape != mask.shape
    ):
        raise ValueError("Invalid MRI or mask shape")

    if (
        len(target_shape) != 3
        or not all(
            isinstance(v, (int, np.integer))
            and v > 0
            for v in target_shape
        )
    ):
        raise ValueError("Invalid target shape")

    mask = mask.astype(bool)

    crop_slices = []
    crop_starts = []
    pad_widths = []

    for current, target in zip(
        data.shape,
        target_shape
    ):

        crop_total = max(current - target, 0)

        crop_before = crop_total // 2
        crop_after = crop_total - crop_before

        crop_slices.append(
            slice(
                crop_before,
                current - crop_after
            )
        )

        crop_starts.append(crop_before)

        pad_total = max(target - current, 0)

        pad_before = pad_total // 2

        pad_widths.append(
            (
                pad_before,
                pad_total - pad_before
            )
        )

    crop_slices = tuple(crop_slices)

    cropped_data = data[crop_slices]
    cropped_mask = mask[crop_slices]

    if cropped_mask.sum() != mask.sum():
        raise ValueError(
            "Cropping would remove brain mask voxels"
        )

    final_data = np.pad(
        cropped_data,
        pad_widths,
        mode="constant",
        constant_values=0
    ).astype(np.float32)

    final_mask = np.pad(
        cropped_mask,
        pad_widths,
        mode="constant",
        constant_values=False
    )

    offset = (
        np.asarray(crop_starts)
        - np.asarray([
            width[0] for width in pad_widths
        ])
    )

    transform = np.eye(4)
    transform[:3, 3] = offset

    final_affine = affine @ transform

    return (
        final_data,
        final_mask,
        final_affine,
        crop_starts,
        pad_widths
    )


def preprocess_brain(
    brain_image,
    mask_image,
    target_spacing=(1.5, 1.5, 1.5),
    target_shape=(160, 192, 192),
    lower_percentile=0.5,
    upper_percentile=99.5
):
    """Execute the complete post-extraction pipeline."""

    data, mask, affine = resample_brain(
        brain_image,
        mask_image,
        target_spacing
    )

    resampled_shape = data.shape

    original_mask = (
        mask_image.get_fdata(
            dtype=np.float32
        ) == 1
    )

    original_volume = (
        original_mask.sum()
        * abs(
            np.linalg.det(
                mask_image.affine[:3, :3]
            )
        )
        / 1000
    )

    resampled_volume = (
        mask.sum()
        * abs(
            np.linalg.det(
                affine[:3, :3]
            )
        )
        / 1000
    )

    clipped, lower, upper = clip_intensities(
        data,
        mask,
        lower_percentile,
        upper_percentile
    )

    normalized, mean, std = normalize_intensities(
        clipped,
        mask
    )

    (
        final_data,
        final_mask,
        final_affine,
        crop_starts,
        pad_widths
    ) = standardize_shape(
        normalized,
        mask,
        affine,
        target_shape
    )

    values = final_data[final_mask]

    if not (
        final_data.shape == tuple(target_shape)
        and final_mask.shape == tuple(target_shape)
        and final_mask.sum() == mask.sum()
        and np.isfinite(final_data).all()
        and np.all(final_data[~final_mask] == 0)
        and abs(values.mean(dtype=np.float64)) < 1e-5
        and abs(values.std(dtype=np.float64) - 1) < 1e-5
        and nib.aff2axcodes(final_affine)
            == ("R", "A", "S")
        and np.allclose(
            nib.affines.voxel_sizes(final_affine),
            target_spacing
        )
    ):
        raise ValueError(
            "Final preprocessing validation failed"
        )

    final_image = nib.Nifti1Image(
        final_data,
        final_affine
    )

    final_mask_image = nib.Nifti1Image(
        final_mask.astype(np.uint8),
        final_affine
    )

    metadata = {
        "original_shape": list(brain_image.shape),
        "resampled_shape": list(resampled_shape),
        "final_shape": list(target_shape),
        "voxel_spacing": list(target_spacing),
        "orientation": "RAS",
        "lower_percentile": float(lower_percentile),
        "upper_percentile": float(upper_percentile),
        "lower_threshold": lower,
        "upper_threshold": upper,
        "normalization_mean": mean,
        "normalization_std": std,
        "crop_starts": crop_starts,
        "padding_widths": [
            list(width) for width in pad_widths
        ],
        "final_affine": final_affine.tolist(),
        "brain_mask_voxels": int(final_mask.sum()),
        "original_mask_volume_ml": float(original_volume),
        "resampled_mask_volume_ml": float(resampled_volume),
        "mask_volume_change_percentage": float(
            (resampled_volume - original_volume)
            / original_volume * 100
        ),
        "technical_validation": "PASSED",
        "anatomical_validation": "MANUAL REVIEW REQUIRED",
        "research_use_only": True
    }

    return final_image, final_mask_image, metadata
