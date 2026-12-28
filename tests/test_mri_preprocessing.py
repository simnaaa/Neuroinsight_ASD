"""Automated tests for MRI preprocessing."""

import sys
import unittest

from pathlib import Path

import numpy as np
import nibabel as nib

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from mri_preprocessing import (
    validate_brain_extraction,
    resample_brain,
    clip_intensities,
    normalize_intensities,
    standardize_shape,
    preprocess_brain
)


class TestMRIPreprocessing(unittest.TestCase):

    def setUp(self):

        self.shape = (16, 16, 16)

        self.affine = np.eye(4)

        self.mask = np.zeros(
            self.shape,
            dtype=bool
        )

        self.mask[4:12, 4:12, 4:12] = True

        self.data = np.zeros(
            self.shape,
            dtype=np.float32
        )

        self.data[self.mask] = np.linspace(
            10,
            500,
            self.mask.sum(),
            dtype=np.float32
        )

        self.brain_image = nib.Nifti1Image(
            self.data,
            self.affine
        )

        self.mask_image = nib.Nifti1Image(
            self.mask.astype(np.uint8),
            self.affine
        )

        original_data = self.data.copy()
        original_data[~self.mask] = 50

        self.original_image = nib.Nifti1Image(
            original_data,
            self.affine
        )


    def test_valid_brain_extraction(self):

        self.assertTrue(
            validate_brain_extraction(
                self.original_image,
                self.brain_image,
                self.mask_image
            )
        )


    def test_invalid_binary_mask(self):

        invalid_mask = self.mask.astype(
            np.float32
        )

        invalid_mask[0, 0, 0] = 0.5

        invalid_image = nib.Nifti1Image(
            invalid_mask,
            self.affine
        )

        with self.assertRaises(ValueError):

            validate_brain_extraction(
                self.original_image,
                self.brain_image,
                invalid_image
            )


    def test_affine_mismatch(self):

        wrong_affine = self.affine.copy()
        wrong_affine[0, 3] = 10

        wrong_mask = nib.Nifti1Image(
            self.mask.astype(np.uint8),
            wrong_affine
        )

        with self.assertRaises(ValueError):

            validate_brain_extraction(
                self.original_image,
                self.brain_image,
                wrong_mask
            )


    def test_resampling(self):

        data, mask, affine = resample_brain(
            self.brain_image,
            self.mask_image,
            (1.5, 1.5, 1.5)
        )

        self.assertEqual(
            data.shape,
            mask.shape
        )

        self.assertTrue(
            np.allclose(
                nib.affines.voxel_sizes(affine),
                (1.5, 1.5, 1.5)
            )
        )

        self.assertTrue(mask.any())

        self.assertTrue(
            np.all(data[~mask] == 0)
        )


    def test_invalid_spacing(self):

        with self.assertRaises(ValueError):

            resample_brain(
                self.brain_image,
                self.mask_image,
                (0, 1.5, 1.5)
            )


    def test_intensity_clipping(self):

        clipped, lower, upper = clip_intensities(
            self.data,
            self.mask
        )

        self.assertGreater(upper, lower)

        self.assertGreaterEqual(
            clipped[self.mask].min(),
            np.float32(lower)
        )

        self.assertLessEqual(
            clipped[self.mask].max(),
            np.float32(upper)
        )

        self.assertTrue(
            np.all(clipped[~self.mask] == 0)
        )


    def test_invalid_percentiles(self):

        with self.assertRaises(ValueError):

            clip_intensities(
                self.data,
                self.mask,
                99,
                1
            )


    def test_empty_mask(self):

        empty_mask = np.zeros_like(
            self.mask
        )

        with self.assertRaises(ValueError):

            normalize_intensities(
                self.data,
                empty_mask
            )


    def test_z_score_normalization(self):

        normalized, mean, std = (
            normalize_intensities(
                self.data,
                self.mask
            )
        )

        self.assertAlmostEqual(
            normalized[self.mask].mean(),
            0,
            places=5
        )

        self.assertAlmostEqual(
            normalized[self.mask].std(),
            1,
            places=5
        )

        self.assertTrue(
            np.all(
                normalized[~self.mask] == 0
            )
        )


    def test_constant_intensity(self):

        constant_data = np.ones(
            self.shape,
            dtype=np.float32
        )

        with self.assertRaises(ValueError):

            normalize_intensities(
                constant_data,
                self.mask
            )


    def test_shape_padding(self):

        data, mask, affine, _, _ = (
            standardize_shape(
                self.data,
                self.mask,
                self.affine,
                (20, 20, 20)
            )
        )

        self.assertEqual(
            data.shape,
            (20, 20, 20)
        )

        self.assertEqual(
            mask.sum(),
            self.mask.sum()
        )

        self.assertTrue(
            np.allclose(
                affine[:3, 3],
                [-2, -2, -2]
            )
        )


    def test_safe_cropping(self):

        data, mask, affine, _, _ = (
            standardize_shape(
                self.data,
                self.mask,
                self.affine,
                (12, 12, 12)
            )
        )

        self.assertEqual(
            data.shape,
            (12, 12, 12)
        )

        self.assertEqual(
            mask.sum(),
            self.mask.sum()
        )

        self.assertTrue(
            np.allclose(
                affine[:3, 3],
                [2, 2, 2]
            )
        )


    def test_unsafe_cropping(self):

        with self.assertRaises(ValueError):

            standardize_shape(
                self.data,
                self.mask,
                self.affine,
                (4, 4, 4)
            )


    def test_complete_preprocessing(self):

        image, mask_image, metadata = (
            preprocess_brain(
                self.brain_image,
                self.mask_image,
                target_spacing=(1.5, 1.5, 1.5),
                target_shape=(20, 20, 20)
            )
        )

        self.assertEqual(
            image.shape,
            (20, 20, 20)
        )

        self.assertEqual(
            mask_image.shape,
            image.shape
        )

        self.assertEqual(
            image.get_data_dtype(),
            np.dtype(np.float32)
        )

        self.assertEqual(
            mask_image.get_data_dtype(),
            np.dtype(np.uint8)
        )

        self.assertEqual(
            metadata["technical_validation"],
            "PASSED"
        )


if __name__ == "__main__":
    unittest.main()
