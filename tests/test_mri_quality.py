
import sys
import unittest
import tempfile
from pathlib import Path

import numpy as np
import nibabel as nib

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from mri_quality import assess_mri_quality


class TestMRIQuality(unittest.TestCase):

    def assess_volume(self, volume):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.nii.gz"
            image = nib.Nifti1Image(
                volume.astype(np.float32),
                np.eye(4)
            )
            nib.save(image, path)
            return assess_mri_quality(path)

    def assert_rejected(self, volume):
        result = self.assess_volume(volume)
        self.assertEqual(
            result["status"], "REVIEW REQUIRED"
        )
        self.assertIsNotNone(result["error"])

    def test_valid_volume(self):
        volume = np.arange(4096).reshape(16, 16, 16)
        result = self.assess_volume(volume)

        self.assertEqual(
            result["status"], "BASIC CHECKS PASSED"
        )
        self.assertEqual(result["total_voxels"], 4096)
        self.assertEqual(result["canonical_orientation"], "RAS")
        self.assertAlmostEqual(result["iqr"], 2047.0)
        self.assertIsNone(result["error"])

    def test_empty_volume(self):
        self.assert_rejected(np.zeros((16, 16, 16)))

    def test_constant_volume(self):
        self.assert_rejected(np.ones((16, 16, 16)))

    def test_invalid_dimensions(self):
        self.assert_rejected(np.ones((16, 16)))

    def test_nan_values(self):
        self.assert_rejected(
            np.full((16, 16, 16), np.nan)
        )

    def test_infinite_values(self):
        self.assert_rejected(
            np.full((16, 16, 16), np.inf)
        )

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            result = assess_mri_quality(
                Path(folder) / "missing.nii.gz"
            )
            self.assertEqual(
                result["status"], "REVIEW REQUIRED"
            )
            self.assertIsNotNone(result["error"])


if __name__ == "__main__":
    unittest.main()
