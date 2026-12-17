"""Unit tests for phenotypic analysis utilities."""

import sys
import unittest
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from phenotypic_analysis import (
    normalize_participant_id,
    prepare_phenotypic_records,
    match_mri_phenotypic
)


class TestPhenotypicAnalysis(unittest.TestCase):

    def setUp(self):

        self.phenotypic_df = pd.DataFrame({
            "SUB_ID": ["1", "2", "3"],
            "SITE_ID": ["TEST_A", "TEST_A", "TEST_B"],
            "DX_GROUP": [1, 2, 1],
            "AGE_AT_SCAN": [15, 16, 17],
            "SEX": [1, 2, 1]
        })

        self.quality_df = pd.DataFrame({
            "participant_id": ["0000001", "0000002"],
            "file_path": [
                "synthetic_1/mprage.nii.gz",
                "synthetic_2/mprage.nii.gz"
            ],
            "status": [
                "BASIC CHECKS PASSED",
                "BASIC CHECKS PASSED"
            ],
            "statistical_review_required": [
                False, False
            ]
        })

    def test_identifier_normalization(self):

        self.assertEqual(
            normalize_participant_id("123"),
            "0000123"
        )

    def test_existing_leading_zeros(self):

        self.assertEqual(
            normalize_participant_id("0000123"),
            "0000123"
        )

    def test_missing_identifier(self):

        with self.assertRaises(ValueError):
            normalize_participant_id(None)

    def test_invalid_identifier(self):

        with self.assertRaises(ValueError):
            normalize_participant_id("ABC")

    def test_site_filtering(self):

        result = prepare_phenotypic_records(
            self.phenotypic_df,
            "test_a"
        )

        self.assertEqual(len(result), 2)

    def test_diagnosis_mapping(self):

        result = prepare_phenotypic_records(
            self.phenotypic_df,
            "TEST_A"
        )

        self.assertEqual(
            result["label"].tolist(),
            [1, 0]
        )

    def test_invalid_diagnosis(self):

        invalid_df = self.phenotypic_df.copy()
        invalid_df.loc[0, "DX_GROUP"] = 9

        with self.assertRaises(ValueError):
            prepare_phenotypic_records(
                invalid_df,
                "TEST_A"
            )

    def test_duplicate_phenotypic_identifier(self):

        duplicate_df = pd.concat(
            [
                self.phenotypic_df,
                self.phenotypic_df.iloc[[0]]
            ],
            ignore_index=True
        )

        with self.assertRaises(ValueError):
            prepare_phenotypic_records(
                duplicate_df,
                "TEST_A"
            )

    def test_missing_site(self):

        with self.assertRaises(ValueError):
            prepare_phenotypic_records(
                self.phenotypic_df,
                "UNKNOWN_SITE"
            )

    def test_successful_mri_matching(self):

        result = match_mri_phenotypic(
            self.quality_df,
            self.phenotypic_df,
            "TEST_A"
        )

        self.assertEqual(len(result), 2)
        self.assertEqual(
            result["label"].tolist(),
            [1, 0]
        )

    def test_unmatched_mri(self):

        invalid_quality_df = self.quality_df.copy()

        invalid_quality_df.loc[
            0, "participant_id"
        ] = "9999999"

        with self.assertRaises(ValueError):
            match_mri_phenotypic(
                invalid_quality_df,
                self.phenotypic_df,
                "TEST_A"
            )

    def test_duplicate_mri_identifier(self):

        duplicate_quality_df = pd.concat(
            [
                self.quality_df,
                self.quality_df.iloc[[0]]
            ],
            ignore_index=True
        )

        with self.assertRaises(ValueError):
            match_mri_phenotypic(
                duplicate_quality_df,
                self.phenotypic_df,
                "TEST_A"
            )

    def test_missing_required_columns(self):

        invalid_df = self.phenotypic_df.drop(
            columns=["DX_GROUP"]
        )

        with self.assertRaises(ValueError):
            prepare_phenotypic_records(
                invalid_df,
                "TEST_A"
            )

    def test_empty_mri_dataset(self):

        with self.assertRaises(ValueError):
            match_mri_phenotypic(
                self.quality_df.iloc[0:0],
                self.phenotypic_df,
                "TEST_A"
            )


if __name__ == "__main__":
    unittest.main()
