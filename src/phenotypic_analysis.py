"""Reusable phenotypic analysis utilities for NEUROINSIGHT ASD."""

import pandas as pd


def normalize_participant_id(value):
    """Normalize an ABIDE participant identifier."""

    if pd.isna(value):
        raise ValueError("Missing participant identifier")

    value = str(value).strip()

    if not value.isascii() or not value.isdigit():
        raise ValueError("Invalid participant identifier")

    return value.zfill(7)


def prepare_phenotypic_records(phenotypic_df, site):
    """Extract and validate phenotypic records for a site."""

    required_columns = [
        "SUB_ID",
        "SITE_ID",
        "DX_GROUP",
        "AGE_AT_SCAN",
        "SEX"
    ]

    if not all(
        column in phenotypic_df.columns
        for column in required_columns
    ):
        raise ValueError("Required phenotypic columns missing")

    site_names = (
        phenotypic_df["SITE_ID"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    site_df = phenotypic_df.loc[
        site_names.eq(site.strip().upper()).fillna(False)
    ].copy()

    if site_df.empty:
        raise ValueError("No records found for requested site")

    site_df["participant_id"] = (
        site_df["SUB_ID"]
        .apply(normalize_participant_id)
    )

    if site_df["participant_id"].duplicated().any():
        raise ValueError("Duplicate participant identifiers")

    site_df["DX_GROUP"] = pd.to_numeric(
        site_df["DX_GROUP"],
        errors="coerce"
    )

    if not site_df["DX_GROUP"].isin([1, 2]).all():
        raise ValueError("Invalid diagnosis codes")

    site_df["label"] = (
        site_df["DX_GROUP"]
        .map({1: 1, 2: 0})
        .astype(int)
    )

    site_df["diagnosis"] = (
        site_df["label"]
        .map({
            1: "ASD",
            0: "Typically Developing"
        })
    )

    return site_df


def match_mri_phenotypic(quality_df, phenotypic_df, site):
    """Match MRI quality records with phenotypic information.

    The MRI quality records must belong to the requested site.
    """

    required_quality_columns = [
        "participant_id",
        "file_path",
        "status",
        "statistical_review_required"
    ]

    if not all(
        column in quality_df.columns
        for column in required_quality_columns
    ):
        raise ValueError("Required quality columns missing")

    if quality_df.empty:
        raise ValueError("No MRI quality records available")

    quality_df = quality_df.copy()

    quality_df["participant_id"] = (
        quality_df["participant_id"]
        .apply(normalize_participant_id)
    )

    if quality_df["participant_id"].duplicated().any():
        raise ValueError("Duplicate MRI participant identifiers")

    site_df = prepare_phenotypic_records(
        phenotypic_df,
        site
    )

    selected_columns = [
        "participant_id",
        "SITE_ID",
        "DX_GROUP",
        "AGE_AT_SCAN",
        "SEX",
        "label",
        "diagnosis"
    ]

    matched_df = quality_df.merge(
        site_df[selected_columns],
        on="participant_id",
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if matched_df["_merge"].eq("left_only").any():
        raise ValueError("MRI records without phenotypic labels")

    matched_df = matched_df.loc[
        matched_df["_merge"].eq("both")
    ].drop(columns="_merge").copy()

    matched_df["label"] = (
        matched_df["label"].astype(int)
    )

    matched_df["DX_GROUP"] = (
        matched_df["DX_GROUP"].astype(int)
    )

    return matched_df.reset_index(drop=True)
