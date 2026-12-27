"""Dataset loading from Hugging Face and fold creation.

Replicates the fold creation of the encoder study (Tsakpinis & Wolff, 2025)
using StratifiedKFold with seeds 0-9 and k=2 splits.
"""

import html
from dataclasses import dataclass

import numpy as np
import os

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import StratifiedKFold


# Dataset registry: maps dataset key to Hugging Face dataset path
# Hugging Face namespace of the cleaned benchmark datasets (override with the HF_NAMESPACE env var).
HF_NAMESPACE = os.environ.get("HF_NAMESPACE", "aristsakpinis")

COHEN_DATASETS = {
    "ACEInhibitors": f"{HF_NAMESPACE}/cohen-aceinhibitors-clean",
    "ADHD": f"{HF_NAMESPACE}/cohen-adhd-clean",
    "Antihistamines": f"{HF_NAMESPACE}/cohen-antihistamines-clean",
    "AtypicalAntipsychotics": f"{HF_NAMESPACE}/cohen-atypicalantipsychotics-clean",
    "BetaBlockers": f"{HF_NAMESPACE}/cohen-betablockers-clean",
    "CalciumChannelBlockers": f"{HF_NAMESPACE}/cohen-calciumchannelblockers-clean",
    "Estrogens": f"{HF_NAMESPACE}/cohen-estrogens-clean",
    "NSAIDs": f"{HF_NAMESPACE}/cohen-nsaids-clean",
    "Opiods": f"{HF_NAMESPACE}/cohen-opiods-clean",
    "OralHypoglycemics": f"{HF_NAMESPACE}/cohen-oralhypoglycemics-clean",
    "ProtonPumpInhibitors": f"{HF_NAMESPACE}/cohen-protonpumpinhibitors-clean",
    "SkeletalMuscleRelaxants": f"{HF_NAMESPACE}/cohen-skeletalmusclerelaxants-clean",
    "Statins": f"{HF_NAMESPACE}/cohen-statins-clean",
    "Triptans": f"{HF_NAMESPACE}/cohen-triptans-clean",
    "UrinaryIncontinence": f"{HF_NAMESPACE}/cohen-urinaryincontinence-clean",
}

SWIFT_DATASETS = {
    "BPA": f"{HF_NAMESPACE}/howard-bpa-clean",
    "PFOA/PFOS": f"{HF_NAMESPACE}/howard-pfos-pfoa-clean",
    "Transgenerational": f"{HF_NAMESPACE}/howard-transgenerational-clean",
    "Fluoride": f"{HF_NAMESPACE}/howard-flouroide-clean",
    "Neuropain": f"{HF_NAMESPACE}/howard-neuropathic-pain-clean",
}

ALL_DATASETS = {**COHEN_DATASETS, **SWIFT_DATASETS}


@dataclass
class FoldData:
    """A single train/test fold with raw text data."""

    train_texts: list[str]
    train_labels: list[int]
    test_texts: list[str]
    test_labels: list[int]
    dataset_name: str
    feature: str
    seed: int
    fold_idx: int


def load_dataset_df(dataset_name: str) -> pd.DataFrame:
    """Load a cleaned dataset from Hugging Face and return as DataFrame.

    Applies the same preprocessing as the encoder paper:
    - Filter NaN values in title and abstract
    - HTML unescape
    - Lowercase
    """
    if dataset_name not in ALL_DATASETS:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Available: {list(ALL_DATASETS.keys())}"
        )

    hf_path = ALL_DATASETS[dataset_name]
    ds = load_dataset(hf_path, split="train")
    df = ds.to_pandas()

    # Standardize column names
    if "labels" not in df.columns and "label" in df.columns:
        df = df.rename(columns={"label": "labels"})

    # Ensure required columns exist
    required = ["labels"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Dataset {dataset_name} missing column: {col}")

    # Clean text fields
    for col in ["title", "abstract"]:
        if col in df.columns:
            # Filter NaN
            df = df.dropna(subset=[col])
            # HTML unescape
            df[col] = df[col].apply(lambda x: html.unescape(str(x)))
            # Lowercase
            df[col] = df[col].str.lower()

    df = df.reset_index(drop=True)
    return df


def create_folds(
    df: pd.DataFrame,
    feature: str,
    n_iterations: int = 10,
    k: int = 2,
) -> list[FoldData]:
    """Create 10x2 fold stratified cross-validation splits.

    Replicates the exact fold creation of the encoder study:
    - StratifiedKFold with n_splits=2
    - Seeds 0 through n_iterations-1
    - Yields n_iterations * k FoldData objects
    """
    if feature not in df.columns:
        raise ValueError(
            f"Feature '{feature}' not in dataset columns: {list(df.columns)}"
        )

    # Filter rows where the feature text is too short (< 3 words) — same as encoder paper
    df = df[df[feature].str.split().str.len() >= 3].reset_index(drop=True)

    texts = df[feature].tolist()
    labels = df["labels"].tolist()

    folds = []
    for seed in range(n_iterations):
        skf = StratifiedKFold(n_splits=k, random_state=seed, shuffle=True)
        for fold_idx, (train_idxs, test_idxs) in enumerate(
            skf.split(np.zeros(len(labels)), labels)
        ):
            folds.append(
                FoldData(
                    train_texts=[texts[i] for i in train_idxs],
                    train_labels=[labels[i] for i in train_idxs],
                    test_texts=[texts[i] for i in test_idxs],
                    test_labels=[labels[i] for i in test_idxs],
                    dataset_name="",  # set by caller
                    feature=feature,
                    seed=seed,
                    fold_idx=fold_idx,
                )
            )
    return folds


def get_dataset_stats(dataset_name: str) -> dict:
    """Return basic statistics for a dataset."""
    df = load_dataset_df(dataset_name)
    n_total = len(df)
    n_positive = int(df["labels"].sum())
    n_negative = n_total - n_positive
    return {
        "name": dataset_name,
        "total": n_total,
        "positive": n_positive,
        "negative": n_negative,
        "positive_rate": round(n_positive / n_total, 4) if n_total > 0 else 0,
        "has_title": "title" in df.columns,
        "has_abstract": "abstract" in df.columns,
    }
