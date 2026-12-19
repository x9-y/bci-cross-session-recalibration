"""Reusable cross-session BCI drift evaluation pipeline."""

from .datasets import DATASET_SPECS, DatasetSpec, list_datasets

__all__ = ["DATASET_SPECS", "DatasetSpec", "list_datasets"]
