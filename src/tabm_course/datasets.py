"""Public dataset loading with caches kept on the D drive."""

import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.datasets import fetch_california_housing, fetch_covtype
from sklearn.preprocessing import LabelEncoder

Task = Literal["classification", "regression"]


@dataclass(frozen=True)
class DatasetBundle:
    """Features and labels before train-only preprocessing."""

    name: str
    task: Task
    features: pd.DataFrame
    labels: NDArray[np.int64] | NDArray[np.float64]


def _data_home() -> Path:
    path = Path(os.environ.get("TABM_DATA_HOME", "D:/DeepLearningTools/datasets"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_dataset(name: str) -> DatasetBundle:
    """Load one course dataset from its official scikit-learn/OpenML source."""
    if name == "adult":
        archive = _data_home() / "adult-uci.zip"
        if not archive.exists():
            with NamedTemporaryFile(dir=archive.parent, delete=False) as temp:
                temp_path = Path(temp.name)
            try:
                urlretrieve(
                    "https://archive.ics.uci.edu/static/public/2/adult.zip", temp_path
                )
                temp_path.replace(archive)
            finally:
                temp_path.unlink(missing_ok=True)
        names = (
            "age workclass fnlwgt education education_num marital_status occupation "
            "relationship race sex capital_gain capital_loss hours_per_week "
            "native_country income"
        ).split()
        with ZipFile(archive) as files:
            data = pd.concat(
                [
                    pd.read_csv(
                        files.open(part),
                        names=names,
                        skipinitialspace=True,
                        comment="|",
                        na_values="?",
                    )
                    for part in ("adult.data", "adult.test")
                ],
                ignore_index=True,
            )
        target = data.pop("income").astype(str).str.rstrip(".")
        labels = LabelEncoder().fit_transform(target).astype(np.int64)
        return DatasetBundle(name, "classification", data, labels)
    if name == "covertype":
        data = fetch_covtype(as_frame=True, data_home=_data_home())
        labels = data.target.to_numpy(dtype=np.int64) - 1
        return DatasetBundle(name, "classification", data.data, labels)
    if name == "california_housing":
        data = fetch_california_housing(as_frame=True, data_home=_data_home())
        labels = data.target.to_numpy(dtype=np.float64)
        return DatasetBundle(name, "regression", data.data, labels)
    raise ValueError(f"Unsupported dataset: {name}")
