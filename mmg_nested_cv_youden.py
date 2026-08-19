#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Binary classification of main curve angle (<10° vs. >=10°) using raw MMG sequences.

Data
----
data/<PatientID>.xlsx
    Each file contains 1000 rows × 13 columns:
    Absolute_Time, MMG1, MMG2, ..., MMG12

information_processed.xlsx
    Match the raw MMG files by PatientID and generate labels from the main curve angle:
    label=0: main curve angle < 10°
    label=1: main curve angle >= 10° (exactly 10° is included in this class)

Model
----
Input shape: (batch, 12 sensors, 1000 time points)
    The number of CNN layers is treated as a hyperparameter and searched over 2, 3, and 4.
    Each non-final convolutional layer: Conv1d -> BN -> ReLU -> MaxPool -> Dropout
    Final convolutional layer: Conv1d -> BN -> ReLU -> AdaptiveAvgPool -> Dropout
    Linear -> ReLU -> Dropout
    Linear -> logit

Overall architecture: 2–4 1D CNN layers + 2 fully connected layers; the CNN depth is selected by inner cross-validation.

Validation and hyperparameter tuning
------------
- Outer 5-fold StratifiedKFold: final testing and OOF performance estimation.
- Within each outer training set, another StratifiedKFold is performed (default: 3 folds; configurable via --inner-splits) for hyperparameter selection.
- Use the complete predefined hyperparameter grid without random sampling; CNN depth is included in the search.
- For each inner training fold, fit the imputation value, mean, and standard deviation separately for all 12 sensors.
- Inner validation folds and outer test folds never participate in preprocessing fitting or hyperparameter selection.
- For each hyperparameter combination, concatenate all inner validation predictions into inner OOF predictions and use a fixed threshold of 0.5.
- First require inner-OOF sensitivity >= 0.80, then rank candidates by specificity and balanced accuracy,
  ROC-AUC, and model parameter count; validation loss is used only for early stopping.
- Do not retrain a model on the complete outer training set.
- During the search, directly retain all inner-fold models associated with the selected hyperparameters together with their standardization parameters.
- These inner-fold models independently predict the outer test fold, and their predicted probabilities are averaged with equal weights;
  the mean probability is used as the unique outer-test prediction for each sample.
- Each outer test fold is used only once for final testing.
- No final full-data retraining is performed on all 135 participants.
- Final performance is calculated from the pooled OOF predictions obtained by concatenating the five outer test folds.
- The final pooled OOF classification threshold is determined using Youden's index.
- Only the final pooled OOF confusion matrix is saved; ROC curves and ROC-coordinate Excel files are not saved.

Usage
----
Check and read all data only (PyTorch is not required):
    python mmg_nested_cv_youden.py --check-data

Full nested five-fold evaluation:
    python -m pip install -r requirements.txt
    python mmg_nested_cv_youden.py

Quick pipeline test run:
    python mmg_nested_cv_youden.py --outer-splits 2 --inner-splits 2 --max-epochs 2 --patience 1
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import ParameterGrid, StratifiedKFold

warnings.filterwarnings("ignore")


SCRIPT_DIR = Path(__file__).resolve().parent
PATIENT_ID_COLUMN = "PatientID"
# This exact column name is retained to match the source Excel label file.
ANGLE_COLUMN = "主弯角度"
TIME_COLUMN = "Absolute_Time"
SENSOR_COLUMNS = tuple(f"MMG{index}" for index in range(1, 13))
EXPECTED_COLUMNS = (TIME_COLUMN, *SENSOR_COLUMNS)
EXPECTED_TIME_POINTS = 1000
EXPECTED_SENSORS = 12
ANGLE_THRESHOLD_DEGREES = 10.0
PROBABILITY_THRESHOLD = 0.5
MINIMUM_INNER_SENSITIVITY = 0.80

# Exhaustive grid search; CNN depth is also treated as a hyperparameter and selected from 2–4 layers.
PARAMETER_SPACE = {
    "cnn_layers": [2, 3, 4],
    "base_channels": [16, 32],
    "kernel_size": [3, 5],
    "adaptive_pool_bins": [1],
    "hidden_units": [32],
    "dropout": [0.2, 0.3],
    "learning_rate": [5e-4],
    "weight_decay": [1e-4],
    "batch_size": [16],
}

# Delay PyTorch imports so --check-data can still read and validate all data without PyTorch installed.
torch: Any = None
nn: Any = None
DataLoader: Any = None
TensorDataset: Any = None
plt: Any = None


@dataclass
class ChannelStandardizer:
    """Per-sensor preprocessing parameters fitted using the training fold only."""

    fill_values: np.ndarray
    means: np.ndarray
    scales: np.ndarray


@dataclass
class PreparedFold:
    X_train: np.ndarray
    y_train: np.ndarray
    X_valid: np.ndarray
    y_valid: np.ndarray
    standardizer: ChannelStandardizer
    train_indices: np.ndarray
    valid_indices: np.ndarray


@dataclass
class InnerModelMember:
    """One trained inner-fold model associated with the selected hyperparameters."""

    inner_fold: int
    model_state_dict: dict[str, Any]
    standardizer: ChannelStandardizer
    best_epoch: int
    validation_auc: float
    validation_loss: float
    seed: int
    train_indices: np.ndarray
    valid_indices: np.ndarray


def normalize_patient_id(value: Any) -> int:
    if pd.isna(value):
        raise ValueError("PatientID cannot be missing")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    text = str(value).strip()
    number = float(text)
    if not number.is_integer():
        raise ValueError(f"PatientID is not an integer: {value!r}")
    return int(number)


def patient_id_from_path(path: Path) -> int:
    if not re.fullmatch(r"\d+", path.stem):
        raise ValueError(f"MMG filename must be an integer PatientID: {path.name}")
    return int(path.stem)


def exact_duplicate_sensor_pairs(signals: np.ndarray) -> list[str]:
    duplicates: list[str] = []
    for left in range(EXPECTED_SENSORS):
        for right in range(left + 1, EXPECTED_SENSORS):
            if np.array_equal(signals[left], signals[right], equal_nan=True):
                duplicates.append(f"MMG{left + 1}=MMG{right + 1}")
    return duplicates


def read_one_mmg_file(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    patient_id = patient_id_from_path(path)
    frame = pd.read_excel(path, sheet_name=0)

    if frame.shape != (EXPECTED_TIME_POINTS, len(EXPECTED_COLUMNS)):
        raise ValueError(
            f"{path.name} should be {EXPECTED_TIME_POINTS}×{len(EXPECTED_COLUMNS)}, "
            f"actual {frame.shape[0]}×{frame.shape[1]}"
        )
    actual_columns = tuple(str(column).strip() for column in frame.columns)
    if actual_columns != EXPECTED_COLUMNS:
        raise ValueError(
            f"{path.name} has incorrect column names or column order.\n"
            f"Expected: {EXPECTED_COLUMNS}\nActual: {actual_columns}"
        )

    numeric = frame.apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=np.float64)
    invalid_mask = ~np.isfinite(values)
    if invalid_mask.any():
        bad_positions = np.argwhere(invalid_mask)
        examples = [
            f"row={int(row) + 2}, col={EXPECTED_COLUMNS[int(column)]}"
            for row, column in bad_positions[:10]
        ]
        raise ValueError(
            f"{path.name} contains {int(invalid_mask.sum())} missing/non-numeric/infinite values; "
            f"examples: {examples}"
        )

    time_values = values[:, 0]
    time_differences = np.diff(time_values)
    if not np.all(time_differences > 0):
        bad_count = int(np.sum(time_differences <= 0))
        raise ValueError(f"{path.name} time column is not strictly increasing; {bad_count} non-increasing interval(s) found")

    # The source table is arranged as (time, sensor), while PyTorch Conv1d expects (sensor, time).
    signals = values[:, 1:].T.astype(np.float32)
    if signals.shape != (EXPECTED_SENSORS, EXPECTED_TIME_POINTS):
        raise AssertionError(f"{path.name} has an invalid sensor matrix shape: {signals.shape}")

    channel_stds = np.std(signals, axis=1)
    zero_variance_channels = [
        SENSOR_COLUMNS[index]
        for index, value in enumerate(channel_stds)
        if value == 0.0
    ]
    if zero_variance_channels:
        raise ValueError(f"{path.name} contains constant-valued sensor channel(s): {zero_variance_channels}")

    qc = {
        PATIENT_ID_COLUMN: patient_id,
        "file_name": path.name,
        "n_time_points": int(signals.shape[1]),
        "n_sensors": int(signals.shape[0]),
        "time_start": float(time_values[0]),
        "time_end": float(time_values[-1]),
        "duration": float(time_values[-1] - time_values[0]),
        "median_dt": float(np.median(time_differences)),
        "min_dt": float(np.min(time_differences)),
        "max_dt": float(np.max(time_differences)),
        "approx_sampling_hz": float(1.0 / np.median(time_differences)),
        "signal_min": float(np.min(signals)),
        "signal_max": float(np.max(signals)),
        "signal_mean": float(np.mean(signals)),
        "signal_std": float(np.std(signals)),
        "exact_duplicate_sensor_pairs": ";".join(
            exact_duplicate_sensor_pairs(signals)
        ),
    }
    return signals, qc


def load_raw_dataset(
    data_dir: Path,
    information_path: Path,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Data directory not found: {data_dir}")
    if not information_path.is_file():
        raise FileNotFoundError(f"Label file not found: {information_path}")

    mmg_files = [
        path
        for path in data_dir.rglob("*.xlsx")
        if path.is_file() and not path.name.startswith("~$")
    ]
    if not mmg_files:
        raise FileNotFoundError(f"{data_dir} contains no .xlsx files")

    ids_and_paths = sorted(
        ((patient_id_from_path(path), path) for path in mmg_files),
        key=lambda item: item[0],
    )
    file_ids = [patient_id for patient_id, _ in ids_and_paths]
    if len(file_ids) != len(set(file_ids)):
        duplicates = sorted(
            patient_id
            for patient_id in set(file_ids)
            if file_ids.count(patient_id) > 1
        )
        raise ValueError(f"Duplicate PatientID files found in the data directory: {duplicates}")

    information = pd.read_excel(information_path, sheet_name=0)
    missing_columns = {PATIENT_ID_COLUMN, ANGLE_COLUMN} - set(information.columns)
    if missing_columns:
        raise KeyError(f"Label file is missing required column(s): {sorted(missing_columns)}")
    information = information.copy()
    information[PATIENT_ID_COLUMN] = information[PATIENT_ID_COLUMN].map(
        normalize_patient_id
    )
    information[ANGLE_COLUMN] = pd.to_numeric(
        information[ANGLE_COLUMN],
        errors="coerce",
    )
    if information[PATIENT_ID_COLUMN].duplicated().any():
        duplicates = information.loc[
            information[PATIENT_ID_COLUMN].duplicated(keep=False),
            PATIENT_ID_COLUMN,
        ].tolist()
        raise ValueError(f"Duplicate PatientID values found in the label file: {duplicates}")
    if information[ANGLE_COLUMN].isna().any():
        bad_ids = information.loc[
            information[ANGLE_COLUMN].isna(),
            PATIENT_ID_COLUMN,
        ].tolist()
        raise ValueError(f"The main curve angle is missing or non-numeric for the following samples: {bad_ids}")

    information_ids = set(information[PATIENT_ID_COLUMN].tolist())
    data_ids = set(file_ids)
    missing_data_ids = sorted(information_ids - data_ids)
    missing_label_ids = sorted(data_ids - information_ids)
    if missing_data_ids or missing_label_ids:
        raise ValueError(
            "PatientID mismatch: "
            f"present in labels but missing from data={missing_data_ids}; "
            f"present in data but missing from labels={missing_label_ids}"
        )

    information_by_id = information.set_index(PATIENT_ID_COLUMN, drop=False)
    signals_list: list[np.ndarray] = []
    metadata_rows: list[dict[str, Any]] = []

    for file_number, (patient_id, path) in enumerate(ids_and_paths, start=1):
        signals, qc = read_one_mmg_file(path)
        label_row = information_by_id.loc[patient_id]
        angle = float(label_row[ANGLE_COLUMN])
        qc.update(
            {
                ANGLE_COLUMN: angle,
                "label": int(angle >= ANGLE_THRESHOLD_DEGREES),
                "label_name": (
                    ">=10°" if angle >= ANGLE_THRESHOLD_DEGREES else "<10°"
                ),
                "read_order": file_number,
            }
        )
        signals_list.append(signals)
        metadata_rows.append(qc)

    X = np.stack(signals_list).astype(np.float32, copy=False)
    metadata = pd.DataFrame(metadata_rows)
    y = metadata["label"].to_numpy(dtype=np.int64)

    expected_shape = (
        len(ids_and_paths),
        EXPECTED_SENSORS,
        EXPECTED_TIME_POINTS,
    )
    if X.shape != expected_shape:
        raise AssertionError(f"Aggregated data shape should be {expected_shape}; actual {X.shape}")
    if not np.isfinite(X).all():
        raise AssertionError("The aggregated MMG tensor still contains non-finite values")
    if len(np.unique(y)) != 2:
        raise ValueError(f"Labels must contain both 0 and 1; actual labels are {np.unique(y).tolist()}")
    class_counts = np.bincount(y, minlength=2)
    if int(class_counts.min()) < 5:
        raise ValueError(
            f"Strict five-fold CV requires at least 5 participants in each class; current <10°={class_counts[0]}, "
            f">=10°={class_counts[1]}"
        )
    return metadata, X, y


def print_dataset_report(metadata: pd.DataFrame, X: np.ndarray) -> None:
    class_counts = metadata["label"].value_counts().sort_index()
    duplicate_rows = metadata.loc[
        metadata["exact_duplicate_sensor_pairs"].astype(str).str.len() > 0,
        [PATIENT_ID_COLUMN, "exact_duplicate_sensor_pairs"],
    ]

    print("=" * 80)
    print("Raw MMG Data Check")
    print("=" * 80)
    print(f"Files/samples: {len(metadata)}")
    print(f"Full tensor: {X.shape} = (samples, sensors, time points)")
    print(f"<10°: {int(class_counts.get(0, 0))}")
    print(f">=10°: {int(class_counts.get(1, 0))}")
    print(f"Non-finite values: {int((~np.isfinite(X)).sum())}")
    print(
        "Median sampling-interval range: "
        f"{metadata['median_dt'].min():.6f} ~ {metadata['median_dt'].max():.6f} s"
    )
    print(
        "Approximate sampling-rate range: "
        f"{metadata['approx_sampling_hz'].min():.2f} ~ "
        f"{metadata['approx_sampling_hz'].max():.2f} Hz"
    )
    if not duplicate_rows.empty:
        print("\nData quality warning: the following files contain exactly duplicated sensor channels:")
        print(duplicate_rows.to_string(index=False))
    print(
        "\nAbsolute_Time is used only for quality control and is not used as an input feature; "
        f"the CNN input is  {EXPECTED_SENSORS}×{EXPECTED_TIME_POINTS}  MMG signal."
    )


def save_data_manifest(output_dir: Path, metadata: pd.DataFrame) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "raw_mmg_data_manifest.csv"
    metadata.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def require_torch() -> None:
    global torch, nn, DataLoader, TensorDataset
    if torch is not None:
        return
    try:
        import torch as imported_torch
        import torch.nn as imported_nn
        from torch.utils.data import DataLoader as ImportedDataLoader
        from torch.utils.data import TensorDataset as ImportedTensorDataset
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Full training requires PyTorch. Please run:\n"
            "  python -m pip install -r requirements.txt\n"
            f"Original error: {exc}"
        ) from exc
    torch = imported_torch
    nn = imported_nn
    DataLoader = ImportedDataLoader
    TensorDataset = ImportedTensorDataset


def require_matplotlib() -> None:
    global plt
    if plt is not None:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as imported_plt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Generating the confusion matrix requires Matplotlib. Please run:\n"
            "  python -m pip install -r requirements.txt\n"
            f"Original error: {exc}"
        ) from exc
    plt = imported_plt


def select_device(requested: str) -> Any:
    requested = requested.lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but the current PyTorch installation cannot detect an available CUDA device")
    return torch.device(requested)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, TypeError):
        pass


def fit_channel_standardizer(
    X_train_raw: np.ndarray,
) -> tuple[ChannelStandardizer, np.ndarray]:
    if X_train_raw.ndim != 3 or X_train_raw.shape[1:] != (
        EXPECTED_SENSORS,
        EXPECTED_TIME_POINTS,
    ):
        raise ValueError(f"Invalid training tensor shape: {X_train_raw.shape}")

    filled = X_train_raw.astype(np.float64, copy=True)
    fill_values = np.empty(EXPECTED_SENSORS, dtype=np.float64)
    for channel in range(EXPECTED_SENSORS):
        channel_values = filled[:, channel, :]
        finite_values = channel_values[np.isfinite(channel_values)]
        if finite_values.size == 0:
            raise ValueError(f"{SENSOR_COLUMNS[channel]}  is entirely invalid in the training fold")
        fill_value = float(np.median(finite_values))
        fill_values[channel] = fill_value
        invalid = ~np.isfinite(channel_values)
        if invalid.any():
            channel_values[invalid] = fill_value

    means = np.mean(filled, axis=(0, 2))
    scales = np.std(filled, axis=(0, 2))
    scales = np.where(scales < 1e-8, 1.0, scales)
    standardizer = ChannelStandardizer(
        fill_values=fill_values,
        means=means,
        scales=scales,
    )
    transformed = transform_channel_standardizer(X_train_raw, standardizer)
    return standardizer, transformed


def transform_channel_standardizer(
    X_raw: np.ndarray,
    standardizer: ChannelStandardizer,
) -> np.ndarray:
    transformed = X_raw.astype(np.float64, copy=True)
    for channel in range(EXPECTED_SENSORS):
        channel_values = transformed[:, channel, :]
        invalid = ~np.isfinite(channel_values)
        if invalid.any():
            channel_values[invalid] = standardizer.fill_values[channel]
        channel_values -= standardizer.means[channel]
        channel_values /= standardizer.scales[channel]
    return transformed.astype(np.float32)


def normalize_params(params: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, np.integer):
            result[key] = int(value)
        elif isinstance(value, np.floating):
            result[key] = float(value)
        else:
            result[key] = value
    return result


def build_model(params: dict[str, Any]) -> Any:
    cnn_layers = int(params["cnn_layers"])
    base_channels = int(params["base_channels"])
    kernel_size = int(params["kernel_size"])
    adaptive_pool_bins = int(params["adaptive_pool_bins"])
    hidden_units = int(params["hidden_units"])
    dropout = float(params["dropout"])
    padding = kernel_size // 2

    if cnn_layers not in (2, 3, 4):
        raise ValueError(
            f"cnn_layers must be 2, 3, or 4; actual value:  {cnn_layers}"
        )

    class VariableDepthCNNWithTwoFC(nn.Module):
        def __init__(self) -> None:
            super().__init__()

            feature_layers: list[Any] = []
            in_channels = EXPECTED_SENSORS
            out_channels = base_channels

            for layer_index in range(cnn_layers):
                # Increase channel width as base_channels, 2*base_channels, 4*base_channels, ...
                out_channels = base_channels * (2 ** layer_index)
                feature_layers.extend(
                    [
                        nn.Conv1d(
                            in_channels,
                            out_channels,
                            kernel_size=kernel_size,
                            padding=padding,
                        ),
                        nn.BatchNorm1d(out_channels),
                        nn.ReLU(),
                    ]
                )

                # Apply standard max pooling to the first N-1 layers and adaptive average pooling to the final layer.
                if layer_index < cnn_layers - 1:
                    feature_layers.append(nn.MaxPool1d(kernel_size=4))
                else:
                    feature_layers.append(
                        nn.AdaptiveAvgPool1d(adaptive_pool_bins)
                    )

                feature_layers.append(nn.Dropout(dropout))
                in_channels = out_channels

            self.features = nn.Sequential(*feature_layers)
            self.classifier = nn.Sequential(
                # Fully connected layer 1
                nn.Flatten(),
                nn.Linear(
                    out_channels * adaptive_pool_bins,
                    hidden_units,
                ),
                nn.ReLU(),
                nn.Dropout(dropout),
                # Fully connected layer 2 (output layer)
                nn.Linear(hidden_units, 1),
            )

        def forward(self, inputs: Any) -> Any:
            return self.classifier(self.features(inputs)).squeeze(1)

    model = VariableDepthCNNWithTwoFC()
    conv_count = sum(
        isinstance(layer, nn.Conv1d) for layer in model.modules()
    )
    linear_count = sum(
        isinstance(layer, nn.Linear) for layer in model.modules()
    )
    if conv_count != cnn_layers or linear_count != 2:
        raise AssertionError(
            f"The model should contain  {cnn_layers}  Conv1d layers + 2 Linear layers; "
            f"actual {conv_count}+{linear_count}"
        )
    return model


def positive_class_weight(y_train: np.ndarray, device: Any) -> Any:
    negative_count = int(np.sum(y_train == 0))
    positive_count = int(np.sum(y_train == 1))
    if negative_count == 0 or positive_count == 0:
        raise ValueError("The training fold must contain both classes")
    return torch.tensor(
        [negative_count / positive_count],
        dtype=torch.float32,
        device=device,
    )


def make_training_loader(
    X_train: np.ndarray,
    y_train: np.ndarray,
    batch_size: int,
    seed: int,
) -> Any:
    dataset = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32, copy=False)),
        torch.from_numpy(y_train.astype(np.float32, copy=False)),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        num_workers=0,
        generator=generator,
        drop_last=False,
    )


def predict_probabilities(model: Any, X: np.ndarray, device: Any) -> np.ndarray:
    model.eval()
    tensor = torch.from_numpy(X.astype(np.float32, copy=False)).to(device)
    with torch.no_grad():
        probabilities = torch.sigmoid(model(tensor)).detach().cpu().numpy()
    return probabilities.astype(np.float64, copy=False)


def train_with_validation(
    fold: PreparedFold,
    params: dict[str, Any],
    max_epochs: int,
    patience: int,
    seed: int,
    device: Any,
) -> tuple[Any, int, float]:
    set_global_seed(seed)
    model = build_model(params).to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=positive_class_weight(fold.y_train, device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    loader = make_training_loader(
        fold.X_train,
        fold.y_train,
        int(params["batch_size"]),
        seed,
    )
    X_valid_tensor = torch.from_numpy(fold.X_valid).to(device)
    y_valid_tensor = torch.from_numpy(
        fold.y_valid.astype(np.float32, copy=False)
    ).to(device)

    best_state: dict[str, Any] | None = None
    best_valid_loss = float("inf")
    best_epoch = 1
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch_X, batch_y in loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            valid_loss = float(
                criterion(model(X_valid_tensor), y_valid_tensor).item()
            )
        if valid_loss < best_valid_loss - 1e-6:
            best_valid_loss = valid_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model state")
    model.load_state_dict(best_state)
    model.to(device)
    return model, best_epoch, best_valid_loss


def prepare_inner_folds(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[PreparedFold]:
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    prepared: list[PreparedFold] = []
    for train_indices, valid_indices in splitter.split(X_train_raw, y_train):
        standardizer, X_inner_train = fit_channel_standardizer(
            X_train_raw[train_indices]
        )
        X_inner_valid = transform_channel_standardizer(
            X_train_raw[valid_indices],
            standardizer,
        )
        prepared.append(
            PreparedFold(
                X_train=X_inner_train,
                y_train=y_train[train_indices],
                X_valid=X_inner_valid,
                y_valid=y_train[valid_indices],
                standardizer=standardizer,
                train_indices=train_indices.copy(),
                valid_indices=valid_indices.copy(),
            )
        )
    return prepared


def safe_roc_auc(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, probabilities))


def find_youden_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    """
    Compute Youden's index = TPR - FPR from the continuous pooled OOF probabilities,
    and return the finite threshold that maximizes Youden's index.

    This threshold is used only for the final pooled OOF results;
    inner hyperparameter selection retains the original fixed threshold of 0.5.
    """
    if len(np.unique(y_true)) < 2:
        raise ValueError("Computing the Youden threshold requires y_true to contain both classes 0 and 1")

    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        y_true,
        probabilities,
    )
    youden_index = true_positive_rate - false_positive_rate

    finite_mask = np.isfinite(thresholds)
    if not finite_mask.any():
        raise RuntimeError("No finite ROC threshold is available for computing the Youden threshold")

    finite_indices = np.flatnonzero(finite_mask)
    best_local_index = int(np.argmax(youden_index[finite_mask]))
    best_index = int(finite_indices[best_local_index])
    return float(thresholds[best_index])


def build_parameter_grid() -> list[dict[str, Any]]:
    """Generate the complete deterministic candidate grid shared by all outer folds."""

    return [
        normalize_params(params)
        for params in ParameterGrid(PARAMETER_SPACE)
    ]


def count_trainable_parameters(params: dict[str, Any]) -> int:
    model = build_model(params)
    parameter_count = int(
        sum(parameter.numel() for parameter in model.parameters())
    )
    del model
    return parameter_count


def hyperparameter_selection_key(
    inner_oof_metrics: dict[str, float | int],
    *,
    parameter_count: int,
    std_inner_auc: float,
    mean_valid_loss: float,
    trial_number: int,
) -> tuple[float | int, ...]:
    """
    Return a ranking key for which smaller values are better.

    When the sensitivity constraint is satisfied:
        specificity -> balanced accuracy -> AUC -> parameter count -> AUC standard deviation -> validation loss
    If no candidate satisfies the constraint, prioritize the candidate closest to it (highest sensitivity).
    """

    sensitivity = float(inner_oof_metrics["sensitivity_recall"])
    specificity = float(inner_oof_metrics["specificity"])
    balanced_accuracy = float(
        inner_oof_metrics["balanced_accuracy"]
    )
    roc_auc = float(inner_oof_metrics["roc_auc"])

    def descending(value: float) -> float:
        return -value if np.isfinite(value) else float("inf")

    std_auc_key = (
        std_inner_auc
        if np.isfinite(std_inner_auc)
        else float("inf")
    )
    valid_loss_key = (
        mean_valid_loss
        if np.isfinite(mean_valid_loss)
        else float("inf")
    )
    if sensitivity >= MINIMUM_INNER_SENSITIVITY:
        return (
            0,
            descending(specificity),
            descending(balanced_accuracy),
            descending(roc_auc),
            parameter_count,
            std_auc_key,
            valid_loss_key,
            trial_number,
        )
    return (
        1,
        descending(sensitivity),
        descending(specificity),
        descending(balanced_accuracy),
        descending(roc_auc),
        parameter_count,
        std_auc_key,
        trial_number,
    )


def tune_hyperparameters(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    *,
    search_name: str,
    n_splits: int,
    candidates: list[dict[str, Any]],
    max_epochs: int,
    patience: int,
    seed: int,
    device: Any,
) -> tuple[
    dict[str, Any],
    int,
    pd.DataFrame,
    list[InnerModelMember],
]:
    minimum_class_count = int(np.bincount(y_train, minlength=2).min())
    if minimum_class_count < n_splits:
        raise ValueError(
            f"{search_name} inner {n_splits} -fold CV is infeasible: "
            f"the minority class contains only  {minimum_class_count}  participants"
        )
    prepared_folds = prepare_inner_folds(
        X_train_raw,
        y_train,
        n_splits=n_splits,
        seed=seed,
    )

    trial_rows: list[dict[str, Any]] = []
    retained_members: list[InnerModelMember] | None = None
    retained_selection_key: tuple[float | int, ...] | None = None
    retained_trial_number: int | None = None

    for trial_number, params in enumerate(candidates, start=1):
        fold_aucs: list[float] = []
        fold_epochs: list[int] = []
        fold_valid_losses: list[float] = []
        candidate_members: list[InnerModelMember] = []
        inner_oof_probabilities = np.full(
            len(y_train),
            np.nan,
            dtype=np.float64,
        )

        for inner_fold, fold in enumerate(prepared_folds, start=1):
            model_seed = seed + trial_number * 100 + inner_fold
            model, best_epoch, valid_loss = train_with_validation(
                fold=fold,
                params=params,
                max_epochs=max_epochs,
                patience=patience,
                seed=model_seed,
                device=device,
            )
            probabilities = predict_probabilities(model, fold.X_valid, device)
            inner_oof_probabilities[
                fold.valid_indices
            ] = probabilities
            validation_auc = safe_roc_auc(fold.y_valid, probabilities)
            fold_aucs.append(validation_auc)
            fold_epochs.append(best_epoch)
            fold_valid_losses.append(valid_loss)
            candidate_members.append(
                InnerModelMember(
                    inner_fold=inner_fold,
                    model_state_dict=cpu_state_dict(model),
                    standardizer=fold.standardizer,
                    best_epoch=best_epoch,
                    validation_auc=validation_auc,
                    validation_loss=valid_loss,
                    seed=model_seed,
                    train_indices=fold.train_indices.copy(),
                    valid_indices=fold.valid_indices.copy(),
                )
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if np.isnan(inner_oof_probabilities).any():
            raise AssertionError(
                f"{search_name} trial {trial_number}  has incomplete inner OOF predictions"
            )
        mean_auc = float(np.nanmean(fold_aucs))
        std_auc = float(np.nanstd(fold_aucs, ddof=1))
        mean_valid_loss = float(np.mean(fold_valid_losses))
        inner_oof_metrics = calculate_metrics(
            y_train,
            inner_oof_probabilities,
            probability_threshold=PROBABILITY_THRESHOLD,
        )
        parameter_count = count_trainable_parameters(params)
        meets_sensitivity_constraint = bool(
            float(inner_oof_metrics["sensitivity_recall"])
            >= MINIMUM_INNER_SENSITIVITY
        )
        selection_key = hyperparameter_selection_key(
            inner_oof_metrics,
            parameter_count=parameter_count,
            std_inner_auc=std_auc,
            mean_valid_loss=mean_valid_loss,
            trial_number=trial_number,
        )
        if (
            retained_selection_key is None
            or selection_key < retained_selection_key
        ):
            retained_selection_key = selection_key
            retained_trial_number = trial_number
            retained_members = candidate_members

        row: dict[str, Any] = {
            "search_name": search_name,
            "trial": trial_number,
            **params,
            "mean_inner_auc": mean_auc,
            "std_inner_auc": std_auc,
            "inner_oof_roc_auc": inner_oof_metrics["roc_auc"],
            "inner_oof_accuracy": inner_oof_metrics["accuracy"],
            "inner_oof_balanced_accuracy": inner_oof_metrics[
                "balanced_accuracy"
            ],
            "inner_oof_sensitivity": inner_oof_metrics[
                "sensitivity_recall"
            ],
            "inner_oof_specificity": inner_oof_metrics["specificity"],
            "inner_oof_tn": inner_oof_metrics["tn"],
            "inner_oof_fp": inner_oof_metrics["fp"],
            "inner_oof_fn": inner_oof_metrics["fn"],
            "inner_oof_tp": inner_oof_metrics["tp"],
            "minimum_required_inner_oof_sensitivity": (
                MINIMUM_INNER_SENSITIVITY
            ),
            "meets_sensitivity_constraint": (
                meets_sensitivity_constraint
            ),
            "trainable_parameter_count": parameter_count,
            "median_best_epoch": int(
                max(1, round(float(np.median(fold_epochs))))
            ),
            "mean_best_valid_loss": mean_valid_loss,
        }
        for fold_number, (auc, epoch) in enumerate(
            zip(fold_aucs, fold_epochs),
            start=1,
        ):
            row[f"inner_fold_{fold_number}_auc"] = auc
            row[f"inner_fold_{fold_number}_best_epoch"] = epoch
        trial_rows.append(row)
        print(
            f"  {search_name} trial {trial_number:02d}/{len(candidates):02d}: "
            f"OOF Sens={float(inner_oof_metrics['sensitivity_recall']):.4f}, "
            f"Spec={float(inner_oof_metrics['specificity']):.4f}, "
            f"BAcc={float(inner_oof_metrics['balanced_accuracy']):.4f}, "
            f"AUC={float(inner_oof_metrics['roc_auc']):.4f}, "
            f"median epoch={row['median_best_epoch']}, "
            f"params={json.dumps(params, ensure_ascii=False)}"
        )

    trials = pd.DataFrame(trial_rows)
    if retained_trial_number is None or retained_members is None:
        raise RuntimeError(f"{search_name}  failed to select a valid hyperparameter combination")
    selected_indices = trials.index[
        trials["trial"].astype(int) == retained_trial_number
    ].tolist()
    if len(selected_indices) != 1:
        raise AssertionError(
            f"{search_name}  selected-trial lookup is inconsistent: {selected_indices}"
        )
    best_index = selected_indices[0]
    best_row = trials.loc[best_index]
    if not bool(best_row["meets_sensitivity_constraint"]):
        print(
            f"  [WARNING] {search_name} no candidate reached the inner-OOF "
            f"sensitivity {MINIMUM_INNER_SENSITIVITY:.2f}; "
            "falling back to the candidate with the highest sensitivity."
        )
    print(
        f"  {search_name} selected trial {retained_trial_number:02d}: "
        f"OOF Sens={float(best_row['inner_oof_sensitivity']):.4f}, "
        f"Spec={float(best_row['inner_oof_specificity']):.4f}, "
        f"BAcc={float(best_row['inner_oof_balanced_accuracy']):.4f}, "
        f"AUC={float(best_row['inner_oof_roc_auc']):.4f}"
    )
    best_params = {
        key: normalize_params({key: best_row[key]})[key]
        for key in PARAMETER_SPACE
    }
    best_epoch = int(best_row["median_best_epoch"])
    trials["selected"] = False
    trials.loc[best_index, "selected"] = True
    selected_trial_number = int(best_row["trial"])
    if (
        retained_members is None
        or retained_trial_number != selected_trial_number
        or len(retained_members) != n_splits
    ):
        raise AssertionError(
            f"{search_name}  failed to retain the  {n_splits}  selected inner-fold models"
        )
    return best_params, best_epoch, trials, retained_members


def calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    probability_threshold: float = PROBABILITY_THRESHOLD,
) -> dict[str, float | int]:
    predictions = (probabilities >= probability_threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    return {
        "n_samples": int(len(y_true)),
        "n_low_angle": int(np.sum(y_true == 0)),
        "n_high_angle": int(np.sum(y_true == 1)),
        "roc_auc": safe_roc_auc(y_true, probabilities),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "sensitivity_recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def cpu_state_dict(model: Any) -> dict[str, Any]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def predict_inner_ensemble(
    members: list[InnerModelMember],
    params: dict[str, Any],
    X_test_raw: np.ndarray,
    device: Any,
) -> np.ndarray:
    """Predict with the trained inner-fold models and return a (n_samples, n_members) probability matrix."""

    if not members:
        raise ValueError("The inner-model ensemble cannot be empty")
    member_probabilities = np.empty(
        (len(X_test_raw), len(members)),
        dtype=np.float64,
    )
    for column, member in enumerate(members):
        X_test = transform_channel_standardizer(
            X_test_raw,
            member.standardizer,
        )
        model = build_model(params)
        model.load_state_dict(member.model_state_dict)
        model.to(device)
        member_probabilities[:, column] = predict_probabilities(
            model,
            X_test,
            device,
        )
        del model, X_test
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return member_probabilities


def standardizer_payload(
    standardizer: ChannelStandardizer,
) -> dict[str, np.ndarray]:
    return {
        "channel_fill_values": standardizer.fill_values.astype(np.float32),
        "channel_means": standardizer.means.astype(np.float32),
        "channel_scales": standardizer.scales.astype(np.float32),
    }


def save_ensemble_checkpoint(
    path: Path,
    members: list[InnerModelMember],
    params: dict[str, Any],
    metadata: pd.DataFrame,
    outer_train_indices: np.ndarray,
    extra_metadata: dict[str, Any],
) -> None:
    checkpoint = {
        "model_params": params,
        "ensemble_members": [
            {
                "inner_fold": member.inner_fold,
                "model_state_dict": member.model_state_dict,
                "best_epoch": member.best_epoch,
                "validation_auc": member.validation_auc,
                "validation_loss": member.validation_loss,
                "seed": member.seed,
                "preprocessing": standardizer_payload(
                    member.standardizer
                ),
                "train_patient_ids": metadata.iloc[
                    outer_train_indices[member.train_indices]
                ][PATIENT_ID_COLUMN].tolist(),
                "validation_patient_ids": metadata.iloc[
                    outer_train_indices[member.valid_indices]
                ][PATIENT_ID_COLUMN].tolist(),
            }
            for member in members
        ],
        "ensemble_probability_aggregation": "unweighted_arithmetic_mean",
        "outer_refit_performed": False,
        "input": {
            "shape": [EXPECTED_SENSORS, EXPECTED_TIME_POINTS],
            "sensor_columns": list(SENSOR_COLUMNS),
            "time_column": TIME_COLUMN,
            "time_column_used_as_feature": False,
        },
        "architecture": {
            "conv1d_layers": int(params["cnn_layers"]),
            "linear_layers": 2,
            "base_channels": int(params["base_channels"]),
            "kernel_size": int(params["kernel_size"]),
            "adaptive_pool_bins": int(params["adaptive_pool_bins"]),
        },
        "label_definition": {
            "0": f"main curve angle < {ANGLE_THRESHOLD_DEGREES:g}°",
            "1": f"main curve angle >= {ANGLE_THRESHOLD_DEGREES:g}°",
            "probability_threshold": PROBABILITY_THRESHOLD,
        },
        "metadata": extra_metadata,
    }
    torch.save(checkpoint, path)


def run_nested_cv(
    metadata: pd.DataFrame,
    X_raw: np.ndarray,
    y: np.ndarray,
    *,
    output_dir: Path,
    outer_splits: int,
    inner_splits: int,
    max_epochs: int,
    patience: int,
    seed: int,
    device: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    minimum_class_count = int(np.bincount(y, minlength=2).min())
    if minimum_class_count < outer_splits:
        raise ValueError(
            f"outer {outer_splits} -fold CV is infeasible: the minority class contains only  {minimum_class_count}  participants"
        )
    outer_cv = StratifiedKFold(
        n_splits=outer_splits,
        shuffle=True,
        random_state=seed,
    )
    fixed_candidates = build_parameter_grid()
    print(
        f"Exhaustive grid search: evaluate  {len(fixed_candidates)}  hyperparameter combinations per outer fold; "
        f"each combination uses inner {inner_splits} -fold training."
    )
    oof_probabilities = np.full(len(y), np.nan, dtype=np.float64)
    oof_member_probabilities = np.full(
        (len(y), inner_splits),
        np.nan,
        dtype=np.float64,
    )
    oof_fold = np.zeros(len(y), dtype=np.int64)
    fold_rows: list[dict[str, Any]] = []
    search_frames: list[pd.DataFrame] = []

    for outer_fold, (train_indices, test_indices) in enumerate(
        outer_cv.split(X_raw, y),
        start=1,
    ):
        print("\n" + "=" * 80)
        print(f"outer Fold {outer_fold}/{outer_splits}")
        print("=" * 80)
        X_train_raw = X_raw[train_indices]
        X_test_raw = X_raw[test_indices]
        y_train = y[train_indices]
        y_test = y[test_indices]
        fold_seed = seed + outer_fold * 10_000

        (
            best_params,
            selected_median_epoch,
            trials,
            selected_members,
        ) = tune_hyperparameters(
            X_train_raw,
            y_train,
            search_name=f"outer_fold_{outer_fold}",
            n_splits=inner_splits,
            candidates=fixed_candidates,
            max_epochs=max_epochs,
            patience=patience,
            seed=fold_seed,
            device=device,
        )
        search_frames.append(trials)
        selected_inner_row = trials.loc[trials["selected"]].iloc[0]

        # No refitting: directly use the selected inner-fold models retained during hyperparameter search.
        member_probabilities = predict_inner_ensemble(
            members=selected_members,
            params=best_params,
            X_test_raw=X_test_raw,
            device=device,
        )
        probabilities = np.mean(member_probabilities, axis=1)
        oof_probabilities[test_indices] = probabilities
        oof_member_probabilities[test_indices, :] = member_probabilities
        oof_fold[test_indices] = outer_fold
        metrics = calculate_metrics(y_test, probabilities)
        fold_rows.append(
            {
                "outer_fold": outer_fold,
                **metrics,
                "outer_refit_performed": False,
                "ensemble_size": len(selected_members),
                "selected_inner_oof_sensitivity": float(
                    selected_inner_row["inner_oof_sensitivity"]
                ),
                "selected_inner_oof_specificity": float(
                    selected_inner_row["inner_oof_specificity"]
                ),
                "selected_inner_oof_balanced_accuracy": float(
                    selected_inner_row["inner_oof_balanced_accuracy"]
                ),
                "selected_inner_oof_roc_auc": float(
                    selected_inner_row["inner_oof_roc_auc"]
                ),
                "selected_meets_sensitivity_constraint": bool(
                    selected_inner_row[
                        "meets_sensitivity_constraint"
                    ]
                ),
                "selected_median_best_epoch": selected_median_epoch,
                "member_best_epochs_json": json.dumps(
                    [member.best_epoch for member in selected_members]
                ),
                "member_validation_aucs_json": json.dumps(
                    [
                        member.validation_auc
                        for member in selected_members
                    ]
                ),
                "best_params_json": json.dumps(
                    best_params,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
        )
        save_ensemble_checkpoint(
            path=(
                output_dir
                / f"outer_fold_{outer_fold}_inner_ensemble.pt"
            ),
            members=selected_members,
            params=best_params,
            metadata=metadata,
            outer_train_indices=train_indices,
            extra_metadata={
                "model_role": "selected_inner_cv_ensemble",
                "outer_fold": outer_fold,
                "outer_refit_performed": False,
                "hyperparameter_selection": {
                    "minimum_inner_oof_sensitivity": (
                        MINIMUM_INNER_SENSITIVITY
                    ),
                    "selected_inner_oof_sensitivity": float(
                        selected_inner_row["inner_oof_sensitivity"]
                    ),
                    "selected_inner_oof_specificity": float(
                        selected_inner_row["inner_oof_specificity"]
                    ),
                    "selected_inner_oof_balanced_accuracy": float(
                        selected_inner_row[
                            "inner_oof_balanced_accuracy"
                        ]
                    ),
                    "selected_inner_oof_roc_auc": float(
                        selected_inner_row["inner_oof_roc_auc"]
                    ),
                },
                "outer_train_patient_ids": metadata.iloc[train_indices][
                    PATIENT_ID_COLUMN
                ].tolist(),
                "outer_test_patient_ids": metadata.iloc[test_indices][
                    PATIENT_ID_COLUMN
                ].tolist(),
            },
        )
        print(
            f"outer Fold {outer_fold}: AUC={metrics['roc_auc']:.4f}, "
            f"Balanced ACC={metrics['balanced_accuracy']:.4f}, "
            f"Sensitivity={metrics['sensitivity_recall']:.4f}, "
            f"Specificity={metrics['specificity']:.4f}"
        )
        del selected_members, member_probabilities
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if (
        np.isnan(oof_probabilities).any()
        or np.isnan(oof_member_probabilities).any()
        or np.any(oof_fold == 0)
    ):
        raise AssertionError("Outer cross-validation did not cover all samples")

    predictions = metadata[
        [PATIENT_ID_COLUMN, ANGLE_COLUMN, "label", "label_name"]
    ].copy()
    predictions["outer_fold"] = oof_fold
    for inner_member in range(inner_splits):
        predictions[
            f"inner_model_{inner_member + 1}_probability_ge_10deg"
        ] = oof_member_probabilities[:, inner_member]
    predictions["probability_ge_10deg"] = oof_probabilities
    predictions["probability_std_across_inner_models"] = np.std(
        oof_member_probabilities,
        axis=1,
        ddof=0,
    )
    # Determine the final pooled OOF classification threshold using Youden's index.
    # Inner hyperparameter tuning and model selection continue to use the original fixed 0.5 threshold.
    final_youden_threshold = find_youden_threshold(y, oof_probabilities)
    predictions["predicted_label"] = (
        oof_probabilities >= final_youden_threshold
    ).astype(np.int64)
    predictions["prediction_name"] = np.where(
        predictions["predicted_label"].to_numpy() == 1,
        ">=10°",
        "<10°",
    )
    predictions["final_youden_threshold"] = final_youden_threshold
    fold_results = pd.DataFrame(fold_rows)
    search_results = pd.concat(search_frames, ignore_index=True)
    metric_columns = (
        "roc_auc",
        "pr_auc",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "sensitivity_recall",
        "specificity",
        "f1",
    )
    summary: dict[str, Any] = {
        "n_samples": int(len(y)),
        "n_low_angle": int(np.sum(y == 0)),
        "n_high_angle": int(np.sum(y == 1)),
        "raw_input_shape_per_sample": [
            EXPECTED_SENSORS,
            EXPECTED_TIME_POINTS,
        ],
        "angle_threshold_degrees": ANGLE_THRESHOLD_DEGREES,
        "final_youden_threshold": final_youden_threshold,
        "final_threshold_method": (
            "maximize Youden index (TPR - FPR) on pooled OOF probabilities"
        ),
        "architecture": "2~4 Conv1d + 2 Linear; cnn_layers selected by inner CV",
        "outer_prediction_method": (
            "unweighted arithmetic mean of the selected hyperparameter's "
            f"{inner_splits} already-trained inner-fold models"
        ),
        "models_per_outer_test_fold": inner_splits,
        "each_model_training_fraction_of_outer_training_fold": (
            (inner_splits - 1) / inner_splits
        ),
        "outer_refit_performed": False,
        "final_full_data_training_performed": False,
        "outer_splits": outer_splits,
        "inner_splits": inner_splits,
        "hyperparameter_search_strategy": "exhaustive_grid",
        "hyperparameter_combinations_per_search": len(fixed_candidates),
        "hyperparameter_selection_rule": [
            (
                "require pooled inner-OOF sensitivity >= "
                f"{MINIMUM_INNER_SENSITIVITY:.2f}"
            ),
            "maximize pooled inner-OOF specificity",
            "maximize pooled inner-OOF balanced accuracy",
            "maximize pooled inner-OOF ROC-AUC",
            "minimize trainable parameter count",
            "minimize inner-fold ROC-AUC standard deviation",
            "minimize mean best validation loss",
        ],
        "inner_oof_selection_probability_threshold": (
            PROBABILITY_THRESHOLD
        ),
        "minimum_inner_oof_sensitivity": MINIMUM_INNER_SENSITIVITY,
        "fixed_parameter_candidates": fixed_candidates,
        "max_epochs": max_epochs,
        "patience": patience,
        "seed": seed,
        "device": str(device),
        "oof_metrics": calculate_metrics(
            y,
            oof_probabilities,
            probability_threshold=final_youden_threshold,
        ),
        "outer_fold_mean": {
            column: float(fold_results[column].mean())
            for column in metric_columns
        },
        "outer_fold_std": {
            column: float(fold_results[column].std(ddof=1))
            for column in metric_columns
        },
    }
    return fold_results, predictions, search_results, summary


def draw_confusion_matrix(
    axis: Any,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    probability_threshold: float,
    title: str,
) -> None:
    """Draw a confusion matrix using the specified classification threshold."""
    predictions = (probabilities >= probability_threshold).astype(np.int64)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    axis.figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["<10 deg", ">=10 deg"],
        yticklabels=["<10 deg", ">=10 deg"],
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )
    text_threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > text_threshold else "black",
                fontsize=12,
                fontweight="bold",
            )


def save_final_confusion_matrix(
    predictions: pd.DataFrame,
    output_dir: Path,
    probability_threshold: float,
) -> Path:
    """Save only the final pooled OOF confusion matrix; do not save ROC curves."""
    require_matplotlib()
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    y_true = predictions["label"].to_numpy(dtype=np.int64)
    probabilities = predictions["probability_ge_10deg"].to_numpy(
        dtype=np.float64
    )

    figure, axis = plt.subplots(figsize=(5.8, 5.0))
    draw_confusion_matrix(
        axis=axis,
        y_true=y_true,
        probabilities=probabilities,
        probability_threshold=probability_threshold,
        title="Overall OOF confusion matrix",
    )
    figure.tight_layout()
    confusion_path = plot_dir / "overall_oof_confusion_matrix.png"
    figure.savefig(confusion_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return confusion_path


def json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot JSON-serialize value of type: {type(value).__name__}")


def save_results(
    output_dir: Path,
    fold_results: pd.DataFrame,
    predictions: pd.DataFrame,
    search_results: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    """Save numerical results without generating ROC curves or ROC-coordinate Excel files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_results.to_csv(
        output_dir / "outer_fold_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predictions.to_csv(
        output_dir / "oof_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    search_results.to_csv(
        output_dir / "outer_inner_search_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read data/*.xlsx MMG sequences and perform <10° / >=10° "
            "nested five-fold classification using a variable-depth 2–4 layer "
            "CNN + 2 fully connected layers."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=SCRIPT_DIR / "data",
    )
    parser.add_argument(
        "--information",
        type=Path,
        default=SCRIPT_DIR / "information_processed.xlsx",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            SCRIPT_DIR / "outputs"
        ),
    )
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Read and strictly validate all raw files without starting training",
    )
    return parser.parse_args()


def validate_arguments(args: argparse.Namespace) -> None:
    if args.outer_splits < 2 or args.inner_splits < 2:
        raise ValueError("The number of outer and inner folds must be >= 2")
    if args.max_epochs < 1:
        raise ValueError("--max-epochs must be >= 1")
    if args.patience < 1:
        raise ValueError("--patience must be >= 1")


def main() -> None:
    args = parse_arguments()
    validate_arguments(args)
    start_time = time.time()
    output_dir = args.output_dir.resolve()

    metadata, X_raw, y = load_raw_dataset(
        data_dir=args.data_dir.resolve(),
        information_path=args.information.resolve(),
    )
    print_dataset_report(metadata, X_raw)
    manifest_path = save_data_manifest(output_dir, metadata)
    print(f"\nData manifest saved: {manifest_path}")

    if args.check_data:
        print("All raw data were read and validated successfully; training was not started in --check-data mode.")
        return

    require_torch()
    require_matplotlib()
    device = select_device(args.device)
    thread_count = max(1, min(4, os.cpu_count() or 1))
    torch.set_num_threads(thread_count)
    print(f"PyTorch version: {torch.__version__}")
    print(f"Training device: {device}")
    print(f"PyTorch CPU threads: {thread_count}")

    fold_results, predictions, search_results, summary = run_nested_cv(
        metadata=metadata,
        X_raw=X_raw,
        y=y,
        output_dir=output_dir,
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
        max_epochs=args.max_epochs,
        patience=args.patience,
        seed=args.seed,
        device=device,
    )

    final_youden_threshold = float(summary["final_youden_threshold"])
    confusion_path = save_final_confusion_matrix(
        predictions=predictions,
        output_dir=output_dir,
        probability_threshold=final_youden_threshold,
    )
    summary["confusion_matrix_file"] = str(confusion_path.resolve())
    summary["elapsed_seconds"] = float(time.time() - start_time)
    save_results(
        output_dir=output_dir,
        fold_results=fold_results,
        predictions=predictions,
        search_results=search_results,
        summary=summary,
    )

    metrics = summary["oof_metrics"]
    print("\n" + "=" * 80)
    print("Final nested five-fold pooled OOF results (Youden threshold)")
    print("=" * 80)
    print(f"AUC: {metrics['roc_auc']:.4f}")
    print(f"Sensitivity: {metrics['sensitivity_recall']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")
    print(f"Confusion matrix: {confusion_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        warnings.warn(f"Execution failed: {error}", stacklevel=1)
        raise
