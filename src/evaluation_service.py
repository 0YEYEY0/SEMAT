import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import torch

from .dataset_builder import build_window_matrix, resolve_time_column
from .excel_utils import infer_load_from_path, read_motor_excel, validate_feature_columns
from .model import MLPAutoencoder
from .training_utils import reconstruction_error


BASE = Path(__file__).resolve().parent.parent


def load_runtime_artifacts(base_path=None):
    base = Path(base_path) if base_path is not None else BASE
    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(base / "models" / "autoencoder_motor.pt", map_location="cpu")
    scaler = joblib.load(base / "models" / "scaler.pkl")
    threshold_info = json.loads((base / "models" / "umbral.json").read_text(encoding="utf-8"))
    return {
        "base": base,
        "config": config,
        "checkpoint": checkpoint,
        "scaler": scaler,
        "threshold_info": threshold_info,
    }


def evaluate_motor_file(filepath, manual_load=None, copy_result=True, runtime=None):
    runtime = runtime or load_runtime_artifacts()
    base = runtime["base"]
    config = runtime["config"]
    checkpoint = runtime["checkpoint"]
    scaler = runtime["scaler"]
    threshold_info = runtime["threshold_info"]

    file_path = Path(filepath)
    df = read_motor_excel(
        file_path,
        sheet_name=config["sheet_name"],
        header_row_visual=config["header_row_visual"],
    )

    validate_feature_columns(df, config["feature_columns"])

    feature_cols = list(config["feature_columns"])
    load_value = None
    if config.get("include_load_column", False):
        if manual_load is not None:
            load_value = float(manual_load)
        else:
            load_value = infer_load_from_path(file_path, config["load_mapping_from_folder"])
        if load_value is None:
            raise ValueError("No pude inferir la carga desde la ruta del archivo")
        df[config["load_column_name"]] = float(load_value)
        feature_cols.append(config["load_column_name"])

    invalid_rows = df[feature_cols].isna().any(axis=1)
    dropped_rows = int(invalid_rows.sum())
    if dropped_rows:
        df = df.loc[~invalid_rows].copy()

    mu = scaler["mu"]
    sigma = scaler["sigma"]

    df = df.copy()
    df.loc[:, feature_cols] = (df[feature_cols].to_numpy(dtype=float) - mu) / sigma

    time_candidates = config.get("time_column_candidates", ["Muestra", "Etiqueta_de_tiempo"])
    time_col = resolve_time_column(df, time_candidates)
    if time_col is not None:
        df["__time__"] = np.asarray(df[time_col], dtype=float)
    else:
        df["__time__"] = np.arange(len(df), dtype=float)
    df["__row_order__"] = np.arange(len(df), dtype=int)
    df["__source_file__"] = file_path.name
    df["__source_path__"] = str(file_path)

    window_size = int(checkpoint["window_size"])
    window_stride = int(checkpoint.get("window_stride", checkpoint["window_size"]))
    x_scaled, window_meta = build_window_matrix(
        df,
        feature_cols,
        window_size=window_size,
        stride=window_stride,
    )

    model = MLPAutoencoder(
        input_dim=checkpoint["input_dim"],
        hidden_dims=checkpoint["hidden_dims"],
    )
    model.load_state_dict(checkpoint["state_dict"])

    errors = reconstruction_error(model, x_scaled, device="cpu")
    threshold = float(threshold_info["threshold"])
    file_threshold = float(config.get("file_anomaly_fraction_threshold", 0.20))

    anomaly_mask = errors > threshold
    anomaly_fraction = float(np.mean(anomaly_mask))
    verdict = "FALLA" if anomaly_fraction > file_threshold else "SANO"

    copied_to = None
    if copy_result:
        destination_dir = base / "data" / (
            "detectado_falla" if verdict == "FALLA" else "detectado_sano"
        )
        destination_dir.mkdir(parents=True, exist_ok=True)
        copied_to = destination_dir / file_path.name
        shutil.copy2(file_path, copied_to)

    return {
        "filepath": str(file_path),
        "filename": file_path.name,
        "load_value": load_value,
        "dropped_rows": dropped_rows,
        "error_mean": float(np.mean(errors)),
        "anomaly_fraction": anomaly_fraction,
        "file_threshold": file_threshold,
        "window_threshold": threshold,
        "window_count": int(len(window_meta)),
        "anomalous_windows": int(np.count_nonzero(anomaly_mask)),
        "verdict": verdict,
        "copied_to": str(copied_to) if copied_to is not None else None,
        "window_size": window_size,
        "window_stride": window_stride,
    }
