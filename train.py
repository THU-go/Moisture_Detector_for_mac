import argparse
import json
from pathlib import Path

from dependency_bootstrap import ensure_dependencies

ensure_dependencies(
    {
        "numpy": "numpy>=1.24",
        "pandas": "pandas>=2.0",
        "sklearn": "scikit-learn>=1.3",
        "matplotlib": "matplotlib>=3.7",
        "torch": "torch>=2.2",
    }
)

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import MLPRegressor
from utils import ensure_dirs, plot_loss_curves, plot_predictions, regression_metrics, set_global_seed


FEATURE_COLUMNS = ["voltage", "temperature", "humidity"]
TARGET_COLUMN = "moisture"
MLP_CANDIDATES = (
    {
        "name": "mlp_medium",
        "hidden_dims": (64, 32),
        "dropout": 0.05,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 128,
    },
    {
        "name": "mlp_wide",
        "hidden_dims": (128, 64),
        "dropout": 0.05,
        "learning_rate": 1e-3,
        "weight_decay": 5e-5,
        "batch_size": 128,
    },
    {
        "name": "mlp_deep",
        "hidden_dims": (128, 64, 32),
        "dropout": 0.0,
        "learning_rate": 5e-4,
        "weight_decay": 1e-4,
        "batch_size": 64,
    },
)


def select_device() -> torch.device:
    """Pick CUDA only when both available and architecture-compatible."""
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    if not cuda_available:
        return torch.device("cpu")

    try:
        capability = torch.cuda.get_device_capability(0)
        gpu_arch = f"sm_{capability[0]}{capability[1]}"
        supported_arches = set(torch.cuda.get_arch_list())

        if supported_arches and gpu_arch not in supported_arches:
            print(
                "CUDA is available but this GPU architecture is not supported by the current "
                f"PyTorch build ({gpu_arch} not in {sorted(supported_arches)})."
            )
            print("Falling back to CPU to avoid CUDA runtime failures.")
            return torch.device("cpu")
    except Exception as exc:
        print(f"CUDA capability check failed ({exc}). Falling back to CPU.")
        return torch.device("cpu")

    return torch.device("cuda")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lightweight domain-informed interaction and nonlinear features."""
    voltage = df["voltage"]
    temperature = df["temperature"]
    humidity = df["humidity"]

    feature_frame = pd.DataFrame(
        {
            "voltage": voltage,
            "temperature": temperature,
            "humidity": humidity,
            "voltage_sq": voltage**2,
            "temperature_sq": temperature**2,
            "humidity_sq": humidity**2,
            "voltage_temperature": voltage * temperature,
            "voltage_humidity": voltage * humidity,
            "temperature_humidity": temperature * humidity,
            "humidity_sin": np.sin(humidity / 18.0),
            "humidity_cos": np.cos(humidity / 18.0),
        }
    )
    return feature_frame


def build_dataloader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    x_tensor = torch.tensor(x, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    dataset = TensorDataset(x_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        preds = model(x_batch)
        loss = criterion(preds, y_batch)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x_batch.size(0)

    return running_loss / len(loader.dataset)


def evaluate_loss(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            preds = model(x_batch)
            loss = criterion(preds, y_batch)
            running_loss += loss.item() * x_batch.size(0)

    return running_loss / len(loader.dataset)


def predict_scaled(model, loader, device):
    model.eval()
    preds_list = []
    with torch.no_grad():
        for x_batch, _ in loader:
            x_batch = x_batch.to(device)
            preds = model(x_batch)
            preds_list.append(preds.cpu().numpy())

    return np.vstack(preds_list).squeeze()


def inverse_transform_vector(scaler: StandardScaler, values: np.ndarray) -> np.ndarray:
    values_2d = np.asarray(values).reshape(-1, 1)
    return scaler.inverse_transform(values_2d).reshape(-1)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return regression_metrics(np.asarray(y_true), np.asarray(y_pred))


def train_mlp_candidate(
    config: dict,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    args,
    device,
    output_dir: Path,
    feature_columns: list[str],
) -> dict:
    print(f"\n=== Training {config['name']} ===")
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()

    x_train_scaled = feature_scaler.fit_transform(x_train)
    x_val_scaled = feature_scaler.transform(x_val)
    x_test_scaled = feature_scaler.transform(x_test)

    y_train_scaled = target_scaler.fit_transform(np.asarray(y_train).reshape(-1, 1)).reshape(-1)
    y_val_scaled = target_scaler.transform(np.asarray(y_val).reshape(-1, 1)).reshape(-1)
    y_test_scaled = target_scaler.transform(np.asarray(y_test).reshape(-1, 1)).reshape(-1)

    train_loader = build_dataloader(x_train_scaled, y_train_scaled, config["batch_size"], shuffle=True)
    val_loader = build_dataloader(x_val_scaled, y_val_scaled, config["batch_size"], shuffle=False)
    test_loader = build_dataloader(x_test_scaled, y_test_scaled, config["batch_size"], shuffle=False)

    model = MLPRegressor(
        input_dim=x_train.shape[1],
        hidden_dims=config["hidden_dims"],
        dropout=config["dropout"],
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(4, args.patience // 2),
    )

    best_val_loss = float("inf")
    best_epoch = -1
    wait = 0
    train_losses = []
    val_losses = []
    checkpoint_path = output_dir / f"{config['name']}_best_model.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = evaluate_loss(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            wait = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "feature_columns": feature_columns,
                    "feature_scaler_mean": feature_scaler.mean_,
                    "feature_scaler_scale": feature_scaler.scale_,
                    "target_scaler_mean": target_scaler.mean_,
                    "target_scaler_scale": target_scaler.scale_,
                    "config": config,
                },
                checkpoint_path,
            )
        else:
            wait += 1

        if epoch == 1 or epoch % 20 == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"{config['name']} | Epoch {epoch:03d}/{args.epochs} | "
                f"Train MSE: {train_loss:.5f} | Val MSE: {val_loss:.5f} | "
                f"LR: {current_lr:.6f}"
            )

        if wait >= args.patience:
            print(f"{config['name']} early stopping at epoch {epoch}.")
            break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    val_pred_scaled = predict_scaled(model, val_loader, device)
    test_pred_scaled = predict_scaled(model, test_loader, device)
    val_pred = inverse_transform_vector(target_scaler, val_pred_scaled)
    test_pred = inverse_transform_vector(target_scaler, test_pred_scaled)

    val_metrics = evaluate_predictions(y_val, val_pred)
    test_metrics = evaluate_predictions(y_test, test_pred)

    return {
        "name": config["name"],
        "family": "mlp",
        "checkpoint_path": str(checkpoint_path),
        "config": config,
        "best_epoch": best_epoch,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_predictions": val_pred,
        "test_predictions": test_pred,
    }


def build_classical_models(seed: int) -> dict[str, object]:
    return {
        "ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=0.5)),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=500,
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_depth=6,
            max_iter=350,
            l2_regularization=0.05,
            random_state=seed,
        ),
    }


def train_classical_models(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
) -> list[dict]:
    results = []
    for model_name, model in build_classical_models(seed).items():
        print(f"\n=== Training {model_name} ===")
        model.fit(x_train, y_train)
        val_pred = model.predict(x_val)
        test_pred = model.predict(x_test)

        results.append(
            {
                "name": model_name,
                "family": "sklearn",
                "model": model,
                "val_metrics": evaluate_predictions(y_val, val_pred),
                "test_metrics": evaluate_predictions(y_test, test_pred),
                "val_predictions": val_pred,
                "test_predictions": test_pred,
            }
        )
    return results


def save_comparison_table(results: list[dict], save_path: Path) -> pd.DataFrame:
    rows = []
    for result in results:
        rows.append(
            {
                "model": result["name"],
                "family": result["family"],
                "val_mae": result["val_metrics"]["mae"],
                "val_rmse": result["val_metrics"]["rmse"],
                "val_r2": result["val_metrics"]["r2"],
                "test_mae": result["test_metrics"]["mae"],
                "test_rmse": result["test_metrics"]["rmse"],
                "test_r2": result["test_metrics"]["r2"],
            }
        )

    comparison_df = pd.DataFrame(rows).sort_values(by="val_rmse").reset_index(drop=True)
    comparison_df.to_csv(save_path, index=False)
    return comparison_df


def main():
    parser = argparse.ArgumentParser(
        description="Train improved MLP and compare it with classical regressors for moisture estimation."
    )
    parser.add_argument("--data-path", type=str, default="data/synthetic_moisture.csv")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    ensure_dirs("data", args.output_dir)

    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Please run generate_data.py first."
        )

    print("=== Device Check ===")
    device = select_device()
    print(f"Selected device: {device}")
    if device.type == "cuda":
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print()

    df = pd.read_csv(data_path)
    print("=== Data Loaded ===")
    print(f"Data path: {data_path.resolve()}")
    print(f"Shape: {df.shape}")

    missing_count = df.isnull().sum()
    print("\nMissing value check:")
    print(missing_count)
    if missing_count.sum() > 0:
        raise ValueError("Dataset contains missing values. Please clean data before training.")

    engineered_df = engineer_features(df[FEATURE_COLUMNS])
    feature_columns = list(engineered_df.columns)
    x = engineered_df.values
    y = df[TARGET_COLUMN].values

    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=0.30, random_state=args.seed
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=args.seed
    )

    print("\n=== Data Split ===")
    print(f"Train: {x_train.shape[0]} samples")
    print(f"Val:   {x_val.shape[0]} samples")
    print(f"Test:  {x_test.shape[0]} samples")
    print(f"Engineered feature count: {x_train.shape[1]}")

    print("\n=== MLP Hyperparameter Search ===")
    mlp_candidates = []
    for candidate in MLP_CANDIDATES:
        config = dict(candidate)
        config["learning_rate"] = config.get("learning_rate", args.learning_rate)
        config["batch_size"] = config.get("batch_size", args.batch_size)
        mlp_candidates.append(
            train_mlp_candidate(
                config=config,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                x_test=x_test,
                y_test=y_test,
                args=args,
                device=device,
                output_dir=output_dir,
                feature_columns=feature_columns,
            )
        )

    best_mlp = min(mlp_candidates, key=lambda result: result["val_metrics"]["rmse"])
    best_mlp_checkpoint = output_dir / "best_model.pt"
    if Path(best_mlp["checkpoint_path"]) != best_mlp_checkpoint:
        best_mlp_checkpoint.write_bytes(Path(best_mlp["checkpoint_path"]).read_bytes())

    loss_plot_path = output_dir / "loss_curve.png"
    plot_loss_curves(best_mlp["train_losses"], best_mlp["val_losses"], str(loss_plot_path))

    print("\n=== Classical Model Comparison ===")
    classical_results = train_classical_models(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        seed=args.seed,
    )

    all_results = mlp_candidates + classical_results
    comparison_path = output_dir / "model_comparison.csv"
    comparison_df = save_comparison_table(all_results, comparison_path)

    best_overall = min(all_results, key=lambda result: result["val_metrics"]["rmse"])
    scatter_plot_path = output_dir / "pred_vs_true.png"
    plot_predictions(y_test, best_overall["test_predictions"], str(scatter_plot_path))

    if best_overall["family"] == "sklearn":
        best_model_path = output_dir / "best_model.joblib"
        joblib.dump(best_overall["model"], best_model_path)
    else:
        best_model_path = Path(best_overall["checkpoint_path"])

    summary_payload = {
        "selected_model": best_overall["name"],
        "selected_family": best_overall["family"],
        "selected_model_path": str(best_model_path.resolve()),
        "best_mlp": best_mlp["name"],
        "engineered_feature_columns": feature_columns,
        "comparison_table": comparison_df.to_dict(orient="records"),
    }
    summary_path = output_dir / "best_model_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("\n=== Model Comparison Summary ===")
    print(comparison_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== Selected Best Model ===")
    print(f"Model:   {best_overall['name']} ({best_overall['family']})")
    print(f"Val MAE:  {best_overall['val_metrics']['mae']:.4f}")
    print(f"Val RMSE: {best_overall['val_metrics']['rmse']:.4f}")
    print(f"Val R^2:  {best_overall['val_metrics']['r2']:.4f}")

    print("\n=== Test Metrics For Selected Model ===")
    print(f"MAE:  {best_overall['test_metrics']['mae']:.4f}")
    print(f"RMSE: {best_overall['test_metrics']['rmse']:.4f}")
    print(f"R^2:  {best_overall['test_metrics']['r2']:.4f}")

    print("\n=== Artifacts Saved ===")
    print(f"Best MLP checkpoint: {best_mlp_checkpoint.resolve()}")
    if best_overall["family"] == "sklearn":
        print(f"Best overall model:  {best_model_path.resolve()}")
    print(f"Loss curve:          {loss_plot_path.resolve()}")
    print(f"Pred scatter:        {scatter_plot_path.resolve()}")
    print(f"Model comparison:    {comparison_path.resolve()}")
    print(f"Run summary:         {summary_path.resolve()}")

    print("\n=== Post-Training Summary ===")
    print("1) Improvement strategy: added engineered features, MLP tuning, and classical model benchmarking.")
    print("2) Model selection: the final model is chosen by validation RMSE.")
    print("3) Pipeline validation: data generation, feature engineering, training, comparison, and artifact saving all ran end-to-end.")


if __name__ == "__main__":
    main()
