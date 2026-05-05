
import os
import sys
import yaml
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, TensorDataset

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from data_loading      import load_data
from data_cleaning     import remove_duplicates, handle_missing_values, encode_target
from split_data        import split_features_target, split_train_test
from outlier_treatment import treat_outliers
from feature_selection import select_features
from evaluation        import cross_validate_mlp, evaluate_final
from model             import MLP
from logging_wandb     import init_wandb, log_raw_data, log_metrics, finish
from utils             import set_seed

_PROJECT_ROOT = os.path.dirname(_SRC_DIR)


def train_pipeline(config_path: str | None = None) -> None:
    set_seed(42)

    if config_path is None:
        config_path = os.path.join(_PROJECT_ROOT, "config", "config.yaml")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Arquivo de configuração não encontrado: '{config_path}'")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    data_cfg  = config["data"]
    model_cfg = config["model"]
    init_wandb("mlops-wandb-demo", "full_pipeline", config)

    raw_path = data_cfg["raw_path"]
    if not os.path.isabs(raw_path):
        raw_path = os.path.join(_PROJECT_ROOT, "data", "raw", raw_path)

    df = load_data(raw_path)
    log_raw_data(df)

    df = remove_duplicates(df)
    df = handle_missing_values(
        df,
        strategy=data_cfg["imputation_strategy"],
        threshold=data_cfg["missing_threshold"],
    )
    print(f"Dataset após limpeza: {len(df):,} linhas")

    target_col  = data_cfg["target_col"]
    df, encoder = encode_target(df, target_col)
    num_classes = len(encoder.classes_)

    feature_cols = [c for c in data_cfg["feature_cols"] if c != target_col]

    X, y = split_features_target(df, feature_cols, target_col)
    X_train, X_test, y_train, y_test = split_train_test(
        X, y,
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
    )


    X_train, X_test, _fences = treat_outliers(
        X_train, X_test,
        multiplier=data_cfg.get("outlier_iqr_multiplier", 1.5),
    )

    scaler     = StandardScaler()
    X_train_np = scaler.fit_transform(X_train)
    X_test_np  = scaler.transform(X_test)

    k = data_cfg.get("feature_selection_k", "all")
    X_train_sel, X_test_sel, selected_cols, _selector = select_features(
        pd.DataFrame(X_train_np, columns=X_train.columns),
        y_train.reset_index(drop=True),
        pd.DataFrame(X_test_np,  columns=X_test.columns),
        k=k,
    )
    X_train_np = X_train_sel.values
    X_test_np  = X_test_sel.values

    def to_tensors(X: np.ndarray, y: pd.Series):
        return (
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y.values, dtype=torch.long),
        )

    Xt_train, yt_train = to_tensors(X_train_np, y_train)
    Xt_test,  yt_test  = to_tensors(X_test_np,  y_test)

    train_loader = DataLoader(
        TensorDataset(Xt_train, yt_train),
        batch_size=model_cfg["batch_size"],
        shuffle=True,
    )

    model_kwargs = dict(
        input_size   = X_train_np.shape[1],
        hidden_sizes = model_cfg["hidden_sizes"],
        num_classes  = num_classes,
        dropout      = model_cfg["dropout"],
    )
    model     = MLP(**model_kwargs)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=model_cfg["learning_rate"])

    cv_results = cross_validate_mlp(
        model_cls    = MLP,
        model_kwargs = model_kwargs,
        X_train      = X_train_np,
        y_train      = y_train.values,
        n_splits     = model_cfg.get("cv_folds", 5),
        epochs       = model_cfg.get("cv_epochs", 50),
        batch_size   = model_cfg["batch_size"],
        lr           = model_cfg["learning_rate"],
        random_state = data_cfg["random_state"],
    )
    log_metrics({
        "cv_mean_acc": cv_results["cv_mean_acc"],
        "cv_std_acc":  cv_results["cv_std_acc"],
    })

    patience     = model_cfg["early_stopping_patience"]
    best_loss    = float("inf")
    patience_cnt = 0
    best_state   = None

    for epoch in range(1, model_cfg["epochs"] + 1):
        model.train()
        epoch_loss = 0.0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(X_batch)

        epoch_loss /= len(Xt_train)

        model.eval()
        with torch.no_grad():
            val_logits = model(Xt_test)
            val_loss   = criterion(val_logits, yt_test).item()
            val_preds  = val_logits.argmax(dim=1).numpy()

        val_acc = accuracy_score(yt_test.numpy(), val_preds)

        log_metrics({
            "epoch":        epoch,
            "train_loss":   epoch_loss,
            "val_loss":     val_loss,
            "val_accuracy": val_acc,
        })

        if epoch % 10 == 0:
            print(
                f"Época {epoch:>3} | "
                f"loss_treino={epoch_loss:.4f} | "
                f"loss_val={val_loss:.4f} | "
                f"acc_val={val_acc:.4f}"
            )

        if val_loss < best_loss:
            best_loss    = val_loss
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                print(f"Early stopping na época {epoch}.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    metrics = evaluate_final(
        model       = model,
        X_test      = X_test_np,
        y_test      = yt_test.numpy(),
        class_names = list(encoder.classes_),
    )
    log_metrics({"final_test_accuracy": metrics["test_accuracy"]})

    finish()


if __name__ == "__main__":
    train_pipeline()
