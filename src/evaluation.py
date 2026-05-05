import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset


def cross_validate_mlp(
    model_cls,
    model_kwargs: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_splits: int = 5,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    random_state: int = 42,
) -> dict[str, float]:
    criterion = nn.CrossEntropyLoss()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_accs: list[float] = []

    print(f"\n=== Validação Cruzada com {n_splits} Dobras ===")
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
        Xf_tr = torch.tensor(X_train[tr_idx], dtype=torch.float32)
        yf_tr = torch.tensor(y_train[tr_idx], dtype=torch.long)
        Xf_val = torch.tensor(X_train[val_idx], dtype=torch.float32)
        yf_val = torch.tensor(y_train[val_idx], dtype=torch.long)

        loader = DataLoader(
            TensorDataset(Xf_tr, yf_tr), batch_size=batch_size, shuffle=True
        )
        model = model_cls(**model_kwargs)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        model.train()
        for _ in range(epochs):
            for Xb, yb in loader:
                optimizer.zero_grad()
                criterion(model(Xb), yb).backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            preds = model(Xf_val).argmax(dim=1).numpy()
        acc = accuracy_score(yf_val.numpy(), preds)
        fold_accs.append(acc)
        print(f"  Dobra {fold}/{n_splits}: acc={acc:.4f}")

    mean_acc = float(np.mean(fold_accs))
    std_acc  = float(np.std(fold_accs))
    print(f"  → Acurácia CV: {mean_acc:.4f} ± {std_acc:.4f}\n")

    return {
        "cv_mean_acc": mean_acc,
        "cv_std_acc":  std_acc,
        "cv_fold_accs": fold_accs,
    }


def evaluate_final(
    model: nn.Module,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
) -> dict[str, object]:
    Xt = torch.tensor(X_test, dtype=torch.float32)
    yt = torch.tensor(y_test, dtype=torch.long)

    model.eval()
    with torch.no_grad():
        logits = model(Xt)
        probs  = torch.softmax(logits, dim=1).numpy()
        preds  = logits.argmax(dim=1).numpy()

    acc       = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds, average="macro", zero_division=0)
    recall    = recall_score(y_test, preds, average="macro", zero_division=0)
    f1        = f1_score(y_test, preds, average="macro", zero_division=0)
    report    = classification_report(y_test, preds, target_names=class_names)
    cm        = confusion_matrix(y_test, preds)
    cm_norm   = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    n_classes = len(class_names)
    try:
        if n_classes == 2:
            auc = roc_auc_score(y_test, probs[:, 1])
        else:
            auc = roc_auc_score(y_test, probs, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")

    print("\n=== Avaliação Final no Conjunto de Teste ===")
    print(f"Acurácia : {acc:.4f}")
    print(f"Precisão : {precision:.4f}  (macro)")
    print(f"Recall   : {recall:.4f}  (macro)")
    print(f"F1-score : {f1:.4f}  (macro)")
    print(f"AUC-ROC  : {auc:.4f}  (macro OvR)")
    print(f"\nRelatório detalhado:\n{report}")

    print("Matriz de Confusão (contagens):")
    _print_matrix(cm, class_names)

    print("\nMatriz de Confusão (normalizada por classe verdadeira):")
    _print_matrix(cm_norm, class_names, fmt=".2f")

    return {
        "test_accuracy":               acc,
        "test_precision_macro":        precision,
        "test_recall_macro":           recall,
        "test_f1_macro":               f1,
        "test_auc_roc":                auc,
        "report":                      report,
        "confusion_matrix":            cm,
        "confusion_matrix_normalised": cm_norm,
    }


def _print_matrix(matrix: np.ndarray, labels: list[str], fmt: str = "d") -> None:
    """Exibe uma matriz de confusão formatada no stdout."""
    col_w = max(len(l) for l in labels) + 2
    header = " " * col_w + "".join(f"{l:>{col_w}}" for l in labels)
    print(header)
    for i, row in enumerate(matrix):
        row_str = f"{labels[i]:>{col_w}}" + "".join(
            f"{v:{col_w}{fmt}}" for v in row
        )
        print(row_str)
