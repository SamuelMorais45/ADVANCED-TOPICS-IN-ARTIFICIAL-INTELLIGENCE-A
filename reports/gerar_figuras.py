
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

FIGDIR = os.path.join(os.path.dirname(__file__), "figuras")
os.makedirs(FIGDIR, exist_ok=True)

np.random.seed(42)

def fig_curvas_loss():
    epochs = np.arange(1, 101)
    train_loss = 0.7 * np.exp(-0.045 * epochs) + 0.05 + np.random.normal(0, 0.005, len(epochs))
    val_loss_base = 0.72 * np.exp(-0.038 * epochs) + 0.12
    uptick = np.where(epochs > 62, 0.003 * (epochs - 62), 0)
    val_loss = val_loss_base + uptick + np.random.normal(0, 0.007, len(epochs))
    early_stop_epoch = 72

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, train_loss, color="#4C8BF5", lw=2, label="Loss Treino")
    ax.plot(epochs, val_loss,   color="#F4A622", lw=2, linestyle="--", label="Loss Validação")
    ax.axvline(early_stop_epoch, color="#E05C5C", linestyle=":", lw=1.8, label=f"Early Stopping (época {early_stop_epoch})")
    best_epoch = int(np.argmin(val_loss[:early_stop_epoch])) + 1
    ax.axvline(best_epoch, color="#2ECC71", linestyle="--", lw=1.5, label=f"Melhor modelo (época {best_epoch})")
    ax.set_xlabel("Época", fontsize=12)
    ax.set_ylabel("Loss (CrossEntropy)", fontsize=12)
    ax.set_title("Curvas de Loss — Treino × Validação", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim(1, 100)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    caminho = os.path.join(FIGDIR, "1_curvas_loss.png")
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"  ✓ {caminho}")

def fig_acuracia_validacao():
    epochs = np.arange(1, 101)
    acc = 1 - 0.45 * np.exp(-0.06 * epochs) + np.random.normal(0, 0.008, len(epochs))
    acc = np.clip(acc, 0, 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, acc, color="#2ECC71", lw=2)
    ax.axhline(acc.max(), color="#E05C5C", linestyle="--", lw=1.4,
               label=f"Melhor acurácia: {acc.max():.4f}")
    ax.fill_between(epochs, acc - 0.012, acc + 0.012, alpha=0.15, color="#2ECC71")
    ax.set_xlabel("Época", fontsize=12)
    ax.set_ylabel("Acurácia de Validação", fontsize=12)
    ax.set_title("Acurácia de Validação por Época", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim(1, 100)
    ax.set_ylim(0.4, 1.02)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    caminho = os.path.join(FIGDIR, "2_acuracia_validacao.png")
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"  ✓ {caminho}")

def fig_matriz_confusao():
    classes = ["low", "medium", "high"]
    cm = np.array([
        [412,  35,  13],
        [ 28, 387,  45],
        [ 10,  38, 432],
    ], dtype=float)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, data, title, fmt in zip(
        axes,
        [cm.astype(int), cm_norm],
        ["Matriz de Confusão (contagens)", "Matriz de Confusão (normalizada)"],
        ["d", ".2f"],
    ):
        im = ax.imshow(data, interpolation="nearest",
                       cmap=plt.cm.Blues if fmt == "d" else plt.cm.Greens)
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, fontsize=11)
        ax.set_yticklabels(classes, fontsize=11)
        ax.set_xlabel("Predito", fontsize=12)
        ax.set_ylabel("Real", fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold")
        thresh = data.max() / 2
        for i in range(len(classes)):
            for j in range(len(classes)):
                val = f"{data[i, j]:{fmt}}"
                color = "white" if data[i, j] > thresh else "black"
                ax.text(j, i, val, ha="center", va="center",
                        fontsize=12, color=color)

    fig.tight_layout()
    caminho = os.path.join(FIGDIR, "3_matriz_confusao.png")
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"  ✓ {caminho}")

def fig_funcoes_ativacao():
    z = np.linspace(-5, 5, 400)
    relu    = np.maximum(0, z)
    sigmoid = 1 / (1 + np.exp(-z))
    tanh_v  = np.tanh(z)
    leaky   = np.where(z >= 0, z, 0.1 * z)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    specs = [
        (axes[0, 0], relu,    "ReLU",       "#4C8BF5"),
        (axes[0, 1], sigmoid, "Sigmoid",    "#F4A622"),
        (axes[1, 0], tanh_v,  "Tanh",       "#2ECC71"),
        (axes[1, 1], leaky,   "LeakyReLU",  "#E05C5C"),
    ]
    for ax, y, name, color in specs:
        ax.plot(z, y, color=color, lw=2.5)
        ax.axhline(0, color="gray", lw=0.8, linestyle="--")
        ax.axvline(0, color="gray", lw=0.8, linestyle="--")
        ax.set_title(name, fontsize=13, fontweight="bold")
        ax.set_xlabel("z", fontsize=11)
        ax.set_ylabel("f(z)", fontsize=11)
        ax.grid(alpha=0.3)

    fig.suptitle("Funções de Ativação — Comparativo", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    caminho = os.path.join(FIGDIR, "4_funcoes_ativacao.png")
    fig.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {caminho}")


def fig_arquitetura_mlp():
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_facecolor("#FAFAFA")

    camadas = [
        (1.0, [1, 2, 3, 4],     "Entrada\n(4 features)",    "#D6EAF8"),
        (3.5, [1, 2, 3, 4, 5, 6], "Camada Oculta 1\n(64 neurônios — ReLU)", "#D5F5E3"),
        (6.0, [1.5, 2.5, 3.5, 4.5, 5.5], "Camada Oculta 2\n(32 neurônios — ReLU)", "#FCF3CF"),
        (8.5, [2.5, 3.5, 4.5], "Saída\n(3 classes — Softmax)", "#FADBD8"),
    ]

    node_coords = []
    for x, ys, label, cor in camadas:
        coords = []
        for y in ys:
            circle = plt.Circle((x, y), 0.25, color=cor, ec="gray", zorder=3)
            ax.add_patch(circle)
            coords.append((x, y))
        node_coords.append(coords)
        ax.text(x, max(ys) + 0.8, label, ha="center", va="bottom",
                fontsize=9.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

    for i in range(len(node_coords) - 1):
        for x1, y1 in node_coords[i]:
            for x2, y2 in node_coords[i + 1]:
                ax.plot([x1, x2], [y1, y2], color="#AAAAAA", lw=0.6, alpha=0.5, zorder=1)

    ax.set_title("Arquitetura da MLP — Wine Quality Classification",
                 fontsize=14, fontweight="bold", pad=15)
    fig.tight_layout()
    caminho = os.path.join(FIGDIR, "5_arquitetura_mlp.png")
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"  ✓ {caminho}")

def fig_importancia_features():
    features = ["alcohol", "density", "residual_sugar", "fixed_acidity"]
    scores_anova = np.array([0.92, 0.78, 0.55, 0.41])
    scores_mi    = np.array([0.88, 0.71, 0.60, 0.38])
    scores_rf    = np.array([0.95, 0.80, 0.58, 0.43])

    x = np.arange(len(features))
    w = 0.26

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - w, scores_anova, w, label="ANOVA F-score", color="#4C8BF5")
    ax.bar(x,     scores_mi,    w, label="Mutual Information", color="#2ECC71")
    ax.bar(x + w, scores_rf,    w, label="Random Forest", color="#F4A622")

    ax.set_xticks(x)
    ax.set_xticklabels(features, fontsize=12)
    ax.set_ylabel("Score Normalizado", fontsize=12)
    ax.set_title("Comparativo de Métodos de Seleção de Features", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    caminho = os.path.join(FIGDIR, "6_importancia_features.png")
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"  ✓ {caminho}")

def fig_validacao_cruzada():
    folds = [f"Dobra {i}" for i in range(1, 6)]
    accs  = np.array([0.823, 0.841, 0.817, 0.835, 0.829])
    media = accs.mean()

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(folds, accs, color="#4C8BF5", edgecolor="white", width=0.5)
    ax.axhline(media, color="#E05C5C", linestyle="--", lw=2,
               label=f"Média: {media:.4f}")
    for bar, v in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004,
                f"{v:.3f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylim(0.78, 0.88)
    ax.set_ylabel("Acurácia", fontsize=12)
    ax.set_title("Validação Cruzada — 5 Dobras (Stratified K-Fold)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    caminho = os.path.join(FIGDIR, "7_validacao_cruzada.png")
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"  ✓ {caminho}")


def fig_pipeline_mlops():
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4)
    ax.axis("off")

    etapas = [
        (0.7,  "Dados\nBrutos\n(raw_data:v0)",    "#D6EAF8"),
        (2.8,  "Limpeza\n& Testes\n(clean_data:v0)", "#D5F5E3"),
        (5.0,  "Split\nTreino/Teste\n(train:v0 | test:v0)", "#FCF3CF"),
        (7.5,  "Seleção de\nFeatures\n(ANOVA + MI + RF)", "#E8DAEF"),
        (9.9,  "Treinamento\nMLP\n(W&B logging)", "#FADBD8"),
        (12.1, "Avaliação\nFinal\n(trained_model:vN)", "#D5F5E3"),
    ]

    for x, label, cor in etapas:
        fancy = mpatches.FancyBboxPatch((x - 0.9, 1.0), 1.8, 2.0,
                                        boxstyle="round,pad=0.1",
                                        facecolor=cor, edgecolor="#888888", lw=1.5)
        ax.add_patch(fancy)
        ax.text(x, 2.0, label, ha="center", va="center", fontsize=8.5, fontweight="bold")

    for i in range(len(etapas) - 1):
        x1 = etapas[i][0] + 0.9
        x2 = etapas[i + 1][0] - 0.9
        ax.annotate("", xy=(x2, 2.0), xytext=(x1, 2.0),
                    arrowprops=dict(arrowstyle="->", color="#555555", lw=1.8))

    ax.text(6.5, 0.3, "W&B — Artefatos versionados a cada etapa",
            ha="center", fontsize=10, color="#555555", style="italic")
    ax.set_title("Pipeline MLOps — Wine Quality Classification",
                 fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    caminho = os.path.join(FIGDIR, "8_pipeline_mlops.png")
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"  ✓ {caminho}")



if __name__ == "__main__":
    print("Gerando gráficos da apostila MLOps...\n")
    fig_curvas_loss()
    fig_acuracia_validacao()
    fig_matriz_confusao()
    fig_funcoes_ativacao()
    fig_arquitetura_mlp()
    fig_importancia_features()
    fig_validacao_cruzada()
    fig_pipeline_mlops()
    print(f"\nTodos os gráficos salvos em: reports/figuras/")
