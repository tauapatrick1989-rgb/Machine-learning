from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

sns.set_theme(style="whitegrid", context="notebook")


def evaluate_on_test(model, X_test: pd.DataFrame, y_test: pd.Series, threshold: float) -> dict:
    """Calcula as métricas finais no conjunto de teste usando o threshold definido no treino."""
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    return {
        "threshold": round(float(threshold), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "y_prob": y_prob,
        "y_pred": y_pred,
    }


def error_breakdown_by_quality(y_raw_test: pd.Series, y_test: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    """Mostra acertos e erros (FP/FN) distribuídos por nota original (3 a 8)."""
    df = pd.DataFrame({
        "nota_original": y_raw_test.values,
        "real": y_test.values,
        "previsto": y_pred,
    })
    df["resultado"] = np.select(
        [
            (df["real"] == 1) & (df["previsto"] == 1),
            (df["real"] == 0) & (df["previsto"] == 0),
            (df["real"] == 0) & (df["previsto"] == 1),
            (df["real"] == 1) & (df["previsto"] == 0),
        ],
        ["Acerto (VP)", "Acerto (VN)", "Falso Positivo", "Falso Negativo"],
        default="Outro",
    )
    return pd.crosstab(df["nota_original"], df["resultado"])


def save_all_figures(
    figures_dir: Path,
    stats_df: pd.DataFrame,
    cv_df: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    threshold: float,
    raw_pipe,
    X_test: pd.DataFrame,
    error_table: pd.DataFrame,
):
    """Gera e salva os 6 gráficos principais do estudo em alta resolução."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Drivers físico-químicos (Rank-Biserial)
    fig, ax = plt.subplots(figsize=(8, 5))
    ordered = stats_df.sort_values("rank_biserial")
    colors = ["#b23a48" if v < 0 else "#2a6f97" for v in ordered["rank_biserial"]]
    ax.barh(ordered["feature"], ordered["rank_biserial"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Tamanho de Efeito (Rank-Biserial): Alta vs. Baixa/Média Qualidade")
    ax.set_xlabel("Rank-Biserial (Mann-Whitney U)")
    fig.tight_layout()
    fig.savefig(figures_dir / "01_eda_drivers.png", dpi=150)
    plt.close(fig)

    # 2. Comparação CV + Ablação (PR-AUC)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    plot_df = cv_df.copy()
    plot_df["cenario"] = plot_df["feature_engineering"].map({False: "11 features brutas", True: "+ Feature Engineering"})
    sns.barplot(data=plot_df, x="model", y="pr_auc_mean", hue="cenario", palette=["#8d99ae", "#2a6f97"], ax=ax)
    ax.set_title("Validação Cruzada Repetida (5x5): PR-AUC por Modelo e Ablação")
    ax.set_ylabel("PR-AUC médio")
    ax.set_xlabel("")
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    fig.savefig(figures_dir / "02_comparacao_modelos_cv.png", dpi=150)
    plt.close(fig)

    # 3. Curva Precision-Recall no teste com ponto de corte aplicado
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
    idx = int(np.argmin(np.abs(thresholds - threshold))) if len(thresholds) else 0
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recalls, precisions, color="#2a6f97", linewidth=2, label=f"PR-AUC = {average_precision_score(y_test, y_prob):.3f}")
    ax.scatter(recalls[idx], precisions[idx], color="#d90429", s=70, zorder=5, label=f"Threshold ({threshold:.2f})")
    ax.axhline(y_test.mean(), color="gray", linestyle="--", linewidth=1, label=f"Baseline aleatório ({y_test.mean():.2f})")
    ax.set_title("Curva Precision-Recall (Conjunto de Teste)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "03_curva_pr_threshold.png", dpi=150)
    plt.close(fig)

    # 4. Curva de calibração
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Calibração perfeita")
    ax.plot(prob_pred, prob_true, marker="o", color="#2a6f97", label=f"Modelo (Brier = {brier_score_loss(y_test, y_prob):.3f})")
    ax.set_title("Curva de Calibração de Probabilidades (Teste)")
    ax.set_xlabel("Probabilidade média prevista")
    ax.set_ylabel("Frequência observada da classe Alta")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "04_calibracao.png", dpi=150)
    plt.close(fig)

    # 5. SHAP Summary Plot (no estimador base dentro do pipeline)
    X_trans = X_test.copy()
    if "features" in raw_pipe.named_steps:
        X_trans = raw_pipe.named_steps["features"].transform(X_trans)
    feature_names = list(X_trans.columns)
    X_model_in = raw_pipe.named_steps["scaler"].transform(X_trans) if "scaler" in raw_pipe.named_steps else X_trans.values
    X_model_df = pd.DataFrame(X_model_in, columns=feature_names)

    model_step = raw_pipe.named_steps["model"]
    explainer = shap.TreeExplainer(model_step)
    shap_values = explainer.shap_values(X_model_df)
    if isinstance(shap_values, list):
        shap_vals_pos = shap_values[1]
    elif shap_values.ndim == 3:
        shap_vals_pos = shap_values[:, :, 1]
    else:
        shap_vals_pos = shap_values

    plt.figure(figsize=(8, 5.5))
    shap.summary_plot(shap_vals_pos, X_model_df, show=False, max_display=10)
    plt.title("Impacto das Variáveis nas Previsões (SHAP - Classe Alta)")
    plt.tight_layout()
    plt.savefig(figures_dir / "05_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 6. Erros por nota original
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    error_table.plot(kind="bar", stacked=True, ax=ax, color=["#2a9d8f", "#264653", "#e76f51", "#f4a261"])
    ax.set_title("Acertos e Erros do Modelo por Nota Original (Teste)")
    ax.set_xlabel("Nota original de qualidade")
    ax.set_ylabel("Quantidade de amostras")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(figures_dir / "06_erros_por_nota.png", dpi=150)
    plt.close(fig)


def save_metrics(metrics_dir: Path, cv_df: pd.DataFrame, test_results: dict, tuning_info: dict, winner_info: dict):
    """Salva resultados de CV em CSV e resumo final em JSON."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    cv_df.to_csv(metrics_dir / "cv_results.csv", index=False)

    summary = {
        "winner_model": winner_info["model"],
        "feature_engineering": bool(winner_info["feature_engineering"]),
        "used_calibration": bool(tuning_info["use_calibrated"]),
        "brier_oof_raw": tuning_info["brier_oof_raw"],
        "brier_oof_calibrated": tuning_info["brier_oof_cal"],
        "test_metrics": {k: v for k, v in test_results.items() if k not in {"y_prob", "y_pred"}},
    }
    (metrics_dir / "test_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
