import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_recall_curve
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate
from xgboost import XGBClassifier

from src.features import build_pipeline


def get_models(y_train: pd.Series, random_state: int = 42) -> dict:
    """Define os três modelos da entrega com balanceamento calculado só no treino."""
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = neg / pos

    return {
        "LogisticRegression": LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def run_cv_ablation(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42) -> pd.DataFrame:
    """Compara os modelos com e sem feature engineering usando RepeatedStratifiedKFold (5x5)."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=random_state)
    scoring = {
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
    }

    rows = []
    for use_fe in [False, True]:
        models = get_models(y_train, random_state=random_state)
        for name, estimator in models.items():
            pipe = build_pipeline(estimator, use_feature_engineering=use_fe, scale=True)
            scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

            rows.append({
                "model": name,
                "feature_engineering": use_fe,
                "pr_auc_mean": round(float(scores["test_pr_auc"].mean()), 4),
                "pr_auc_std": round(float(scores["test_pr_auc"].std()), 4),
                "roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
                "f1_mean": round(float(scores["test_f1"].mean()), 4),
                "f1_std": round(float(scores["test_f1"].std()), 4),
                "precision_mean": round(float(scores["test_precision"].mean()), 4),
                "recall_mean": round(float(scores["test_recall"].mean()), 4),
            })

    return pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)


def fit_calibrated_and_tune_threshold(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    use_fe: bool,
    random_state: int = 42,
):
    """Compara modelo bruto vs. calibrado (sigmoid) no OOF e escolhe o threshold ótimo por F1."""
    base_estimator = get_models(y_train, random_state=random_state)[model_name]
    raw_pipe = build_pipeline(base_estimator, use_feature_engineering=use_fe, scale=True)
    cal_pipe = CalibratedClassifierCV(estimator=raw_pipe, method="sigmoid", cv=5)

    cv_oof = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    probs_raw = cross_val_predict(raw_pipe, X_train, y_train, cv=cv_oof, method="predict_proba")[:, 1]
    probs_cal = cross_val_predict(cal_pipe, X_train, y_train, cv=cv_oof, method="predict_proba")[:, 1]

    brier_raw = float(brier_score_loss(y_train, probs_raw))
    brier_cal = float(brier_score_loss(y_train, probs_cal))

    # Mantém a versão com menor Brier Score (probabilidades mais confiáveis)
    use_calibrated = brier_cal <= brier_raw
    chosen_probs = probs_cal if use_calibrated else probs_raw

    # Otimiza threshold apenas nas previsões OOF do treino (sem tocar no teste)
    precisions, recalls, thresholds = precision_recall_curve(y_train, chosen_probs)
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-12)
    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])

    raw_pipe.fit(X_train, y_train)
    final_model = cal_pipe.fit(X_train, y_train) if use_calibrated else raw_pipe

    return {
        "final_model": final_model,
        "raw_pipe": raw_pipe,
        "use_calibrated": use_calibrated,
        "brier_oof_raw": round(brier_raw, 4),
        "brier_oof_cal": round(brier_cal, 4),
        "best_threshold": round(best_threshold, 4),
        "oof_probs": chosen_probs,
    }
