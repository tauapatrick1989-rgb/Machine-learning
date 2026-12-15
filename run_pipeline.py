from pathlib import Path
from src.data import load_wine_data, run_eda_stats, split_data
from src.evaluation import error_breakdown_by_quality, evaluate_on_test, save_all_figures, save_metrics
from src.modeling import fit_calibrated_and_tune_threshold, run_cv_ablation


def main():
    root = Path(__file__).resolve().parent
    data_path = root / "data" / "raw" / "WineQT.csv"
    figures_dir = root / "results" / "figures"
    metrics_dir = root / "results" / "metrics"

    # 1. Carga e divisão estratificada (80% treino / 20% teste)
    X, y, y_raw = load_wine_data(data_path)
    X_train, X_test, y_train, y_test, _, y_raw_test = split_data(X, y, y_raw)

    # 2. Estatística da EDA (Mann-Whitney U com correção BH + Spearman)
    stats_df = run_eda_stats(X, y, y_raw)

    # 3. Validação cruzada repetida (5x5) com ablação de feature engineering
    cv_df = run_cv_ablation(X_train, y_train)
    winner = cv_df.iloc[0]

    # 4. Calibração de probabilidades e escolha do threshold ótimo (F1) no treino
    tuning = fit_calibrated_and_tune_threshold(
        X_train,
        y_train,
        model_name=winner["model"],
        use_fe=bool(winner["feature_engineering"]),
    )

    # 5. Avaliação única no conjunto de teste e análise de erros por nota
    test_res = evaluate_on_test(tuning["final_model"], X_test, y_test, tuning["best_threshold"])
    err_table = error_breakdown_by_quality(y_raw_test, y_test, test_res["y_pred"])

    # 6. Exportação de métricas e gráficos
    save_metrics(metrics_dir, cv_df, test_res, tuning, winner.to_dict())
    save_all_figures(
        figures_dir=figures_dir,
        stats_df=stats_df,
        cv_df=cv_df,
        y_test=y_test,
        y_prob=test_res["y_prob"],
        threshold=tuning["best_threshold"],
        raw_pipe=tuning["raw_pipe"],
        X_test=X_test,
        error_table=err_table,
    )

    print("Top modelos (RepeatedStratifiedKFold 5x5):")
    print(cv_df.to_string(index=False))
    print(f"\nVencedor: {winner['model']} | FE={bool(winner['feature_engineering'])} | Calibrado={tuning['use_calibrated']}")
    print(f"Threshold otimizado (OOF): {tuning['best_threshold']}")
    print(f"Teste -> PR-AUC: {test_res['pr_auc']} | ROC-AUC: {test_res['roc_auc']} | F1: {test_res['f1']} | Precision: {test_res['precision']} | Recall: {test_res['recall']} | Brier: {test_res['brier_score']}")
    print("\nErros por nota original (teste):")
    print(err_table)


if __name__ == "__main__":
    main()
