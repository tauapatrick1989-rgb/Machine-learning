from pathlib import Path
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.model_selection import train_test_split


def load_wine_data(csv_path: str | Path, quality_cutoff: int = 7):
    """Carrega o WineQT.csv, remove o Id e cria o alvo binário (nota >= 7)."""
    df = pd.read_csv(csv_path)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    y_raw = df["quality"].copy()
    y = (y_raw >= quality_cutoff).astype(int)
    X = df.drop(columns=["quality"])
    return X, y, y_raw


def split_data(X: pd.DataFrame, y: pd.Series, y_raw: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """Separa treino e teste mantendo a proporção da classe positiva."""
    return train_test_split(
        X, y, y_raw,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def run_eda_stats(X: pd.DataFrame, y: pd.Series, y_raw: pd.Series) -> pd.DataFrame:
    """Calcula Spearman com a nota original e Mann-Whitney U (com correção BH) entre classes."""
    rows = []
    pos_mask = y == 1
    neg_mask = y == 0
    n1, n0 = int(pos_mask.sum()), int(neg_mask.sum())

    for col in X.columns:
        x_pos = X.loc[pos_mask, col]
        x_neg = X.loc[neg_mask, col]
        stat, p_val = mannwhitneyu(x_pos, x_neg, alternative="two-sided")
        # Tamanho de efeito rank-biserial: varia de -1 a +1
        rank_biserial = (2 * stat) / (n1 * n0) - 1
        rho, _ = spearmanr(X[col], y_raw)

        rows.append({
            "feature": col,
            "median_low": round(float(x_neg.median()), 3),
            "median_high": round(float(x_pos.median()), 3),
            "rank_biserial": round(float(rank_biserial), 4),
            "spearman_rho": round(float(rho), 4),
            "p_value": float(p_val),
        })

    stats_df = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)

    # Correção Benjamini-Hochberg (FDR) para múltiplos testes
    m = len(stats_df)
    ranks = pd.Series(range(1, m + 1), dtype=float)
    q_vals = stats_df["p_value"] * m / ranks
    stats_df["p_adj_bh"] = q_vals.iloc[::-1].cummin().iloc[::-1].clip(upper=1.0)

    return stats_df.sort_values("rank_biserial", key=abs, ascending=False).reset_index(drop=True)
