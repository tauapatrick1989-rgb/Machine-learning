import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


class WineFeatureBuilder(BaseEstimator, TransformerMixin):
    """Cria variáveis derivadas com base físico-química dentro do Pipeline."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        # Fração de SO2 livre (ativo como conservante) sobre o SO2 total
        df["so2_ratio"] = df["free sulfur dioxide"] / (df["total sulfur dioxide"] + 1e-6)
        # Acidez combinada (fixa + volátil)
        df["total_acidity"] = df["fixed acidity"] + df["volatile acidity"]
        # Relação álcool/densidade (vinhos mais alcoólicos tendem a ser menos densos)
        df["alcohol_to_density"] = df["alcohol"] / df["density"]
        return df


def build_pipeline(model, use_feature_engineering: bool = True, scale: bool = True) -> Pipeline:
    """Monta o Pipeline encapsulando engenharia de atributos e RobustScaler sem data leakage."""
    steps = []
    if use_feature_engineering:
        steps.append(("features", WineFeatureBuilder()))
    if scale:
        # RobustScaler usa mediana e IQR, preservando outliers reais sem removê-los da amostra
        steps.append(("scaler", RobustScaler()))
    steps.append(("model", model))
    return Pipeline(steps)
