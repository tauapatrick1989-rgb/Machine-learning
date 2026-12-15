# Classificação de Qualidade de Vinhos — Tech Challenge (Fase 2)

Projeto de Machine Learning desenvolvido para a pós-graduação (FIAP Pós Tech) usando o dataset `WineQT.csv` (1.143 amostras e 11 atributos físico-químicos).

O objetivo é prever se um lote de vinho atinge **Alta Qualidade (nota >= 7)** ou **Baixa/Média Qualidade (nota < 7)**. Como apenas **13,91%** das amostras (159 de 1.143) pertencem à classe positiva, todo o fluxo prioriza métricas adequadas a classes desbalanceadas (**PR-AUC** e **F1-Score**), controle estrito contra *data leakage*, calibração de probabilidades e explicabilidade com **SHAP**.

## Estrutura do repositório

```text
.
├── data/raw/WineQT.csv                 # Base original sem alterações
├── notebooks/
│   └── 01_analise_e_modelagem.ipynb    # Notebook principal executado ponta a ponta
├── src/
│   ├── data.py                         # Carga, binarização do alvo, split estratificado e testes estatísticos
│   ├── features.py                     # Engenharia de atributos e Pipeline com RobustScaler
│   ├── modeling.py                     # Modelos, validação cruzada 5x5, ablação, calibração e threshold
│   └── evaluation.py                   # Métricas no teste, análise de erros por nota, SHAP e gráficos
├── results/
│   ├── figures/                        # Gráficos gerados automaticamente pelo pipeline
│   └── metrics/                        # cv_results.csv e test_summary.json
├── run_pipeline.py                     # Executa todo o experimento via terminal
├── requirements.txt                    # Dependências do projeto
└── LICENSE
```

## Como executar

```bash
python -m venv .venv
source .venv/bin/activate  # No Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_pipeline.py
```

Para acompanhar a análise célula a célula, abra `notebooks/01_analise_e_modelagem.ipynb`.

## Decisões metodológicas

1. **Prevenção de *data leakage*:** A divisão estratificada 80/20 (`random_state=42`) é feita antes de qualquer pré-processamento. O `RobustScaler` e a criação de variáveis rodam dentro de um `sklearn.pipeline.Pipeline`, ajustados separadamente em cada fold. O `scale_pos_weight` do XGBoost também é calculado apenas sobre o conjunto de treino.
2. **Estatística não paramétrica na EDA:** Como as notas são ordinais e as variáveis químicas têm assimetria e outliers, a análise usa correlação de **Spearman** e teste **Mann-Whitney U** com correção de **Benjamini-Hochberg** (FDR) e tamanho de efeito *rank-biserial*. Os maiores separadores da classe Alta são `alcohol` (+0,6382), `volatile acidity` (-0,5438), `sulphates` (+0,4853) e `citric acid` (+0,4097).
3. **Validação cruzada repetida + estudo de ablação:** `LogisticRegression`, `RandomForest` e `XGBoost` são comparados em `RepeatedStratifiedKFold` (5 folds x 5 repetições) com e sem as 3 variáveis derivadas (`so2_ratio`, `total_acidity`, `alcohol_to_density`).
4. **Calibração e otimização de threshold:** Apenas sobre as previsões *out-of-fold* do treino, o modelo vencedor passa por `CalibratedClassifierCV` (sigmoide), reduzindo o Brier Score de `0,0860` para `0,0729`. Em seguida, o limiar de decisão é escolhido automaticamente na curva Precision-Recall para maximizar o F1-Score (`threshold = 0,2327`).

## Resultados obtidos

### Validação cruzada repetida (5x5 — conjunto de treino)

| Modelo | Feature Engineering | PR-AUC (média ± dp) | ROC-AUC | F1 (média ± dp) |
| :--- | :---: | :---: | :---: | :---: |
| RandomForest | Sim | 0,6931 ± 0,0542 | 0,9132 | 0,6102 ± 0,0546 |
| RandomForest | Não | 0,6906 ± 0,0636 | 0,9123 | 0,6149 ± 0,0626 |
| XGBoost | Não | 0,6566 ± 0,0635 | 0,9075 | 0,6111 ± 0,0432 |
| XGBoost | Sim | 0,6430 ± 0,0685 | 0,9071 | 0,6014 ± 0,0567 |
| LogisticRegression | Não | 0,5273 ± 0,0795 | 0,8768 | 0,5252 ± 0,0464 |
| LogisticRegression | Sim | 0,5264 ± 0,0829 | 0,8758 | 0,5145 ± 0,0482 |

O estudo de ablação mostra que o *feature engineering* reduziu a variância e deu ganho marginal de PR-AUC no Random Forest, mas não trouxe melhora para XGBoost nem para Regressão Logística.

### Avaliação final no conjunto de teste (229 amostras)

- **Modelo final:** Random Forest + Feature Engineering + Calibração Sigmoide (`threshold = 0,2327`)
- **PR-AUC:** `0,7365` (5,3x acima do baseline aleatório de `0,1397`)
- **ROC-AUC:** `0,8996`
- **F1-Score:** `0,6027` (`Precision = 0,5366` | `Recall = 0,6875`)
- **Acurácia:** `87,34%`
- **Brier Score:** `0,0710`
- **Matriz de confusão:** 178 VN, 19 FP, 10 FN, 22 VP

### Análise de erros por nota original

A inspeção dos erros no teste mostra que o modelo aprendeu bem o gradiente químico de qualidade:
- **100% dos vinhos nota 8** (3/3) foram corretamente aprovados.
- **100% dos vinhos nota 3 e 4** (6/6) e **97,9% dos nota 5** (93/95) foram corretamente rejeitados.
- **17 dos 19 Falsos Positivos (89,5%)** são vinhos nota 6 e **todos os 10 Falsos Negativos** são vinhos nota 7 — ou seja, os erros se concentram quase totalmente na fronteira imediata do corte (nota 6 vs. 7).

## Como ler o código rapidamente

- `src/data.py`: começa removendo `Id`, cria `y = (quality >= 7)` e implementa `run_eda_stats()` com Mann-Whitney U + Benjamini-Hochberg.
- `src/features.py`: `WineFeatureBuilder` herda de `BaseEstimator` e `TransformerMixin` para funcionar dentro do `Pipeline` junto com `RobustScaler`.
- `src/modeling.py`: `get_models()` define os 3 classificadores; `run_cv_ablation()` executa os 6 cenários de validação cruzada; `fit_calibrated_and_tune_threshold()` calibra e encontra o melhor corte sem usar o conjunto de teste.
- `src/evaluation.py`: calcula métricas finais, cruza erros por nota original, gera o gráfico `SHAP` com `TreeExplainer` e salva tudo em `results/`.
