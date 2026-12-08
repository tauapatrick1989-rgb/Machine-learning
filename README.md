# Machine-learning

# Predição e Classificação da Qualidade de Vinhos 

Este projeto desenvolve uma esteira completa de Ciência de Dados para classificar a qualidade de amostras de vinho com base em suas características físico-químicas, convertendo o desafio em uma tomada de decisão automatizada para produtores vitivinícolas.

---

##  Objetivo de Negócio e Formulação Analítica
A avaliação sensorial humana é subjetiva e de alto custo. O objetivo deste projeto é prever se um vinho pertence à categoria de **Alta Qualidade** (nota ≥ 7) ou **Baixa/Média Qualidade** (nota < 7), utilizando o *Wine Quality Dataset* (Kaggle).

### Principais Destaques do Projeto
- **Tratamento do Desbalanceamento Severo:** Cerca de 13,9% dos 1.143 registros deste conjunto são da classe positiva (≥7). Empregamos `StratifiedKFold`, ponderação de classes (`class_weight='balanced'`) e otimização focada em **F1-Score** e **PR-AUC**.
- **Modelagem Comparativa:** Treinamento e avaliação cruzada de 3 algoritmos: Regressão Logística, Random Forest e XGBoost.
- **Storytelling Enológico:** Interpretação da influência química de cada parâmetro (teor alcoólico, acidez volátil e sulfatos) com impacto direto na linha de produção.

---

##  Arquitetura do Repositório
```text
Machine-learning/
├── data/              # Dados brutos e processados
├── notebooks/         # Notebooks de EDA, pré-processamento e modelagem
├── src/               # Código modularizado (loaders, transformers, models, eval)
├── results/           # Gráficos de alta resolução e relatórios de métricas
├── presentation/      # Slides em PDF da Apresentação Executiva
├── requirements.txt   # Dependências do projeto
└── README.md          # Documentação central
```

---

##  Como Executar o Projeto

1. Clone o repositório:
```bash
git clone https://github.com/tauapatrick1989-rgb/Machine-learning.git
cd Machine-learning
```

2. Crie e ative um ambiente virtual:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou: venv\Scriptsctivate  # Windows
```

3. Instale as dependências:
```bash
pip install -r requirements.txt
```

4. Execute os notebooks na pasta `notebooks/` ou rode o script principal.

---

##  Principais Conclusões Enológicas
1. **Teor Alcoólico:** Principal vetor de qualidade (+0.48 de correlação). Uvas bem maturadas atingem equilíbrio ótimo entre álcool e corpo.
2. **Acidez Volátil:** Principal degradador de qualidade (-0.40). Níveis elevados de ácido acético denunciam contaminação bacteriana.
3. **Melhor Modelo:** O **Random Forest Classifier** obteve o melhor equilíbrio operacional com F1-Score de 0.63 e ROC-AUC de 0.89 na base de teste.