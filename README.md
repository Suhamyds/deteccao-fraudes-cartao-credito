# Detecção de Fraudes em Transações de Cartão de Crédito

Projeto prático de Machine Learning para detecção de fraudes em transações de cartão de crédito utilizando o dataset `creditcard.csv` (carregado diretamente da fonte oficial via URL, sem versionar o arquivo CSV no repositório).

## 1. O Problema e o Desbalanceamento
O dataset possui forte desbalanceamento de classes: apenas **0,17%** das transações são fraudes (`Class = 1`) e cerca de **99,83%** são transações normais (`Class = 0`).

Em cenários assim, a **acurácia engana**: um modelo que previsse "não é fraude" para tudo teria acurácia altíssima, mas falharia no objetivo principal. Por isso, a avaliação priorizou as métricas da classe de fraude (`Class = 1`) — **Recall**, **Precision** e **F1-score** — além de curvas **ROC** e **Precisão-Recall (PR-AUC)**, considerando o trade-off entre detectar fraudes reais e evitar falsos alertas para clientes legítimos.

## 2. Preparação dos Dados e Prevenção de Vazamento (*Data Leakage*)
- Criação da variável `Amount_log` com `np.log1p(df["Amount"])` para lidar com a assimetria dos valores monetários.
- Separação treino/teste com `train_test_split(..., stratify=y, random_state=42)` **antes** de ajustes de escala ou balanceamento, preservando a proporção da classe minoritária.
- Uso de `ColumnTransformer` e `Pipeline` do `scikit-learn` para aplicar `StandardScaler` em `Time` e `Amount_log` mantendo as variáveis `V1`–`V28` (transformadas via PCA), garantindo reprodutibilidade e evitando vazamento de dados do conjunto de teste para o treino.

## 3. Comparação entre Modelos (Classe `1` — Fraude)
Resumo dos resultados no conjunto de teste (`support = 148` fraudes):

| Modelo / Limiar | Precision (`1`) | Recall (`1`) | F1-score (`1`) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Regressão Logística (limiar `0.5`) | `0.8571` | `0.6081` | `0.7115` | `0.7077` |
| Regressão Logística (limiar `0.3`) | `0.7869` | `0.6486` | `0.7111` | `0.7077` |
| Random Forest (`class_weight="balanced"`, limiar `0.5`) | `0.9720` | `0.7027` | `0.8157` | `0.8194` |
| XGBoost (`scale_pos_weight`, limiar `0.5`) | `0.8788` | `0.7838` | `0.8286` | `0.8400` |
| XGBoost (`scale_pos_weight`, limiar `0.3`) | `0.8676` | `0.7973` | `0.8310` | `0.8400` |

## 4. Limiar de Decisão e Explicabilidade com SHAP
- Reduzir o limiar de classificação de `0.5` para `0.3` no **XGBoost** elevou o **Recall** da classe de fraude de `0.7838` para `0.7973` e o **F1-score** para `0.8310`, com perda mínima de precisão (`0.8788` para `0.8676`).
- A análise com **SHAP** (`TreeExplainer`) destacou o peso das componentes `V14`, `V4`, `V12`, `V10`, `V3` e `V11`, além de `Time` e `Amount_log`, mostrando como os valores das variáveis empurram a previsão a favor ou contra a classe de fraude.

## 5. O Que Mudei em Relação à Aula
- Estruturei o fluxo com `train_test_split(..., stratify=y)` logo no início e encapsulei pré-processamento e modelagem em `Pipeline` (`ColumnTransformer`) para evitar *data leakage* e organizar a comparação entre modelos na mesma base de teste.
- Comparei o impacto da redução do limiar (`0.5` vs. `0.3`) tanto no baseline de Regressão Logística quanto no XGBoost, registrando o trade-off entre Recall e Precision na classe minoritária.
