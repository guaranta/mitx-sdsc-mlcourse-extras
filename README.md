# mitx-sdsc-mlcourse-extras

**MicroMasters SDSC — Curadoria [mlcourse.ai](https://github.com/Yorko/mlcourse.ai)**

Repositório de aprofundamento com **12 notebooks** organizados em três trilhas — árvores de decisão, séries temporais e gradiente estocástico — complementando os cursos formais do MicroMasters com exercícios práticos de Kaggle Academy.

---

## Objetivos de estudo

Este repositório existe para consolidar tópicos de ML aplicado que aparecem de forma distribuída no MicroMasters SDSC, mas ganham profundidade no [mlcourse.ai](https://github.com/Yorko/mlcourse.ai): como escolher splits em árvores de decisão, por que séries temporais exigem validação cronológica, e como o SGD conecta estatística (MLE) à otimização em escala. O estudante deve sair capaz de **implementar** (não só chamar API) um regressor SGD, **interpretar** importância de features em Random Forest, e **diagnosticar** overfitting em modelos de previsão temporal.

---

## Visão geral dos módulos

| Módulo | Notebooks | Datasets | README |
|--------|-----------|----------|--------|
| `decision-trees/` | **6** | Adult, mlbootcamp5, telecom | [decision-trees/README.md](decision-trees/README.md) |
| `time-series/` | **2** | wiki ML, ads, currency | [time-series/README.md](time-series/README.md) |
| `sgd/` | **4** | weights_heights, bank | [sgd/README.md](sgd/README.md) |
| `186501x-notes/` | índice | cross-ref | [186501x-notes/README.md](186501x-notes/README.md) |

---

## Figuras e interpretação

### Árvores de decisão — fronteira de decisão

![Partições axis-aligned de uma árvore](docs/figures/decision_boundary.png)

O gráfico mostra como uma árvore de profundidade 4 cria **regiões retangulares** no espaço de features — cada split é paralelo a um eixo. Isso explica por que árvores funcionam bem com features categóricas e interações não-lineares, mas sofrem em fronteiras diagonais suaves (onde k-NN ou modelos lineares com features polinomiais podem ser melhores). No mercado, essa interpretabilidade é valiosa em **credit scoring** e **churn prediction**, onde reguladores exigem explicar por que um cliente foi classificado.

### Séries temporais — page views

![Série de page views com tendência](docs/figures/time_series_ads.png)

A série `ads.csv` (mlcourse.ai) exibe **tendência crescente** e variação diária — típica de métricas de produto digital. O exercício ensina a nunca embaralhar dados temporais: o modelo deve prever o futuro a partir do passado. Aplicação direta: previsão de **tráfego em APIs**, **custo de inferência LLM** e **capacity planning** em infraestrutura.

### SGD — convergência do loss

![Curva MSE decrescente ao longo das iterações](docs/figures/sgd_convergence.png)

A curva mostra o MSE decrescendo ao longo de ~200 iterações de SGD em `weights_heights.csv`. A oscilação residual é característica do gradiente **estocástico** (mini-batches ou amostras individuais). Este mesmo mecanismo escala para milhões de parâmetros em redes neurais e fine-tuning de LLMs — a diferença é apenas a dimensionalidade e a taxa de aprendizado.

---

## Trilha decision-trees (6 notebooks)

| Notebook | O que você aprende |
|----------|-------------------|
| `assignment03_decision_trees` | Entropia, Gini, overfitting no UCI Adult |
| `assignment03_decision_trees_solution` | Solução comentada passo a passo |
| `assignment3_decision_trees` | Caso cardiovascular (Fall 2018) |
| `assignment3_optional_implement_dt` | **Implementação from scratch** |
| `topic3_decision_trees_kNN` | Trade-off bias-variance: árvores vs k-NN |
| `topic5_part2_random_forest` | Bagging, redução de variância |

**Conceito-chave:** `ΔI = I(parent) − (n_L/n)·I(L) − (n_R/n)·I(R)`

---

## Trilha time-series (2 notebooks)

| Notebook | O que você aprende |
|----------|-------------------|
| `assignment09_time_series` | Baseline, hold-out temporal, wiki pageviews |
| `topic9_part1_time_series_python` | Suavização exponencial, Holt-Winters |

**Regra de ouro:** validação temporal preserva ordem cronológica — shuffle invalida a avaliação.

---

## Trilha SGD (4 notebooks)

| Notebook | O que você aprende |
|----------|-------------------|
| `assignment04_linreg_optimization` | Forma fechada vs otimização iterativa |
| `assignment08_implement_sgd_regressor` | SGD implementado do zero |
| `topic4_linear_models_part1` | MLE gaussiana ↔ MSE |
| `topic8_sgd_hashing_vowpal_wabbit` | Features esparsas em escala |

**Update rule:** `θ_{t+1} = θ_t − η_t ∇L(θ_t)`

---

## Cross-ref 18.6501x

O módulo [`186501x-notes/`](186501x-notes/README.md) mapeia cada trilha ML aos notebooks de inferência do [mitx-186501x-inference-lab](https://github.com/guaranta/mitx-186501x-inference-lab) — convergência, MLE, testes de hipótese e drift.

---

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python docs/generate_figures.py
jupyter notebook decision-trees/notebooks/assignment03_decision_trees.ipynb
```

---

## Aprendizados e aplicação no mercado

Os três pilares deste repositório cobrem **80% dos modelos tabulares em produção**: árvores/ensembles para classificação interpretável (fraude, churn, risco), séries temporais para forecasting operacional (demanda, latência, custo), e SGD como motor de todo treinamento em escala (de regressão logística a LLMs). O diferencial não é usar `sklearn.fit()` — é entender **por que** a árvore faz aquele split, **por que** não se pode shuffle em séries temporais, e **como** a taxa de aprendizado controla convergência. Em posições de AI Engineer e CTO, essa base separa quem opera modelos de quem projeta **sistemas de ML confiáveis**: com validação correta, interpretabilidade regulatória e custo computacional previsível.

---

## Atribuição

Notebooks: [mlcourse.ai](https://github.com/Yorko/mlcourse.ai) (CC BY-NC-SA 4.0). Curadoria e figuras: Guarantã Almeida.

## Autor

**Guarantã Almeida** — [github.com/guaranta](https://github.com/guaranta)
