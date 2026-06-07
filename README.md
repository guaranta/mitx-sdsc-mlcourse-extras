# mitx-sdsc-mlcourse-extras

**MicroMasters SDSC — Curadoria [mlcourse.ai](https://github.com/Yorko/mlcourse.ai)**

Exercícios avançados organizados por tópico: árvores de decisão, séries temporais e gradiente estocástico — com índice cruzado ao [mitx-186501x-inference-lab](https://github.com/guaranta/mitx-186501x-inference-lab).

---

## Curadoria por módulo

### Decision trees (`decision-trees/`)

| Notebook | Foco técnico |
|----------|--------------|
| `assignment03_decision_trees` | Entropia, Gini, overfitting em UCI Adult |
| `topic3_decision_trees_kNN` | Árvores vs k-NN — bias-variance |

**Conceito-chave:** split escolhe feature `j` e threshold `t` que maximizam redução de impureza:
```
ΔI = I(parent) − (n_L/n)·I(L) − (n_R/n)·I(R)
```

### Time series (`time-series/`)

| Notebook | Foco técnico |
|----------|--------------|
| `assignment09_time_series` | Baseline, hold-out temporal |
| `topic9_part1_time_series_python` | Suavização exponencial, Holt-Winters |

**Regra:** nunca shuffle em séries temporais — validação respeita ordem cronológica.

### SGD (`sgd/`)

| Notebook | Foco técnico |
|----------|--------------|
| `assignment08_implement_sgd_regressor` | Implementação from scratch |
| `topic8_sgd_hashing_vowpal_wabbit` | SGD em alta dimensão |

**Update rule:**
```
θ_{t+1} = θ_t − η_t ∇L(θ_t)
```

---

## Cross-ref 18.6501x

Ver [`186501x-notes/README.md`](186501x-notes/README.md) — mapa ML ↔ inferência (MLE, convergência, drift).

## Atribuição

Notebooks: **mlcourse.ai** (CC BY-NC-SA 4.0). Curadoria: Guarantã Almeida.

## Setup

```bash
pip install -r requirements.txt
jupyter notebook decision-trees/notebooks/
```

## Autor

**Guarantã Almeida** — [github.com/guaranta](https://github.com/guaranta)
