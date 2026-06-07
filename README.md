# mitx-sdsc-mlcourse-extras

**MicroMasters SDSC — Curadoria mlcourse.ai**

Exercícios avançados do MicroMasters em Statistics and Data Science: árvores de decisão, séries temporais e gradiente estocástico.

| Módulo | Notebooks | Tópico |
|--------|-----------|--------|
| `decision-trees/` | `assignment03`, `topic3` | Decision trees, k-NN |
| `time-series/` | `assignment09`, `topic9_part1` | Séries temporais, suavização |
| `sgd/` | `assignment08`, `topic8` | SGD regressor, `θ_{t+1} = θ_t − η∇L` |
| `186501x-notes/` | Índice cruzado | Link ao [mitx-186501x-inference-lab](https://github.com/guaranta/mitx-186501x-inference-lab) |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook decision-trees/notebooks/
```

## Atribuição

Notebooks baseados em [mlcourse.ai](https://github.com/Yorko/mlcourse.ai) (CC BY-NC-SA 4.0). Curadoria e organização para portfólio MITx.

## Portfólio

- [Portfolio AI Engineer / CTO](https://portfolio-ai-cto-guaranta.netlify.app)
- [Mapa dos 11 repos](docs/micromasters-map.md)

## Autor

**Guarantã Almeida** — [github.com/guaranta](https://github.com/guaranta)
