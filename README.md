# MC847 — Trabalho Final: Modelos de recomendação e análise de espaços latentes

Trabalho final da disciplina **MC847 — Aprendizado Não Supervisionado** (IC/UNICAMP, 2º semestre de 2026), Prof. Marcos M. Raimundo.

Enunciado: <https://www.ic.unicamp.br/mraimundo/teaching/unsupervised-learning/projeto.html>

Andamento do trabalho e divisão das tarefas: [PLANO.md](PLANO.md).

## Estrutura

```
.
├── data/                                # MovieLens 100K, baixado automaticamente pelo notebook
├── figures/                             # figuras do relatório, geradas pelo notebook
├── unsupervised_assignment_2s2026.ipynb # notebook preenchido e executado
├── pyproject.toml                       # dependências
├── uv.lock                              # versões exatas, gerado pelo uv
├── .python-version                      # versão do Python usada (3.12)
├── PLANO.md                             # etapas e status do trabalho
├── relatorio/                           # relatório em LaTeX (relatorio.tex), usa as figuras de figures/
└── README.md
```

## Como reproduzir

Pré-requisito: [uv](https://docs.astral.sh/uv/getting-started/installation/) instalado.

```bash
# 1. Criar o ambiente
uv sync

# 2. Abrir o Jupyter Lab
uv run --with jupyter jupyter lab
```

No Jupyter, abra `unsupervised_assignment_2s2026.ipynb` e execute todas as células em ordem (*Run → Run All Cells*). Na primeira execução, o notebook baixa o MovieLens 100K para `data/`.

Para executar o notebook inteiro pelo terminal, gravando as saídas no próprio arquivo:

```bash
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 unsupervised_assignment_2s2026.ipynb
```

As sementes aleatórias são fixadas com `set_seed(42)`, então as tabelas e as figuras devem sair iguais. Todos os modelos rodam em CPU, inclusive o VAE do código de referência, que não move os tensores para a GPU. A validação cruzada usa vários processos em paralelo (`N_JOBS = 6` no notebook); ajuste esse valor ao número de núcleos e à memória da máquina. Os resultados não dependem de `N_JOBS`. A execução completa do notebook levou cerca de 61 minutos num processador de 12 núcleos com `N_JOBS = 6` (a maior parte na validação cruzada da fatoração e do PPCA). Depois do `uv sync` e do primeiro download dos dados, ela roda sem internet (`uv run --offline ...`).

## Dados

MovieLens 100K: F. M. Harper e J. A. Konstan. *The MovieLens Datasets: History and Context*. ACM TiiS 5(4), 2015. <https://doi.org/10.1145/2827872>
