# Plano do projeto

Acompanhamento das etapas do trabalho final. **Prazo: 30/11/2026, 23h59.**
Enunciado: <https://www.ic.unicamp.br/mraimundo/teaching/unsupervised-learning/projeto.html>

**Status:** ⬜ Pendente · 🟡 Em andamento · ✅ Concluído

**Como usar:** ao começar uma tarefa, marque 🟡 e coloque seu nome em *Resp.*. Ao terminar, marque ✅ e anote em *Notas* o que ficou decidido (hiperparâmetros escolhidos, resultado principal, arquivo de figura...). Commite este arquivo junto com o trabalho.

## Regras do protocolo (valem para tudo)

- Escrever **hipótese e previsão antes** de rodar cada experimento.
- Divisão 80/20 estratificada por usuário com `split_ratings`, e `set_seed(42)` em todo experimento.
- Hiperparâmetros escolhidos por **validação cruzada K-fold dentro do treino**. O **teste é usado uma vez só**, depois de retreinar com todo o treino.
- Métricas: RMSE (principal) e MAE, com previsões limitadas a [1, 5]. NLL nos modelos probabilísticos. Métrica de lista conforme a seção 0.
- Intervalos de confiança: média ± desvio padrão entre os folds ou bootstrap no teste.
- Variar **uma coisa de cada vez**.
- Separar o que o resultado diz sobre a **previsão** do que diz sobre o **espaço latente**.

## 0. Setup e decisões gerais

| # | Tarefa | Status | Resp. | Notas |
|---|--------|--------|-------|-------|
| 0.1 | Repositório, ambiente uv, README | ✅ | Gabriel | Python 3.12; torch com CUDA e fallback para CPU |
| 0.2 | Funções utilitárias comuns: CV K-fold, bootstrap de IC, métrica de lista, cronômetro | ⬜ | | |
| 0.3 | Definir a métrica de lista: qual (P@10, HR@10 ou NDCG@10), o que conta como acerto (ex.: nota de teste ≥ 4) e quais filmes são candidatos (ex.: não avaliados no treino) | ⬜ | | Registrar aqui a decisão |
| 0.4 | Escolher K da validação cruzada e grades de hiperparâmetros | ⬜ | | |

## 1. Exploração dos dados (vai para a seção 1 do relatório)

| # | Tarefa | Status | Resp. | Notas |
|---|--------|--------|-------|-------|
| 1.1 | Distribuição das notas e esparsidade | ⬜ | | |
| 1.2 | Sinais de ausência não aleatória: notas por usuário e por filme (cauda longa), relação entre popularidade e nota média | ⬜ | | |
| 1.3 | Perfil dos metadados: idade, gênero e ocupação dos usuários; gêneros e ano dos filmes | ⬜ | | |

## 2. Etapa 1: baselines e fatoração de matrizes

| # | Tarefa | Status | Resp. | Notas |
|---|--------|--------|-------|-------|
| 2.1 | **Baseline aditiva** (`BaselineModel`): CV de λ_u e λ_i, RMSE/MAE no teste, análise dos vieses aprendidos | ⬜ | | |
| 2.2 | **PCA com imputação** (`ImputedPCA`): CV de k, curva de RMSE × k, discussão sobre a distorção da imputação | ⬜ | | |
| 2.3 | **Fatoração de matrizes** (`MatrixFactorization`): CV de k, λ_b e λ_z | ⬜ | | |
| 2.4 | Fatoração **com × sem vieses** (`use_biases=False`): quanto vem dos efeitos aditivos e quanto das interações latentes | ⬜ | | |
| 2.5 | **Métrica de lista** para todos os modelos que preveem nota. O menor RMSE gera as melhores listas? | ⬜ | | |
| 2.6 | Discussões da Etapa 1 escritas no notebook | ⬜ | | |

## 3. Etapa 2: modelos probabilísticos

| # | Tarefa | Status | Resp. | Notas |
|---|--------|--------|-------|-------|
| 3.1 | **PPCA** (EM em matriz esparsa): CV de k e σ²; RMSE, MAE e NLL; o menor RMSE coincide com a melhor NLL? | ⬜ | | |
| 3.2 | **VAE linear × PPCA** com os mesmos k e σ² (RMSE, MAE e NLL no teste) | ⬜ | | |
| 3.3 | **VAE não linear** (camada oculta com Tanh): melhora ou sobreajusta? | ⬜ | | |
| 3.4 | **Sensibilidade**: variar um hiperparâmetro de cada vez (β, σ² ou k) | ⬜ | | |
| 3.5 | **Convergência**: curvas de `history` do VAE e do EM do PPCA | ⬜ | | |
| 3.6 | **Tempo** de treino e de inferência: fatoração (SGD), PPCA, VAE linear e não linear. O que escalaria para milhões de interações? | ⬜ | | |
| 3.7 | Tabela final com todos os modelos no teste, com IC: RMSE, MAE, NLL e métrica de lista | ⬜ | | |
| 3.8 | Discussões da Etapa 2 escritas no notebook | ⬜ | | |

## 4. Análise dos espaços latentes (Tarefa 2.3)

Modelos: PCA com imputação, fatoração, PPCA e VAE (para filmes, VAE linear com `item_embeddings`), todos com o mesmo k.

| # | Tarefa | Status | Resp. | Notas |
|---|--------|--------|-------|-------|
| 4.1 | Extrair os vetores de usuários (z_u) e de filmes (w_i) de cada modelo | ⬜ | | |
| 4.2 | Projeções 2D com PCA e t-SNE, coloridas por metadados (idade, gênero, ocupação; gêneros, ano, popularidade) | ⬜ | | |
| 4.3 | Medição **sem vazamento** (CV): Ridge → R² para variáveis contínuas; LogisticRegression → ROC-AUC para categorias | ⬜ | | |
| 4.4 | Comparação entre espaços: correlação de distâncias e Jaccard dos k vizinhos mais próximos de cada filme (ou alinhamento de Procrustes) | ⬜ | | |
| 4.5 | Discussão: que informação cada espaço organiza melhor? | ⬜ | | |

## 5. Etapa 3: projeto do grupo

| # | Tarefa | Status | Resp. | Notas |
|---|--------|--------|-------|-------|
| 5.1 | Escolher a investigação (sugestões A: IPW/ausência não aleatória · B: metadados no prior · C: geometria da compatibilidade · D: β-VAE e estrutura latente · ou outra) | ⬜ | | |
| 5.2 | Escrever **antes de rodar**: pergunta, hipótese, experimento (referência × mudança), previsão e o que refutaria a hipótese | ⬜ | | |
| 5.3 | Implementar | ⬜ | | |
| 5.4 | Rodar seguindo o protocolo (CV, IC) | ⬜ | | |
| 5.5 | Comparar o que foi previsto com o que foi observado; o que isso ensina sobre a previsão e sobre o espaço latente | ⬜ | | |

## 6. Relatório (PDF, 10 a 15 páginas de conteúdo)

| # | Seção | Tamanho | Status | Resp. | Notas |
|---|-------|---------|--------|-------|-------|
| 6.0 | Escolher a ferramenta (LaTeX/Overleaf, Docs...) e montar o esqueleto | — | ⬜ | | |
| 6.1 | Problema, dados e protocolo | ~1 p. | ⬜ | | |
| 6.2 | Modelos e suposições (baseline, PCA, fatoração, PPCA, VAE; determinístico × probabilístico) | 2–3 p. | ⬜ | | |
| 6.3 | Resultados das Etapas 1 e 2 | 3–4 p. | ⬜ | | |
| 6.4 | Análise dos espaços latentes | 2–3 p. | ⬜ | | |
| 6.5 | Projeto do grupo | ~3 p. | ⬜ | | |
| 6.6 | Conclusões (achados, limitações, próximos passos) | ~1 p. | ⬜ | | |
| 6.7 | Referências: MovieLens, Schnabel et al. 2016, Rendle et al. 2020, bibliotecas usadas... | — | ⬜ | | |
| 6.8 | Revisão final (páginas, figuras legíveis, tabelas com IC) | — | ⬜ | | |

## 7. Entrega

| # | Tarefa | Status | Resp. | Notas |
|---|--------|--------|-------|-------|
| 7.1 | Rodar o notebook do zero (*Restart & Run All*) e commitar com as saídas | ⬜ | | |
| 7.2 | Clonar o repositório limpo e reproduzir com `uv sync` | ⬜ | | |
| 7.3 | Submeter o PDF e o link do repositório até 30/11, às 23h59 | ⬜ | | |

## Registro de decisões

Anote aqui as decisões que afetam mais de uma tarefa, com data.

| Data | Decisão | Motivo |
|------|---------|--------|
| 27/11 | Manter `pyproject.toml` e notebook do professor sem alterar a configuração; torch com CUDA e fallback para CPU | Reprodutibilidade igual à do enunciado; um integrante tem GPU NVIDIA |
