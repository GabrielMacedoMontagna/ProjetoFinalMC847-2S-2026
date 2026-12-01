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
| 0.2 | Funções utilitárias comuns: CV K-fold, bootstrap de IC, métrica de lista, cronômetro | ✅ | Gabriel | Seção "Protocolo experimental" do notebook. Uso: `grid_search(Modelo, {"param": [...]}, train_df)` → retreinar com o melhor → `bootstrap_test({"nome": modelo, ...}, train_df, test_df, N_USERS, N_ITEMS)` → `format_ci(tabela)`; `paired_difference(amostras, "A", "B")` compara dois modelos. Nos modelos probabilísticos, use `grid_search(..., sort_by="val_nll_mean")` para escolher pela NLL |
| 0.3 | Definir a métrica de lista: qual (P@10, HR@10 ou NDCG@10), o que conta como acerto (ex.: nota de teste ≥ 4) e quais filmes são candidatos (ex.: não avaliados no treino) | ✅ | Gabriel | **Hit-Rate@10** é a principal, como na Aula 10; NDCG@10, P@10 e R@10 também são calculadas. Acerto: nota de teste ≥ 4. Candidatos: todos os filmes não avaliados no treino. Ranking pela nota prevista sem o clip. Usuários sem filme relevante no teste (14 de 943) ficam fora das médias. `PopularityModel` serve de referência |
| 0.4 | Escolher K da validação cruzada e grades de hiperparâmetros | ✅ | Gabriel | K = 5 (`N_FOLDS`). As grades de cada modelo são definidas na própria tarefa. Custo medido em CPU com os padrões: MF ≈ 2,2 s/época (20 épocas ≈ 45 s → ≈ 4 min por configuração na CV), PPCA (k=10, 100 iterações) ≈ 35 s, VAE (k=10, 300 épocas) ≈ 26 s. Manter as grades pequenas (ou fazer em etapas: grossa e depois fina) |

## 1. Exploração dos dados (vai para a seção 1 do relatório)

| # | Tarefa | Status | Resp. | Notas |
|---|--------|--------|-------|-------|
| 1.1 | Distribuição das notas e esparsidade | ✅ | Gabriel | Média 3,53 (dp 1,13), moda 4 (34%), notas 1–2 = 17%. Densidade 6,3%; mediana de 65 notas/usuário e 27/filme; 20% dos filmes com < 5 notas. `figures/eda_distribuicoes.png` |
| 1.2 | Sinais de ausência não aleatória: notas por usuário e por filme (cauda longa), relação entre popularidade e nota média | ✅ | Gabriel | 10% filmes mais populares = 43% das notas (Gini 0,63). Spearman popularidade × nota média = 0,50 (usuários: −0,06). Filmes do teste têm em média 136 notas no treino, contra 48 de um filme qualquer → teste enviesado para populares. `figures/eda_mnar.png`. Nota original: calcular a correlação de Spearman entre número de notas e nota média do filme (a Aula 10 achou 0,29 no MovieLens maior). Ela é compatível com MNAR, mas não prova (filmes bons também atraem público) |
| 1.3 | Perfil dos metadados: idade, gênero e ocupação dos usuários; gêneros e ano dos filmes | ✅ | Gabriel | 71% masculino (usar ROC-AUC); idade mediana 31; student = 196. Anos concentrados em 1993–98; 50% dos filmes têm > 1 gênero; gêneros raros (Fantasy 22, Film-Noir 24, Western 27) terão AUC ruidosa. `figures/eda_metadados.png` |

## 2. Etapa 1: baselines e fatoração de matrizes

| # | Tarefa | Status | Resp. | Notas |
|---|--------|--------|-------|-------|
| 2.1 | **Baseline aditiva** (`BaselineModel`): CV de λ_u e λ_i, RMSE/MAE no teste, análise dos vieses aprendidos | ✅ | Gabriel | λ_u=5, λ_i=2 (superfície plana). Teste: RMSE 0,935, MAE 0,738 (média global: 1,122). dp(b_i)=0,51 > dp(b_u)=0,37; b_i × popularidade: Spearman 0,30; filmes com 5–6 notas no topo de b_i. Mesma lista para todos. `figures/baseline_vieses.png` |
| 2.2 | **PCA com imputação** (`ImputedPCA`): CV de k, curva de RMSE × k, discussão sobre a distorção da imputação | ✅ | Gabriel | k=10 (curva em U, ganhos decrescentes). Teste: RMSE 0,973, **pior que a baseline** (+0,038 [0,024; 0,055]). 94,9% das entradas imputadas; 10 componentes explicam 15,3%. Listas péssimas (Hit@10 0,02): recomenda filmes com 1 nota. `figures/pca_curva_k.png` |
| 2.3 | **Fatoração de matrizes** (`MatrixFactorization`): CV de k, λ_b e λ_z | ✅ | Gabriel | k=50, λ_z=0,1, λ_b=0,1 (na borda, ver 2.3b). Teste: RMSE 0,918 [0,901; 0,936], MAE 0,725; −0,017 [−0,021; −0,015] vs baseline. λ_z pequeno → sobreajuste. CV em paralelo (`N_JOBS`), ~14 min |
| 2.3b | *(Opcional)* **Estender a grade da fatoração**: k ∈ {50, 100} × λ_z ∈ {0,1; 0,2; 0,3}, λ_b = 0,1 | ⬜ | | O melhor ponto da CV (k=50, λ_z=0,1, val RMSE 0,9295 ± 0,0065) ficou na **borda** da grade. As 4 melhores configurações diferem em ~0,002, bem abaixo do dp entre folds (~0,007), então o ganho esperado é pequeno. Custo: ~5–7 min (6 processos) + mais tempo na execução final. **Fazer antes da 4.x (espaço latente)**, que usa a fatoração final; se feito depois, refazer a 4.x. GPU não ajuda: o SGD é um loop em Python na CPU |
| 2.4 | Fatoração **com × sem vieses** (`use_biases=False`): quanto vem dos efeitos aditivos e quanto das interações latentes | ✅ | Gabriel | Sem vieses: k=10, λ_z=0,05, RMSE 0,928 (+0,010 [0,001; 0,024]). **91% do ganho de RMSE vem dos vieses** (média→vieses 0,186; vieses→fatores 0,017) |
| 2.5 | **Métrica de lista** para todos os modelos que preveem nota. O menor RMSE gera as melhores listas? | ✅ | Gabriel | **Não**: Popularidade Hit@10 0,64 > MF sem vieses 0,45 > MF com vieses 0,39 > baseline 0,28 ≫ PCA 0,02. A MF sem vieses tem RMSE pior mas lista melhor e mais personalizada (485 filmes distintos vs 93). Média global fica fora das listas (`skip_lists`): prevê a mesma nota para tudo |
| 2.6 | **Robustez a sementes**: retreinar o melhor modelo de cada tipo com 5 sementes e reportar a variação de RMSE e Hit@10 | ✅ | Gabriel | MF: RMSE 0,918 ± 0,001, Hit@10 0,369 ± 0,018; VAE linear: RMSE 0,930 ± 0,003 |
| 2.7 | Discussões da Etapa 1 escritas no notebook | ✅ | Gabriel | Hipóteses antes de cada tarefa + discussões 1.1, 1.2 e 1.3 no notebook |

## 3. Etapa 2: modelos probabilísticos

| # | Tarefa | Status | Resp. | Notas |
|---|--------|--------|-------|-------|
| 3.1 | **PPCA** (EM em matriz esparsa): CV de k e σ²; RMSE, MAE e NLL; o menor RMSE coincide com a melhor NLL? | ✅ | Gabriel | RMSE: k=2, σ²=1,5; NLL: k=2, σ²=1,0 (não coincidem). Teste: RMSE 0,928, NLL 1,416 (escolhido pela NLL: 0,930 / 1,360). σ²≈1 calibrado (cobertura de 92,8% do IC 90%). tr Σ_u × nº de notas: Spearman −0,97 |
| 3.1b | *(Opcional)* **Rever a grade do PPCA**: expandir na direção do ótimo e/ou reduzir o custo | ⬜ | | Grade atual: k ∈ {2, 5, 10, 20} × σ² ∈ {0,5; 0,8; 1,0; 1,5}. O melhor RMSE (k=2, σ²=1,5; val 0,943 ± 0,007) ficou na **borda** (menor k, maior σ²); a melhor NLL é k=2, σ²=1,0 (1,376). **Expandir**: k ∈ {1, 2, 3} e σ² ∈ {2; 3} (k pequeno custa ~11 s por treino). **Reduzir**: tirar k=20 (4–6,5 min por treino, a maior parte dos 25 min da CV) e σ²=0,5 (sempre o pior). Se mudar o k/σ² escolhido, refazer 3.2–3.7 e a 4.x, que usam o ponto do PPCA |
| 3.2 | **VAE linear × PPCA** com os mesmos k e σ² (RMSE, MAE e NLL no teste) | ✅ | Gabriel | Com 1000 épocas: VAE linear ≈ PPCA (RMSE 0,929 vs 0,928; NLL 1,416 vs 1,416; diferenças não significativas) |
| 3.3 | **VAE não linear** (camada oculta com Tanh): melhora ou sobreajusta? | ✅ | Gabriel | Sobreajusta: camada oculta 32 (CV), teste RMSE 1,024 (+0,094 vs linear); ELBO sobe e val piora com mais épocas |
| 3.4 | **Sensibilidade**: variar um hiperparâmetro de cada vez (β, σ² ou k) | ✅ | Gabriel | β: U com mínimo em 1 (k=2); k: melhor k=2, mais dimensões pioram. `figures/vae_sensibilidade.png` |
| 3.5 | **Convergência**: curvas de `history` do VAE e do EM do PPCA | ✅ | Gabriel | VAE com 300 épocas (padrão) **não convergia** → `VAE_EPOCHS = 1000` (linear estabiliza). EM converge em 10–25 iterações. `figures/convergencia_vae_ppca.png` |
| 3.6 | **Tempo** de treino e de inferência: fatoração (SGD), PPCA, VAE linear e não linear. O que escalaria para milhões de interações? | ✅ | Gabriel | Treino: MF 27,8 s; PPCA (k=2) 9,1 s; VAE linear 24,0 s; não linear 26,1 s. PPCA com k=20: 4–6 min por treino |
| 3.7 | Tabela final com todos os modelos no teste, com IC: RMSE, MAE, NLL e métrica de lista | ✅ | Gabriel | Tabela no notebook e na Tabela 1 do relatório |
| 3.8 | Discussões da Etapa 2 escritas no notebook | ✅ | Gabriel | Discussões 2.1 e 2.2 no notebook |

## 4. Análise dos espaços latentes (Tarefa 2.3)

Modelos: PCA com imputação, fatoração, PPCA e VAE (para filmes, VAE linear com `item_embeddings`), todos com o mesmo k.

| # | Tarefa | Status | Resp. | Notas |
|---|--------|--------|-------|-------|
| 4.1 | Extrair os vetores de usuários (z_u) e de filmes (w_i) de cada modelo | ✅ | Gabriel | k=10 nos quatro modelos |
| 4.2 | Projeções 2D com PCA e t-SNE, coloridas por metadados (idade, gênero, ocupação; gêneros, ano, popularidade) | ✅ | Gabriel | Popularidade é o mais visível; ilhas de filmes raros no t-SNE; sem gradiente de idade |
| 4.3 | Medição **sem vazamento** (CV): Ridge → R² para variáveis contínuas; LogisticRegression → ROC-AUC para categorias | ✅ | Gabriel | Popularidade: R² 0,62 só no PCA (na MF, está na norma: Spearman 0,75); gêneros: PCA 0,71, PPCA 0,68, VAE 0,67 > só popularidade 0,62 > MF 0,60 |
| 4.4 | Comparação entre espaços: correlação de distâncias e Jaccard dos k vizinhos mais próximos de cada filme (ou alinhamento de Procrustes) | ✅ | Gabriel | PPCA ≈ VAE (corr. distâncias 0,81 nos filmes com ≥ 50 notas; 0,73 em todos); Jaccard 0,01–0,14 (aleatório 0,003). Bug dos vetores nulos corrigido: 186 filmes excluídos da correlação |
| 4.6 | **Estabilidade entre sementes**: treinar o mesmo modelo com sementes diferentes e medir o Jaccard dos vizinhos e o cosseno dos fatores alinhados | 🟡 | Gabriel | Coberto pela Etapa 3 só para o VAE linear (ARI e Jaccard entre 3 sementes, por β); para os outros modelos, não implementado — Aula 10: "No trabalho final, repitam o teste nos seus" |
| 4.5 | Discussão: que informação cada espaço organiza melhor? | ✅ | Gabriel | Discussão no notebook e na Seção 4 do relatório |

## 5. Etapa 3: projeto do grupo

| # | Tarefa | Status | Resp. | Notas |
|---|--------|--------|-------|-------|
| 5.1 | Escolher a investigação (sugestões A: IPW/ausência não aleatória · B: metadados no prior · C: geometria da compatibilidade · D: β-VAE e estrutura latente · ou outra) | ✅ | Gabriel | Sugestão D: β-VAE e estrutura do espaço latente dos usuários |
| 5.2 | Escrever **antes de rodar**: pergunta, hipótese, experimento (referência × mudança), previsão e o que refutaria a hipótese | ✅ | Gabriel | No notebook (Tarefa 3.1) e na Seção 5 do relatório, escritas antes de rodar |
| 5.3 | Implementar | ✅ | Gabriel | 7 β × 3 sementes no fold 0; dimensões ativas, KL, probes, ARI/Jaccard entre sementes |
| 5.4 | Rodar seguindo o protocolo (CV, IC) | ✅ | Gabriel | U em β com mínimo em 2 (k=10); colapso só com β ≥ 4; estabilidade sobe até β=2–4; metadados caem com β ≥ 4 |
| 5.5 | Comparar o que foi previsto com o que foi observado; o que isso ensina sobre a previsão e sobre o espaço latente | ✅ | Gabriel | Hipótese de "mais legível" **refutada** pelo critério (c). Notebook e Seção 5 do relatório |

## 6. Relatório (PDF, 10 a 15 páginas de conteúdo)

| # | Seção | Tamanho | Status | Resp. | Notas |
|---|-------|---------|--------|-------|-------|
| 6.0 | Escolher a ferramenta (LaTeX/Overleaf, Docs...) e montar o esqueleto | — | ✅ | Gabriel | LaTeX em `relatorio/relatorio.tex` (pdflatex/latexmk instalados). Pendências marcadas com `\res{...}`: `grep -n '\\res{' relatorio/relatorio.tex` |
| 6.1 | Problema, dados e protocolo | ~1 p. | ✅ | Gabriel | Rascunho completo |
| 6.2 | Modelos e suposições (baseline, PCA, fatoração, PPCA, VAE; determinístico × probabilístico) | 2–3 p. | ✅ | Gabriel | Rascunho completo |
| 6.3 | Resultados das Etapas 1 e 2 | 3–4 p. | ✅ | Gabriel | Escrita com os resultados |
| 6.4 | Análise dos espaços latentes | 2–3 p. | ✅ | Gabriel | Escrita com os resultados |
| 6.5 | Projeto do grupo | ~3 p. | ✅ | Gabriel | Escrita com os resultados |
| 6.6 | Conclusões (achados, limitações, próximos passos) | ~1 p. | ✅ | Gabriel | Escrita com os resultados |
| 6.7 | Referências: MovieLens, Schnabel et al. 2016, Rendle et al. 2020, bibliotecas usadas... | — | ✅ | Gabriel | 14 referências no relatório (thebibliography) |
| 6.8 | Revisão final (páginas, figuras legíveis, tabelas com IC) | — | 🟡 | Gabriel | PDF compilado (13 páginas, sem erros). Falta: nomes/RAs e a declaração de uso de ferramentas (em vermelho no PDF) |

## 7. Entrega

| # | Tarefa | Status | Resp. | Notas |
|---|--------|--------|-------|-------|
| 7.1 | Rodar o notebook do zero (*Restart & Run All*) e commitar com as saídas | ✅ | Gabriel | 30/11, 19h12–20h13 (61 min, offline, N_JOBS=6): 37 células, 0 erros; números iguais aos do relatório |
| 7.2 | Clonar o repositório limpo e reproduzir com `uv sync` | ✅ | | 30/11: clone do commit 00f59d4, `uv sync --locked` sem erros, imports ok (torch com CUDA, cai para CPU sem GPU) |
| 7.3 | Submeter o PDF e o link do repositório até 30/11, às 23h59 | ⬜ | | |

## Registro de decisões

Anote aqui as decisões que afetam mais de uma tarefa, com data.

| Data | Decisão | Motivo |
|------|---------|--------|
| 27/11 | Manter `pyproject.toml` e notebook do professor sem alterar a configuração; torch com CUDA e fallback para CPU | Reprodutibilidade igual à do enunciado; um integrante tem GPU NVIDIA |
| 27/11 | Código novo entra em células próprias, sem mexer nas células do professor | Facilita a correção e evita divergir do código de referência |
| 27/11 | CV com K = 5, estratificada por usuário; a 1ª aparição de cada filme fica sempre no treino do fold | Mesma lógica de `split_ratings`; os modelos são transdutivos e precisam ter visto todo usuário e todo filme |
| 27/11 | IC por bootstrap de **usuários** no teste (1000 reamostragens, percentil 95%), pareado entre modelos | Notas do mesmo usuário são correlacionadas; o pareamento permite testar a diferença A − B |
| 27/11 | Lista: acerto = nota de teste ≥ 4, candidatos = não avaliados no treino | Definição da tarefa 1.3; o viés de popularidade dessa escolha é discutido no relatório |
| 29/11 | Hit-Rate@10 passa a ser a métrica de lista principal (antes NDCG@10) | É a métrica e a definição usadas pelo professor na Aula 10, o que permite comparar |
| 29/11 | PPCA e VAE também são escolhidos pela NLL de validação (`sort_by`) | Aula 5 (log-densidade preditiva em validação); responde à pergunta do enunciado sobre RMSE × NLL |
| 29/11 | Repetir os melhores modelos com várias sementes (2.6) e medir a estabilidade do espaço (4.6) | Pedido explícito da Aula 10 |
| 30/11 | Não estender agora a grade da fatoração (ótimo na borda); registrada como tarefa opcional 2.3b | Prazo; diferenças dentro da incerteza entre folds. A limitação vai para o relatório |
| 30/11 | Manter a grade do PPCA como está (ótimo na borda); expansão/redução registradas na tarefa opcional 3.1b | Prazo. A execução completa do notebook fica ~25 min mais longa por causa de k=20 |
| 30/11 | O VAE do código de referência roda sempre em CPU (não usa `DEVICE`); README corrigido | Uma GPU não acelera nenhum modelo do notebook |
| 27/11 | O notebook é commitado **sem saídas** até a execução final (tarefa 7.1) | Diffs limpos enquanto os dois integrantes trabalham |
| 29/11 | Figuras do relatório são salvas pelo notebook em `figures/` (função `save_fig`) e commitadas | Quem escreve o relatório não precisa rodar o notebook |
