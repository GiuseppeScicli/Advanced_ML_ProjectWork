<div align="center">

# Predicting Diabetes from Health Survey Indicators

**Selezione delle variabili con reti bayesiane e confronto tra modelli predittivi**

![R](https://img.shields.io/badge/R-276DC3?logo=r&logoColor=white)
![bnlearn](https://img.shields.io/badge/bnlearn-4.9.4-2a9d8f)
![BART](https://img.shields.io/badge/BART-2.9.10-2a9d8f)
![torch](https://img.shields.io/badge/torch%20%2B%20luz-reti%20neurali-ee4c2c)
![Dataset](https://img.shields.io/badge/dataset-BRFSS%202015-lightgrey)

Project work di Advanced Machine Learning

</div>

---

## Il progetto in breve

A partire dal questionario sanitario **BRFSS 2015** del CDC (circa 70.000 risposte bilanciate, 21 indicatori di salute e stile di vita), il progetto prevede la variabile `Diabetes_binary` (diabete o prediabete: sì/no).

L'idea centrale: **apprendere la struttura di una rete bayesiana** sui dati e usare la **Markov blanket** del target come criterio di selezione delle variabili. Tre scenari, ognuno addestrato con quattro modelli:

| Scenario | Come nasce | Variabili esplicative |
|---|---|:---:|
| **No selection** | tutte le variabili | 21 |
| **AIC MB** | Markov blanket del DAG appreso con Hill Climbing + AIC | 17 |
| **BIC MB** | Markov blanket del DAG appreso con Hill Climbing + BIC | 13 |

Modelli confrontati: **BART**, **Rete neurale**, **Naive Bayes**, **TAN** (Tree-Augmented Naive Bayes).

## Risultati

Accuracy sul test set (7.070 osservazioni):

| Modello | No selection | AIC MB | BIC MB |
|---|:---:|:---:|:---:|
| BART | 74,98% | **75,22%** | 74,98% |
| Rete neurale | **75,29%** | 75,06% | 75,22% |
| Naive Bayes | 73,06% | 74,02% | **74,05%** |
| TAN | 74,23% | **74,41%** | 73,90% |

**In sintesi:**

- Con la selezione BIC i modelli usano **8 variabili in meno** senza perdere accuratezza: BART e rete neurale restano allo stesso livello.
- Per i modelli generativi semplici (**Naive Bayes**) la selezione tramite Markov blanket **migliora** le prestazioni di circa un punto percentuale.
- Tutti i modelli migliori hanno un'AUC tra **0,81 e 0,83**.

![Accuracy e matrici di confusione](slides/figures/model_results_accuracy_confusion.png)

<details>
<summary><b>DAG appresi e Markov blanket (AIC vs BIC)</b></summary>

![DAG appresi con Hill Climbing](slides/figures/dag_hill_climbing_aic_bic.png)

Variabili escluse dalla Markov blanket:

- **AIC:** `PhysActivity`, `PhysHlth`, `Stroke`, `Veggies`
- **BIC:** `Education`, `Fruits`, `Income`, `MentHlth`, `PhysActivity`, `PhysHlth`, `Sex`, `Veggies`

</details>

<details>
<summary><b>Curve ROC e metriche di classificazione</b></summary>

![ROC e AUC](slides/figures/model_roc_auc_metrics.png)

</details>

📑 **Presentazione completa:** [Predicting Diabetes from Health Survey Indicators (PDF)](presentazione/Predicting%20Diabetes%20from%20Health%20Survey%20Indicators.pdf)

## Pipeline

```mermaid
flowchart LR
    A[BRFSS 2015<br/>dati grezzi] --> B[Preparazione<br/>discretizzazione e split]
    B --> C1[DAG<br/>Hill Climbing + AIC]
    B --> C2[DAG<br/>Hill Climbing + BIC]
    C1 --> D1[Markov blanket AIC]
    C2 --> D2[Markov blanket BIC]
    B --> E0[No selection]
    D1 --> E1[AIC MB]
    D2 --> E2[BIC MB]
    E0 & E1 & E2 --> F[BART · Rete neurale<br/>Naive Bayes · TAN]
    F --> G[Valutazione<br/>sul test set]
```

1. **Preparazione:** `BMI`, `MentHlth` e `PhysHlth` vengono discretizzate; split in training, validation e test con seed fisso.
2. **Structure learning:** Hill Climbing con score AIC e BIC (`bnlearn`), con estrazione della Markov blanket di `Diabetes_binary`.
3. **Modellazione:** per BART e rete neurale la griglia di iperparametri viene scelta sul validation set e il modello finale riaddestrato sul training completo; Naive Bayes e TAN vengono addestrati direttamente.
4. **Valutazione:** accuracy, matrici di confusione, ROC/AUC sul test set.

## Come riprodurre

**Requisiti:** R ≥ 4.3 e i pacchetti elencati in [`requirements.txt`](requirements.txt).

```r
install.packages(c("bnlearn", "ggplot2", "openxlsx", "BART", "torch", "luz"))
BiocManager::install("Rgraphviz")
torch::install_torch()
```

All'apertura del progetto, `.Rprofile` attiva automaticamente una libreria R locale (esclusa da Git). Per controllare l'ambiente: `source("project/setup_progetto.R")`.

**Esecuzione** (dalla root del repository):

```bash
# 1. Preparazione dei dati
Rscript scripts/data_preparation/01_load_and_inspect.R
Rscript scripts/data_preparation/02_prepare_data.R

# 2. Structure learning
Rscript scripts/structure_learning/01_learn_dag_hc_aic.R
Rscript scripts/structure_learning/02_learn_dag_hc_bic.R
Rscript scripts/structure_learning/03_export_variable_selection_comparison.R

# 3. Modellazione (per ogni modello e scenario: validation.R, se presente, poi training.R)
Rscript scripts/modeling/bart/aic_selection/validation.R
Rscript scripts/modeling/bart/aic_selection/training.R
# ... stesso schema per neural_network, naive_bayes, tan × {no,aic,bic}_selection

# 4. Valutazione
Rscript scripts/evaluation/bart/aic_selection/performance.R
# ... stesso schema per gli altri modelli e scenari
Rscript scripts/evaluation/merge_model_performances.R
```

## Struttura del repository

```
├── data/
│   ├── raw/              # dataset originale BRFSS 2015
│   └── processed/        # dataset preparato e split per scenario (no / aic / bic)
├── scripts/
│   ├── data_preparation/ # caricamento, pulizia, split
│   ├── structure_learning/ # DAG AIC/BIC e Markov blanket
│   ├── modeling/         # bart, neural_network, naive_bayes, tan
│   └── evaluation/       # performance sul test set e tabella di confronto
├── reports/              # output: EDA, DAG, risultati di validazione, metriche finali
├── models/               # modelli finali serializzati (.rds)
├── slides/               # script e figure della presentazione
├── presentazione/        # presentazione finale in PDF
├── docs/                 # documentazione dettagliata delle fasi
└── project/              # configurazione condivisa (percorsi, setup ambiente)
```

## Documentazione

| Fase | Documento |
|---|---|
| Dataset e variabili | [docs/dataset.md](docs/dataset.md) |
| Preparazione dei dati | [docs/data_preparation.md](docs/data_preparation.md) |
| Structure learning | [docs/structure_learning.md](docs/structure_learning.md) |
| Modellazione | [docs/modeling.md](docs/modeling.md) |
| Valutazione | [docs/evaluation.md](docs/evaluation.md) |

## Autori

- Giuseppe Scicli
- Andrea Leonardi
