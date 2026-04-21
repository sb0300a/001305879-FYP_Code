# Graph-Theoretic Reconstruction of Digital Forensic Timelines

**COMP1682 Final Year Project — Shiraz Bouras**

A deterministic graph-theoretic forensic analysis tool that reconstructs
digital event timelines.

---

## Requirements

Python 3.9 or above.

## Setup 

Create and activate a virtual environment:

Windows: 
```
python -m venv .venv
.venv\Scripts\activate
```
macOS / Linux: 
```
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:
```
pip install -r requirements.txt
```

---

## Dataset

Both input files are included in the submission ZIP:

```
data/
├── Filtered_NIST_Timeline.csv
└── ground_truth_nist_data_leakage.csv
```

---

## How to run

```
python main.py
```


The pipeline runs all six stages automatically:

1. Data ingestion and graph construction
2. Metric computation 
3. Two-pass composite anomaly scoring
4. Attack chain reconstruction
5. Triage narrative generation
6. Chain visualisations
7. Evaluation against NIST ground truth

A summary of all results is printed at the end of the run.

---

## Output files

All outputs are written to `results/` (created automatically):

| File                                | Contents |
|-------------------------------------|--|
| `results/flagged_events.csv`        | All flagged events with per-metric score breakdown |
| `results/narrative_timeline.txt`    | Structured triage report with attack chains and flagged events |
| `results/evaluation_summary.csv`    | TP, FP, FN, Precision, Recall, F1, workload reduction |
| `results/threshold_sensitivity.csv` | Detection metrics across six percentile thresholds |
| `results/figures/chain_1.png`       | Visualisation of Attack Chain 1 |
| `results/figures/chain_2.png`       | Visualisation of Attack Chain 2 |
| `results/figures/chain_3.png`       | Visualisation of Attack Chain 3 |

---

## Project structure

```
project/
├── main.py                  # Pipeline entry point — run this
├── config.py                # All hyperparameters in one place
├── requirements.txt
├── README.md
├── data/                    # Input datasets (not committed to repo)
├── results/                 # Output directory (created automatically)
└── prototype/
    ├── graph_builder.py     # Data loading and graph construction
    ├── metrics.py           # All graph metric computations
    └── narrative.py         # Triage narrative generation
    └── eval.py              # Ground truth evaluation functions
```

---

## Configuration

All hyperparameters (percentile thresholds, window sizes, PageRank alpha,
HITS convergence settings) are in `config.py`. No other file needs editing
to change analytical parameters.
