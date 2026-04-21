import os
import numpy as np

# relative dataset paths
# put CSVs in data/ folder before running main.py
csvPath = os.path.join("data", "Filtered_NIST_Timeline.csv")
groundTruthCsv = os.path.join("data", "ground_truth_nist_data_leakage.csv")

# output directories: created automatically by setupDirs()
metricsCsv = os.path.join("results", "csv", "event_graph_metrics.csv")
rankingCsv = os.path.join("results", "csv", "event_ranking_dashboard.csv")

# PageRank
# standard 0.85 damping factor
pagerankAlpha = 0.85
pagerankMaxIter = 100

# centrality computation
# exact betweenness O(VE)
# threshold
betweennessApproxThreshold = 5000
betweennessApproxSamples = 500   # stable estimates

# percentile cutoffs for individual metric flags
# higher variance distributions
betwPct = 90
prPct = 95
temporalPct = 95

# graph traversal limits
maxPath = 25   # max hops when tracing path anomaly chains
egoR = 2    # egograph radius for local structure checks

# HITS algorithm
# convergence criteria: avoids non convergence warnings on dense local clusters
hitsIter = 2000
hitsTol = 1e-8

# temporal window for local subgraphs
# Window = winMult * median gap: clamped between minWin and maxWin
winMult = 10
minWin = 5 * 60        # 5 minutes floor
maxWin = 2 * 60 * 60   # 2 hour ceiling

# hub classification threshold
hubPct = 90

# directory setup
def setupDirs():
    # create output folders
    os.makedirs(os.path.join("results", "csv"),     exist_ok=True)
    os.makedirs(os.path.join("results", "figures"), exist_ok=True)


def getPercentile(vals, pct):
    if not vals:
        return 0.0
    return float(np.percentile(np.array(vals, dtype=float), pct))