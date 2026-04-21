import numpy as np
import pandas as pd
import networkx as nx
from collections import Counter
from config import (
    pagerankAlpha, pagerankMaxIter,
    betweennessApproxThreshold, betweennessApproxSamples,
    hitsIter, hitsTol, hubPct, winMult, minWin, maxWin, temporalPct,
    getPercentile
)


# centrality and structural metrics
def addMetrics(G):
    # compute betweenness, PageRank, closeness, eigenvector and clustering for each node

    simple_di = nx.DiGraph(G)       #  eigenvector centrality
    simple_un = nx.Graph(G)         # clustering

    try:
        n_nodes = G.number_of_nodes()
        if n_nodes > betweennessApproxThreshold:
            print(f"  Betweenness: sampling ({betweennessApproxSamples} pivots, "
                  f"graph has {n_nodes} nodes)")
            betw = nx.betweenness_centrality(G, k=betweennessApproxSamples)
        else:
            print(f"  Betweenness: exact computation ({n_nodes} nodes)")
            betw = nx.betweenness_centrality(G)

        pr    = nx.pagerank(G, alpha=pagerankAlpha, max_iter=pagerankMaxIter)
        close = nx.closeness_centrality(G)
        eig   = nx.eigenvector_centrality(simple_di, max_iter=500)
    except Exception:
        betw, pr, close, eig = {}, {}, {}, {}

    cluster = nx.clustering(simple_un)

    for n in G.nodes:
        G.nodes[n]['betweenness']     = float(betw.get(n, 0.0))
        G.nodes[n]['pagerank']        = float(pr.get(n, 0.0))
        G.nodes[n]['hubLocal']        = 0.0   # filled in by applyHits()
        G.nodes[n]['authorityLocal']  = 0.0
        G.nodes[n]['closeness']       = close.get(n, 0)
        G.nodes[n]['eigenvector']     = eig.get(n, 0)
        G.nodes[n]['clusteringCoeff'] = cluster.get(n, 0)

    return G


# maintains modular architecture claim: all metric computation in metrics.py
def semRisk(G):
    # keyword list: common benign terms produce too many FPs
    # extensions half-weight: less specific than keyword matches
    # score normalised to [0,1] by dividing by theoretical maximum
    risky_kw    = ["informant", "resignation", "secret", "confidential", "password"]
    risky_exts  = [".exe", ".docx", ".xps", ".pdf"]
    max_possible = len(risky_kw) + (len(risky_exts) * 0.5)
    for n in G.nodes:
        f  = str(G.nodes[n].get("filePath", "")).lower()
        sc = sum(1 for k in risky_kw if k in f)
        sc += sum(0.5 for e in risky_exts if f.endswith(e))
        G.nodes[n]["semanticRisk"] = min(sc / max_possible, 1.0)
    return G


# MAD-based z-score
def robustZScore(arr, eps=1e-6):
    # median absolute deviation z-score
    # eps term handles edge case where all gaps are identical (mad = 0)
    m   = np.median(arr)
    mad = np.median(np.abs(arr - m))
    return (arr - m) / (mad + eps)


# temporal gap scoring
def addTimeGaps(G):
    # score each node by how unusual time gap to chronological neighbour is relative to rest of dataset
    # final stored value: percentile rank (0-100)
    # plugs directly into composite scoring equation

    # iterate with keys=True to handle MultiDiGraph edge structure
    deltas, chrono = [], []
    for u, v, key, d in sorted(G.edges(data=True, keys=True),
                               key=lambda x: (str(x[0]), str(x[1]), x[2])):
        if d.get('edgeType') == 'chronological':
            dt = (G.nodes[v]['timestamp'] - G.nodes[u]['timestamp']).total_seconds()
            deltas.append(dt)
            chrono.append((u, v))

    if not deltas:
        for n in G.nodes:
            G.nodes[n]['temporalGapDeviation']    = 0.0
            G.nodes[n]['temporalGapDeviationPct'] = 0.0
            G.nodes[n]['flagTemporalDeviation']   = False
        return G

    zs = robustZScore(np.array(deltas, dtype=float))

    # each node can appear in multiple edges: take max score
    scores = {n: [] for n in G.nodes}
    for i, (u, v) in enumerate(chrono):
        scores[u].append(zs[i])
        scores[v].append(zs[i])

    maxdev = {n: float(max(scores[n])) if scores[n] else 0.0 for n in G.nodes}

    arr   = np.array(list(maxdev.values()), dtype=float)
    ranks = arr.argsort().argsort()
    pct   = 100.0 * (ranks / max(len(arr), 1))

    for i, n in enumerate(list(G.nodes)):
        G.nodes[n]['temporalGapDeviation']    = float(maxdev[n])
        G.nodes[n]['temporalGapDeviationPct'] = float(pct[i])
        G.nodes[n]['flagTemporalDeviation']   = bool(pct[i] >= temporalPct)

    return G


# adaptive window helpers
def medianGap(G):
    # return median chronological gap in seconds across whole graph
    gaps = []
    for u, v, key, d in G.edges(data=True, keys=True):
        if d.get('edgeType') == 'chronological':
            dt = (G.nodes[v]['timestamp'] - G.nodes[u]['timestamp']).total_seconds()
            if dt > 0:
                gaps.append(dt)
    return float(np.median(gaps)) if gaps else 0.0


def getWindowSize(G):
    # compute adaptive HITS window from median gap
    # clamped: would miss multi-file bursts / pull in unrelated sessions

    m   = medianGap(G)
    win = max(winMult * m, float(minWin))
    win = min(win, float(maxWin))
    return float(win), float(m)


def getTimeSubgraph(G, c, w):
    # extract subgraph
    cts   = G.nodes[c]['timestamp']
    a     = cts - pd.Timedelta(seconds=w)
    b     = cts + pd.Timedelta(seconds=w)
    nodes = sorted(
        [n for n in G.nodes if a <= G.nodes[n].get('timestamp') <= b]
    )
    return G.subgraph(nodes).copy(), a, b


# HITS hub scoring
def runHits(sub):
    # run HITS on subgraph
    # project to simple DiGraph before computing
    # returns empty dicts if does not converge
    try:
        simple = nx.DiGraph(sub)
        simple.add_nodes_from(sub.nodes(data=True))
        for u, v in sorted (sub.edges()):
            if not simple.has_edge(u, v):
                simple.add_edge(u, v)
        return nx.hits(simple, max_iter=hitsIter, tol=hitsTol)
    except Exception:
        return {}, {}


def applyHits(G, sub):
    # write hub/authority scores from a local subgraph back onto G
    h, a = runHits(sub)
    for n in sub.nodes:
        G.nodes[n]['hubLocal']       = float(h.get(n, 0.0))
        G.nodes[n]['authorityLocal'] = float(a.get(n, 0.0))
    return G


# action classification
def processOutDegree(G, n):
    # count outgoing process-sequence edges from node n
    return sum(
        1 for _, _, key, d in G.out_edges(n, data=True, keys=True)
        if d.get('edgeType') == 'processSequence'
    )


def classifyActions(G, ctx=None):
    # mark nodes as high-level actions if they have:
    # both significant process-sequence out-degree AND a high hub score in the local subgraph
    # min degree threshold scales with graph size

    ctx = ctx if ctx is not None else G

    vals = [float(G.nodes[n].get('hubLocal', 0.0)) for n in ctx.nodes]
    pos  = [v for v in vals if v > 0.0]

    if len(pos) >= 5:
        thresh = getPercentile(pos, hubPct)
    elif pos:
        thresh = float(np.median(pos))
    else:
        thresh = 0.0

    mindeg = max(1, int(round(0.25 * len(ctx.nodes))))

    for n in ctx.nodes:
        outd = processOutDegree(ctx, n)
        hub  = float(G.nodes[n].get('hubLocal', 0.0))
        G.nodes[n]['highLevelAction'] = bool(outd >= mindeg and hub >= thresh)

    for n in G.nodes:
        if n not in ctx:
            G.nodes[n]['highLevelAction'] = False

    return G


# burst detection
def computeEventBurst(G, n, window=120):
    # composite metric & post-triage burst filter

    ts        = G.nodes[n]["timestamp"]
    eventType = G.nodes[n].get("eventType")
    cnt = sum(
        1 for x in G.nodes
        if G.nodes[x].get("eventType") == eventType
        and abs((G.nodes[x]["timestamp"] - ts).total_seconds()) <= window
    )
    return min(cnt / 50.0, 1.0)


# motif detection
def detectMotif(G, n):
# score node based on whether it anchors a forensically significant motif
# capped at 5 so (sc/5) stays in [0,1] for composite equation
    sc = 0
    ev = G.nodes[n].get("eventType", "")

    for n1 in G.successors(n):
        e1 = G.nodes[n1].get("eventType", "")
        for n2 in G.successors(n1):
            e2 = G.nodes[n2].get("eventType", "")

            if ev == "file_access" and e1 == "file_modify" and e2 == "file_delete":
                sc += 1
            if ev == "file_access" and e1 == "file_create" and e2 == "metadata_change":
                sc += 1
            if (ev == "USB Connect" and e1 == "Data Copy" and
                    e2 in ["Cloud Upload", "Upload Files to Google Drive"]):
                sc += 3
            if (ev == "File Rename" and e1 == "Data Copy" and
                    e2 in ["Cloud Upload", "Upload Files to Google Drive"]):
                sc += 2
            if (ev == "USB Connect" and e1 == "Data Copy" and
                    e2 in ["Deletion", "Quick Format RM#2"]):
                sc += 2

    return min(sc, 5)


# transition rarity
def computeTransitionRarity(G):
    pair = Counter()
    for u, v in G.edges():
        k = (
            G.nodes[u].get("eventType", "unknown"),
            G.nodes[v].get("eventType", "unknown")
        )
        pair[k] += 1

    tot = sum(pair.values())

    node_rarity = {n: [] for n in G.nodes}

    # sort edges deterministically before iterating
    for u, v, key in sorted(G.edges(keys=True), key=lambda x: (str(x[0]), str(x[1]), x[2])):
        k    = (G.nodes[u].get("eventType", "unknown"),
                G.nodes[v].get("eventType", "unknown"))
        freq = pair[k] / tot if tot else 0
        r    = 1 - freq
        G[u][v][key]["transitionRarity"] = r
        node_rarity[u].append(r)

    for n in G.nodes:
        vals = node_rarity[n]
        G.nodes[n]["transitionRarity"] = float(np.mean(vals)) if vals else 0.0

    return G

