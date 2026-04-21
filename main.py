import os
from datetime import timedelta

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config import setupDirs, groundTruthCsv
from prototype.metrics import (
    addMetrics, addTimeGaps, getWindowSize, getTimeSubgraph,
    applyHits, classifyActions,
    computeEventBurst, detectMotif, computeTransitionRarity,
    semRisk, runHits
)
from prototype.graph_builder import loadData, buildGraph


# paths
TIMELINE_PATH = os.path.join("data", "NIST_Data_Leakage.csv")
GT_PATH = groundTruthCsv
ANOM_THRESH = 90   #percentile cutoff for composite anomaly score
BURST_WINDOW = 60   #composite burst metric & post-triage filter
setupDirs()


# stage 1: data ingestion and graph construction

print("\n  STAGE 1: Graph Construction")
df = loadData(TIMELINE_PATH)
print(f"  Events loaded: {len(df)}")

G = buildGraph(df)
for n in G.nodes:
    ts = G.nodes[n].get("timestamp")
    if isinstance(ts, str):
        G.nodes[n]["timestamp"] = pd.to_datetime(ts)

#TEST
# stage 2: metric computation

print("\n  STAGE 2: Computing Graph Metrics")

G = addMetrics(G)
G = addTimeGaps(G)

window, med_gap = getWindowSize(G)
print(f"  Median gap: {med_gap:.1f}s / HITS window: {window:.1f}s")

try:
    simple = nx.DiGraph(G)
    h, a = nx.hits(simple, max_iter=2000, tol=1e-8)
except:
    h, a = {}, {}

hub_max = max(h.values()) if h else 1.0
for n in G.nodes:
    G.nodes[n]['hubLocal'] = float(h.get(n, 0.0)) / max(hub_max, 1e-9)
    G.nodes[n]['authorityLocal'] = float(a.get(n, 0.0))

G = classifyActions(G)
G = computeTransitionRarity(G)
G = semRisk(G)

# normalise hub scores to 0,1 before weighting
hub_vals = [G.nodes[n].get('hubLocal', 0.0) for n in G.nodes]
hub_max  = max(hub_vals) if max(hub_vals) > 0 else 1.0
for n in G.nodes:
    G.nodes[n]['hubLocal'] = G.nodes[n].get('hubLocal', 0.0) / hub_max

# diagnostic check for event types present in graph
event_types_in_graph = set(G.nodes[n]['eventType'] for n in G.nodes)
print(f"  Event types in graph: {event_types_in_graph}")

#testttt

# stage 3: two-pass composite anomaly scoring

print("\n")
print("  STAGE 3: Anomaly Scoring (Two-Pass)")

# default weights. can be overridden by dynamic suppression
DEFAULT_WEIGHTS = {
    "motif":      0.25,
    "temporal":   0.20,
    "semantic":   0.15,
    "pagerank":   0.15,
    "burst":      0.10,
    "hub":        0.10,
    "rarity":     0.03,
    "path":       0.02,
}


def computeActiveWeights(G):

    weights = DEFAULT_WEIGHTS.copy()

    # check motif activity
    motif_scores = {n: detectMotif(G, n) for n in G.nodes}
    motif_nonzero = sum(1 for s in motif_scores.values() if s > 0)
    motif_active = motif_nonzero > 0

    print(f"  Motif diagnostic: {motif_nonzero}/{len(motif_scores)} nodes with non-zero motif score")
    if motif_nonzero > 0 and motif_nonzero < 10:
        # show which nodes triggered motifs for debugging
        for n, s in motif_scores.items():
            if s > 0:
                node = G.nodes[n]
                print(f"    motif={s}  {node.get('eventType')}  {node.get('fileName')}")

    suppressed = []
    if not motif_active:
        suppressed.append("motif")
        print("  WARNING: Motif detection produced zero scores across all nodes.")
        print("           Redistributing motif weight (25%) across active metrics.")

    if suppressed:
        dead_weight = sum(weights[k] for k in suppressed)
        for k in suppressed:
            weights[k] = 0.0
        # redistribute proportionally across remaining active metrics
        active_total = sum(v for k, v in weights.items() if v > 0)
        if active_total > 0:
            scale = (active_total + dead_weight) / active_total
            for k in weights:
                if weights[k] > 0:
                    weights[k] *= scale

        # verify weights still sum to 1.0
        total = sum(weights.values())
        print(f"  Adjusted weights (sum={total:.4f}):")
        for k, v in weights.items():
            if v > 0:
                print(f"    {k:<12}: {v:.4f} ({v*100:.1f}%)")

    return weights


def triage(G, perc=90, weights=None):
#compute weighted composite anomaly score for every node and flag

#motif: hardest to suppress. requires changing sequence of operations
#temporal gap: strong empirical signal. MAD-based so robust to overnight gaps
#semantic risk: easy to evade by renaming files
#PageRank: identifies events acting as structural hubs
#burst: distinguishes isolated events from background noise
#hub score: local structural prominence
#transition rarity: corroborating signal only
#path anomaly: meaningful after Pass 1 fills in predecessors

    if weights is None:
        weights = DEFAULT_WEIGHTS

    sdict, flagged = {}, []
    for n in G.nodes:
        node = G.nodes[n]
        sc = (
            node.get("pagerank", 0.0)                       * weights["pagerank"] +
            node.get("hubLocal", 0.0)                       * weights["hub"] +
            node.get("temporalGapDeviationPct", 0.0) / 100  * weights["temporal"] +
            (detectMotif(G, n) / 5.0)                       * weights["motif"] +
            node.get("burstScore", 0.0)                     * weights["burst"] +
            node.get("semanticRisk", 0)                     * weights["semantic"] +
            node.get("transitionRarity", 0)                 * weights["rarity"] +
            node.get("pathAnomaly", 0)                      * weights["path"]
        )
        sdict[n] = sc
        G.nodes[n]["anomalyScore"] = sc

    thresh = np.percentile(list(sdict.values()), perc)
    for n, sc in sdict.items():
        G.nodes[n]["flagged"] = sc >= thresh
        if sc >= thresh:
            flagged.append(n)

    print(f"  Flagged: {len(flagged)}  (threshold = {thresh:.3f})")
    return flagged


# compute active weights before first triage pass
active_weights = computeActiveWeights(G)

# pass 1: initial scores
flagged = triage(G, ANOM_THRESH, weights=active_weights)

# path anomaly requires Pass 1 scores on predecessors before computation
def chainAnomaly(G):
    for n in G.nodes:
        parts = []
        for p in G.predecessors(n):
            # MultiDiGraph stores multiple edges per (p, n) pair
            # iterate over all edges between p and n, take max rarity
            edges = G[p][n]
            max_rarity = max(
                (edata.get("transitionRarity", 0) for edata in edges.values()),
                default=0
            )
            pscore = G.nodes[p].get("anomalyScore", 0)
            parts.append((max_rarity + pscore) / 2)
        G.nodes[n]["pathAnomaly"] = max(parts) if parts else 0
    return G

G = chainAnomaly(G)

# pass 2: re-score with updated path anomaly values
flagged = triage(G, ANOM_THRESH, weights=active_weights)

bursts = {n: computeEventBurst(G, n, window=BURST_WINDOW) for n in flagged}
for n in flagged:
    G.nodes[n]["burstScore"] = bursts[n]

filtered = [n for n in flagged if bursts[n] <= 0.5]
print(f"  After burst filtering: {len(filtered)} events")
#testttt



# stage 4: attack chain reconstruction

print("\n")
print("  STAGE 4: Attack Chain Reconstruction")

# noise artefacts
EXACT_NOISE = {
    "desktop.ini", "thumbs.db", "ntuser.dat", "ntuser.ini",
    "ntuser.dat.log", "ntuser.dat.log1", "ntuser.dat.log2"
}
DESTRUCTIVE_ACTIONS = ["delete", "truncate", "format", "wipe", "shred", "remove"]

def isNoise(d):
    name = str(d.get("fileName", "")).lower().strip()
    path = str(d.get("filePath",  "")).lower().strip()
    if name in EXACT_NOISE:
        return True
    if name.endswith(".regtrans-ms") or path.endswith(".regtrans-ms"):
        return True
    if name.endswith(".tm.blf") or path.endswith(".tm.blf"):
        return True
    return False

def isDestructive(d):
    # destructive events override noise filter
    ev   = str(d.get("eventType", "")).lower()
    name = str(d.get("fileName", "")).lower()
    path = str(d.get("filePath",  "")).lower()
    return any(a in ev or a in name or a in path for a in DESTRUCTIVE_ACTIONS)


def attackChains(G, anomalies, delta=timedelta(minutes=10)):
    # depth-first traversal

    valid = [n for n in anomalies
             if not isNoise(G.nodes[n]) or isDestructive(G.nodes[n])]
    cset, vis = [], set()

    def walk(n, ch):
        vis.add(n)
        t0 = G.nodes[n].get("timestamp")
        for nn in G.successors(n):
            if nn in vis or nn not in valid:
                continue
            t1 = G.nodes[nn].get("timestamp")
            if t0 and t1 and abs(t1 - t0) <= delta:
                ch.append(nn)
                walk(nn, ch)

    for n in valid:
        if n not in vis:
            ch = [n]
            walk(n, ch)
            if len(ch) > 1:
                cset.append(ch)

    return cset


def filterChains(G, chs, min_length=4):

    kw  = ["cloud", "rename", "copy", "delete", "resignation",
           "usb", "eraser", "google", "drive", "informant"]
    out = []
    for c in chs:
        if len(c) < min_length:
            continue
        text = "".join(
            str(G.nodes[n].get("fileName", "")).lower() +
            str(G.nodes[n].get("eventType", "")).lower()
            for n in c
        )
        hits = sum(1 for k in kw if k in text)
        if hits >= 2:
            out.append(c)
    return out


chains = filterChains(G, attackChains(G, filtered))
print(f"  Chains reconstructed: {len(chains)}")


# print component contributions
def explainNode(G, n, weights=None):
    if weights is None:
        weights = DEFAULT_WEIGHTS
    node = G.nodes[n]
    components = [
        ("Motif Detection",    (detectMotif(G, n) / 5.0) * weights["motif"],     weights["motif"]),
        ("Temporal Gap Dev",   node.get("temporalGapDeviationPct", 0) / 100.0 * weights["temporal"], weights["temporal"]),
        ("Semantic Risk",      node.get("semanticRisk", 0) * weights["semantic"], weights["semantic"]),
        ("PageRank",           node.get("pagerank", 0) * weights["pagerank"],     weights["pagerank"]),
        ("Local Hub Score",    node.get("hubLocal", 0) * weights["hub"],          weights["hub"]),
        ("Event Burst",        node.get("burstScore", 0) * weights["burst"],      weights["burst"]),
        ("Transition Rarity",  node.get("transitionRarity", 0) * weights["rarity"], weights["rarity"]),
        ("Path Anomaly",       node.get("pathAnomaly", 0) * weights["path"],      weights["path"]),
    ]
    print(f"\n")
    print(f"  SCORE BREAKDOWN: {node.get('fileName', 'unknown')}")
    print(f"  Timestamp  : {node.get('timestamp')}")
    print(f"  Event Type : {node.get('eventType')}")
    print(f"  File Path  : {node.get('filePath')}")
    print(f"  Total Score: {node.get('anomalyScore', 0):.4f}")
    print()
    # print each metric's weighted contribution with weight percentage
    for label, val, w in components:
        pct_label = f"({w*100:.0f}%)"
        print(f"    {label:<22} {pct_label:>6}  {val:>8.4f}")
    total = sum(v for _, v, _ in components)
    print(f"    {'TOTAL':<22} {'':>6}  {total:>8.4f}")


top5 = sorted(filtered, key=lambda n: G.nodes[n].get("anomalyScore", 0), reverse=True)[:1]
print("\n   TOP ANOMALY SCORE BREAKDOWN  (full breakdown in flagged_events.csv)")
for n in top5:
    explainNode(G, n, weights=active_weights)


# chain narrative output
def printChains(G, chains):
    print("\n")
    print("  ATTACK CHAIN RECONSTRUCTION: NARRATIVE SUMMARY")
    for i, c in enumerate(chains, 1):
        nodes     = [G.nodes[n] for n in c]
        t_start   = min(nd.get("timestamp") for nd in nodes)
        t_end     = max(nd.get("timestamp") for nd in nodes)
        duration  = (t_end - t_start).total_seconds()
        max_score = max(nd.get("anomalyScore", 0) for nd in nodes)
        files     = list(dict.fromkeys(
            nd.get("fileName") for nd in nodes if nd.get("fileName")
        ))
        print(f"\n  Chain {i}  |  {len(c)} nodes  |  "
              f"Duration: {int(duration)}s  |  Peak Score: {max_score:.3f}")
        print(f"  Timespan : {t_start} - {t_end}")
        print(f"  Artefacts: {', '.join(str(f) for f in files[:6])}")
        print("  ")
        for n in c:
            d = G.nodes[n]
            print(f"    {d.get('timestamp')}  "
                  f"{str(d.get('eventType', '')):<20}  "
                  f"{str(d.get('fileName', '')):<40}  "
                  f"Score: {d.get('anomalyScore', 0):.3f}")

printChains(G, chains)


# save flagged events CSV
def saveResults(G, filtered, chains, weights=None,
                output_path=os.path.join("results", "flagged_events.csv")):
    if weights is None:
        weights = DEFAULT_WEIGHTS
    rows = []
    for n in filtered:
        node = G.nodes[n]
        rows.append({
            "timestamp":              node.get("timestamp"),
            "eventType":              node.get("eventType"),
            "fileName":               node.get("fileName"),
            "filePath":               node.get("filePath"),
            "anomalyScore":           round(node.get("anomalyScore", 0), 4),
            "motifContribution":      round((detectMotif(G, n) / 5.0) * weights["motif"], 4),
            "temporalContribution":   round(node.get("temporalGapDeviationPct", 0) / 100.0 * weights["temporal"], 4),
            "semanticContribution":   round(node.get("semanticRisk", 0) * weights["semantic"], 4),
            "pagerankContribution":   round(node.get("pagerank", 0) * weights["pagerank"], 4),
            "hubContribution":        round(node.get("hubLocal", 0) * weights["hub"], 4),
            "burstContribution":      round(node.get("burstScore", 0) * weights["burst"], 4),
            "rarityContribution":     round(node.get("transitionRarity", 0) * weights["rarity"], 4),
            "pathContribution":       round(node.get("pathAnomaly", 0) * weights["path"], 4),
            "chainId":                next(
                (i + 1 for i, c in enumerate(chains) if n in c), None
            ),
        })
    out = pd.DataFrame(rows).sort_values("anomalyScore", ascending=False)
    out.to_csv(output_path, index=False)
    print(f"\n  Results saved: {output_path}")

saveResults(G, filtered, chains, weights=active_weights)



# stage 5: chain visualisation
print("\n")
print("  STAGE 5: Generating Chain Visualisations")


def showChain(G, chain, title="Attack Chain", save_path=None):
    sub = G.subgraph(chain).copy()

    # node labels: event type, filename, score
    labels = {}
    for n in sub.nodes:
        d = sub.nodes[n]
        fname = str(d.get("fileName", ""))[:22]
        etype = str(d.get("eventType", ""))
        score = d.get("anomalyScore", 0)
        labels[n] = f"{etype}\n{fname}\n[{score:.3f}]"

    # triage band colours
    def _triageBand(score):
        if score >= 0.26: return 5
        if score >= 0.22: return 4
        if score >= 0.18: return 3
        if score >= 0.14: return 2
        return 1

    band_colors = {
        5: '#B71C1C',   # dark
        4: '#E53935',
        3: '#EF9A9A',
        2: '#FFCDD2',
        1: '#F5F5F5',   # light
    }
    node_colors = [band_colors.get(_triageBand(sub.nodes[n].get("anomalyScore", 0)), '#EF9A9A')
                   for n in sub.nodes]

    # edge colours by relationship type
    edge_map = {
        "chronological":      "#888888",
        "sameFile":           "#1565C0",
        "sameDirectoryBurst": "#E65100",
        "processSequence":    "#2E7D32",
    }
    edge_colors = []
    for u, v, key, d in sub.edges(data=True, keys=True):
        et = d.get("edgeType", "")
        edge_colors.append(edge_map.get(et, "#cccccc"))

    pos = nx.spring_layout(sub, seed=42, k=2.5)
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    nx.draw_networkx_nodes(sub, pos, ax=ax, node_color=node_colors,
                           node_size=1800, alpha=0.9)
    nx.draw_networkx_labels(sub, pos, labels, ax=ax,
                            font_size=6, font_color="black")
    nx.draw_networkx_edges(sub, pos, ax=ax, edge_color=edge_colors,
                           arrows=True, arrowsize=18, width=1.5,
                           connectionstyle="arc3,rad=0.1")

    legend_patches = [
        mpatches.Patch(color='#888888', label='Chronological'),
        mpatches.Patch(color='#1565C0', label='Same-file'),
        mpatches.Patch(color='#E65100', label='Directory burst'),
        mpatches.Patch(color='#2E7D32', label='Process sequence'),
        mpatches.Patch(color='#B71C1C', label='Triage band 5'),
        mpatches.Patch(color='#E53935', label='Triage band 4'),
        mpatches.Patch(color='#EF9A9A', label='Triage band 3'),
    ]
    ax.legend(handles=legend_patches, loc='upper left',
              bbox_to_anchor=(1.01, 1), borderaxespad=0,
              fontsize=7, framealpha=0.9, edgecolor='#cccccc')
    plt.tight_layout(rect=[0, 0, 0.82, 1])

    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.axis("off")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
        print(f"  Saved → {save_path}")
    else:
        plt.show()
    plt.close()

for i, chain in enumerate(chains, 1):
    showChain(G, chain,
              title=f"Attack Chain {i}",
              save_path=os.path.join("results", "figures", f"chain_{i}.png"))


# stage 5b: triage narrative
from prototype.narrative import writeNarrative
print("\n")
print("  STAGE 5b: Generating Triage Narrative")
writeNarrative(G, filtered, chains)


# stage 6: evaluation against NIST ground truth
from prototype.eval import (
    evaluateGroundTruth, compute_detection_metrics,
    timeline_alignment, attack_chain_metrics,
    workload_reduction, threshold_sensitivity,
    saveEvalSummary
)

print("\n")
print("  STAGE 6: Evaluation Against Ground Truth")

matched, missed = evaluateGroundTruth(G, filtered, GT_PATH)
metrics         = compute_detection_metrics(matched, missed, len(filtered))
timeline_alignment(G, filtered, GT_PATH)
attack_chain_metrics(chains)
wl_reduction = workload_reduction(G, filtered)
threshold_sensitivity(G, GT_PATH)
saveEvalSummary(metrics, chains, filtered, G.number_of_nodes())


# final summary banner
print("\n")
print("  PIPELINE COMPLETE")
print("\n")
print(f"  Graph              : {G.number_of_nodes()} nodes  |  {G.number_of_edges()} edges")
print(f"  Pass 1 flagged     : {len(flagged)} events")
print(f"  After burst filter : {len(filtered)} events")
print(f"  Attack chains      : {len(chains)} reconstructed")
print()
print("  Detection Performance")
print(f"  True Positives     : {metrics['TP']} / 16 detectable events")
print(f"  False Positives    : {metrics['FP']}")
print(f"  False Negatives    : {metrics['FN']}")
print(f"  Precision          : {metrics['precision']*100:.2f}%")
print(f"  Recall             : {metrics['recall']*100:.2f}%")
print(f"  F1-Score           : {metrics['f1']:.4f}")
print(f"  Workload Reduction : {wl_reduction*100:.2f}%  "
      f"({G.number_of_nodes()} - {len(filtered)} events)")
print()

if active_weights != DEFAULT_WEIGHTS:
    print("  NOTE: Dynamic weight suppression was active this run.")
    print("        Motif weight (25%) was redistributed across active metrics.")
    print()

print("  Output Files")
print(f"  Flagged events     : results/flagged_events.csv")
print(f"  Triage narrative   : results/narrative_timeline.txt")
print(f"  Evaluation summary : results/evaluation_summary.csv")
print(f"  Sensitivity table  : results/threshold_sensitivity.csv")
for i in range(1, len(chains) + 1):
    print(f"  Chain {i} figure     : results/figures/chain_{i}.png")