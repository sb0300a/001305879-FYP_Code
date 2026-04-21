import os
import pandas as pd


# triage score: 1-5 integer summary of anomaly severity
def _triageScore(anomaly_score):
    # MAP raw composite score to 1-5 triage band
    # thresholds set so top 5 events hit 5
    # borderline flagged events hit 2-3

    if anomaly_score >= 0.26:  return 5
    if anomaly_score >= 0.22:  return 4
    if anomaly_score >= 0.18:  return 3
    if anomaly_score >= 0.14:  return 2
    return 1


# reasons from per-metric contributions
def _reasons(G, n):
    # only metrics with weighted contribution > 0 included
    node = G.nodes[n]

    from prototype.metrics import detectMotif

    contribs = {
        "high PageRank":           node.get("pagerank", 0) * 0.15,
        "high betweenness":        node.get("betweenness", 0) * 0.10,
        "local hub":               node.get("hubLocal", 0) * 0.10,
        "temporal deviation":      node.get("temporalGapDeviationPct", 0) / 100 * 0.20,
        "motif match":             (detectMotif(G, n) / 5.0) * 0.25,
        "semantic keyword":        node.get("semanticRisk", 0) * 0.15,
        "event burst":             node.get("burstScore", 0) * 0.10,
        "rare transition":         node.get("transitionRarity", 0) * 0.03,
        "anomalous predecessor":   node.get("pathAnomaly", 0) * 0.02,
    }

    # sort by contribution
    top = sorted(
        [(label, val) for label, val in contribs.items() if val > 0.001],
        key=lambda x: x[1],
        reverse=True
    )[:3]

    return [label for label, _ in top] if top else ["elevated composite score"]


# nearest neighbours summary
def _neighbours(G, n, max_show=3):
    # return short descriptors for predecessor and successor nodes
    preds = list(G.predecessors(n))[:max_show]
    succs = list(G.successors(n))[:max_show]

    def fmt(nodes):
        parts = []
        for x in nodes:
            d  = G.nodes[x]
            ts = str(d.get("timestamp", ""))[11:19]  # HH:MM:SS
            et = str(d.get("eventType", ""))
            fn = str(d.get("fileName", ""))[:25]
            parts.append(f"{ts} {et} [{fn}]")
        return parts

    return fmt(preds), fmt(succs)


# safe timestamp helper: avoids sort failures on None values
def _ts(G, n):
    ts = G.nodes[n].get("timestamp")
    return ts if ts is not None else pd.Timestamp.min


# main narrative
def writeNarrative(G, filtered, chains,
                   output_path=os.path.join("results", "narrative_timeline.txt")):
    # write triage narrative to text file, sorted chronologically throughout

    os.makedirs("results", exist_ok=True)

    # sort chains by their earliest event timestamp
    chains = sorted(chains, key=lambda c: min(_ts(G, n) for n in c))

    # rebuild node->chain lookup after sorting
    node_chain = {}
    for i, c in enumerate(chains, 1):
        for n in c:
            node_chain[n] = i

    lines = []
    lines.append("  FORENSIC TRIAGE NARRATIVE")
    lines.append(f"  Total flagged events : {len(filtered)}")
    lines.append(f"  Attack chains        : {len(chains)}")
    lines.append("")

    def format_node(n):
        d        = G.nodes[n]
        ts       = d.get("timestamp", "unknown")
        et       = d.get("eventType", "unknown")
        fname    = str(d.get("fileName", "")).strip() or "(no filename)"
        fpath    = str(d.get("filePath", "")).strip() or "(no path)"
        score    = d.get("anomalyScore", 0)
        triage   = _triageScore(score)
        reasons  = _reasons(G, n)
        preds, succs = _neighbours(G, n)

        block = []
        block.append(
            f"  [{n}] {ts}  {et:<22}  "
            f"[triageScore={triage}]  score={score:.4f}"
        )
        block.append(f"    file    : {fname}")
        block.append(f"    path    : {fpath[:80]}")
        block.append(f"    reason  : {'; '.join(reasons)}")
        if preds:
            block.append(f"    prev    : {' | '.join(preds)}")
        if succs:
            block.append(f"    next    : {' | '.join(succs)}")
        return block

    # chains in chronological order
    for i, chain in enumerate(chains, 1):
        chain_nodes = [G.nodes[n] for n in chain]
        t_start  = min(nd.get("timestamp") for nd in chain_nodes)
        t_end    = max(nd.get("timestamp") for nd in chain_nodes)
        duration = (t_end - t_start).total_seconds()
        peak     = max(G.nodes[n].get("anomalyScore", 0) for n in chain)

        lines.append(
            f"  ATTACK CHAIN {i}  |  {len(chain)} events  |  "
            f"duration: {int(duration)}s  |  peak score: {peak:.4f}"
        )
        lines.append(f"  {t_start}  -  {t_end}")

        # events within each chain also sorted chronologically
        for n in sorted(chain, key=lambda x: _ts(G, x)):
            lines.extend(format_node(n))
            lines.append("")

    # ungrouped flagged events sorted chronologically
    ungrouped = [n for n in filtered if n not in node_chain]
    if ungrouped:
        ungrouped_sorted = sorted(ungrouped, key=lambda n: _ts(G, n))
        lines.append(f"  UNGROUPED FLAGGED EVENTS  ({len(ungrouped)} events)")
        for n in ungrouped_sorted:
            lines.extend(format_node(n))
            lines.append("")

    lines.append("  END OF REPORT")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"  Narrative timeline saved: {output_path}")
    return output_path