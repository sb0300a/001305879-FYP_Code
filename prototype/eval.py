import numpy as np
import pandas as pd
import os

# load ground truth anomalies
def load_ground_truth(gt_csv):
    gt = pd.read_csv(gt_csv)
    gt["timestamp"] = pd.to_datetime(gt["timestamp"], utc=True)
    return gt


# node & ground truth matching
def evaluateGroundTruth(graph, flaggedNodes, gtCsv, timeToleranceSec=300):

    gt = pd.read_csv(gtCsv)
    gt["timestamp"] = pd.to_datetime(gt["timestamp"], utc=True)
    detectableGt = gt[gt["observable_in_plaso"] == "yes"]

    matched, missed = [], []

    for _, row in detectableGt.iterrows():
        gtTime  = row["timestamp"]
        gtLabel = str(row.get("action_label", "")).lower()
        match   = False

        for n in flaggedNodes:
            node     = graph.nodes[n]
            nodeTime = node.get("timestamp")
            file     = str(node.get("fileName", "")).lower()
            path     = str(node.get("filePath",  "")).lower()
            event    = str(node.get("eventType", "")).lower()

            timeMatch = (
                nodeTime is not None and
                abs((nodeTime - gtTime).total_seconds()) <= timeToleranceSec
            )

            heurMatch = (
                ("usb" in gtLabel and ("usb" in event or "rm#" in file))
                or ("copy" in gtLabel and ("copy" in event or "secret" in file))
                or ("rename" in gtLabel and ("rename" in event or ".lnk" in file))
                or (("google drive" in gtLabel or "install" in gtLabel or
                     "cloud" in gtLabel) and
                    ("googledrive" in file or "googledrivesync" in file or
                     "icloud" in file))
                or ("network drive" in gtLabel and "\\\\" in path)
                or ("delete" in gtLabel and
                    ("delete" in event or "remove" in event
                     or "truncate" in event or "recycle" in path))
                or (("create" in gtLabel or "document" in gtLabel) and
                    ("resignation" in file or file.endswith(".docx")))
                or ("print" in gtLabel and
                    (file.endswith(".xps") or "print" in event))
                or ("eraser"   in gtLabel and "eraser"   in file)
                or ("ccleaner" in gtLabel and
                    ("ccsetup" in file or "ccleaner" in file))
                or ("wipe" in gtLabel and
                    ("eraser" in file or "temp" in path))
                or ("recycle" in gtLabel and "recycle" in path)
            )

            if timeMatch or heurMatch:
                match = True
                break

        (matched if match else missed).append(row)

    tp = len(matched)
    print(f"\n  GT events total    : {len(gt)}")
    print(f"  Detectable events  : {len(detectableGt)}")
    print(f"  Flagged nodes      : {len(flaggedNodes)}")
    print(f"  Matched GT events  : {tp}")
    print(f"  Recall (detectable): {tp / max(len(detectableGt), 1) * 100:.1f}%")

    if missed:
        print("\n  Missed Ground Truth Events:")
        for row in missed:
            print(f"    {row['timestamp']} | {row.get('category','')} | "
                  f"{row.get('action_label','')} | {row.get('description','')}")

    return matched, missed


# detection metrics
def compute_detection_metrics(matched, missed, total_flagged):
    TP = len(matched)
    FN = len(missed)
    FP = max(total_flagged - TP, 0)

    precision = TP / max(TP + FP, 1)
    recall    = TP / max(TP + FN, 1)
    f1        = (2 * precision * recall / (precision + recall)
                 if precision + recall > 0 else 0)

    # linear baseline
    linear_baseline_prec = 16 / 1651
    improvement = precision / max(linear_baseline_prec, 1e-9)

    print(f"\n  TP: {TP}  |  FP: {FP}  |  FN: {FN}")
    print(f"  Precision : {precision*100:.2f}%")
    print(f"  Recall    : {recall*100:.2f}%")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"\n  Linear baseline precision   : {linear_baseline_prec*100:.2f}%")
    print(f"  Precision improvement       : {improvement:.1f}x over linear baseline")

    return {"TP": TP, "FP": FP, "FN": FN,
            "precision": precision, "recall": recall, "f1": f1}


# threshold sensitivity analysis
def threshold_sensitivity(graph, gt_csv, thresholds=None):
    # reevaluate detection metrics at percentile thresholds using anomaly scores written onto graph by main.py second pass

    if thresholds is None:
        thresholds = [70, 75, 80, 85, 90, 95]

    from prototype.metrics import computeEventBurst

    gt = pd.read_csv(gt_csv)
    gt["timestamp"] = pd.to_datetime(gt["timestamp"], utc=True)
    detectableGt = gt[gt["observable_in_plaso"] == "yes"]

    baseline_scores = {n: graph.nodes[n].get("anomalyScore", 0) for n in graph.nodes}
    score_values    = list(baseline_scores.values())
    baseline_burst  = {n: graph.nodes[n].get("burstScore", None) for n in graph.nodes}

    print("\n  Threshold Sensitivity Analysis \n")
    print(f"  {'Threshold':>10} {'Flagged':>8} {'Filtered':>10} "
          f"{'TP':>5} {'FP':>5} {'FN':>5} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("  " + "-" * 80)

    results = []
    for pct in thresholds:
        thresh            = np.percentile(score_values, pct)
        flagged_at_thresh = [n for n, s in baseline_scores.items() if s >= thresh]

        bursts = {}
        for n in flagged_at_thresh:
            cached   = baseline_burst[n]
            bursts[n] = cached if cached is not None \
                        else computeEventBurst(graph, n, window=60)

        filtered_at_thresh = [n for n in flagged_at_thresh if bursts[n] <= 0.5]

        matched_t, missed_t = [], []
        for _, row in detectableGt.iterrows():
            gtTime  = row["timestamp"]
            gtLabel = str(row.get("action_label", "")).lower()
            match   = False
            for n in filtered_at_thresh:
                node     = graph.nodes[n]
                nodeTime = node.get("timestamp")
                file     = str(node.get("fileName", "")).lower()
                path     = str(node.get("filePath",  "")).lower()
                event    = str(node.get("eventType", "")).lower()
                timeMatch = (nodeTime is not None and
                             abs((nodeTime - gtTime).total_seconds()) <= 300)
                heurMatch = (
                    ("usb" in gtLabel and ("usb" in event or "rm#" in file))
                    or ("copy" in gtLabel and ("copy" in event or "secret" in file))
                    or ("rename" in gtLabel and ("rename" in event or ".lnk" in file))
                    or (("google drive" in gtLabel or "install" in gtLabel or
                         "cloud" in gtLabel) and
                        ("googledrive" in file or "googledrivesync" in file or
                         "icloud" in file))
                    or ("network drive" in gtLabel and "\\\\" in path)
                    or ("delete" in gtLabel and
                        ("delete" in event or "remove" in event
                         or "truncate" in event or "recycle" in path))
                    or (("create" in gtLabel or "document" in gtLabel) and
                        ("resignation" in file or file.endswith(".docx")))
                    or ("print" in gtLabel and
                        (file.endswith(".xps") or "print" in event))
                    or ("eraser"   in gtLabel and "eraser"   in file)
                    or ("ccleaner" in gtLabel and
                        ("ccsetup" in file or "ccleaner" in file))
                    or ("wipe" in gtLabel and
                        ("eraser" in file or "temp" in path))
                    or ("recycle" in gtLabel and "recycle" in path)
                )
                if timeMatch or heurMatch:
                    match = True
                    break
            (matched_t if match else missed_t).append(row)

        tp   = len(matched_t)
        fp   = max(len(filtered_at_thresh) - tp, 0)
        fn   = len(missed_t)
        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1   = (2 * prec * rec / (prec + rec) if prec + rec > 0 else 0)

        print(f"  {pct:>10}th {len(flagged_at_thresh):>8} "
              f"{len(filtered_at_thresh):>10} "
              f"{tp:>5} {fp:>5} {fn:>5} "
              f"{prec*100:>9.2f}% {rec*100:>7.2f}% {f1:>8.4f}")

        results.append((pct, len(flagged_at_thresh), len(filtered_at_thresh),
                        tp, fp, fn, prec, rec, f1))

    df = pd.DataFrame(results, columns=[
        "Threshold_Pct", "Flagged", "BurstFiltered",
        "TP", "FP", "FN", "Precision", "Recall", "F1"
    ])
    df["Precision"] = (df["Precision"] * 100).round(2)
    df["Recall"]    = (df["Recall"]    * 100).round(2)
    df["F1"]        = df["F1"].round(4)
    df.to_csv(os.path.join("results", "threshold_sensitivity.csv"), index=False)
    print(f"\n  Saved: results/threshold_sensitivity.csv")
    return results

#testtttt
# timeline alignment accuracy
def timeline_alignment(graph, flagged_nodes, gt_csv):
    gt = load_ground_truth(gt_csv)
    deviations = []
    for _, row in gt.iterrows():
        gt_time = row["timestamp"]
        best = min(
            (abs((graph.nodes[n].get("timestamp") - gt_time).total_seconds())
             for n in flagged_nodes
             if graph.nodes[n].get("timestamp") is not None),
            default=None
        )
        if best is not None:
            deviations.append(best)
    if not deviations:
        return None
    print(f"\n  Mean temporal deviation : {np.mean(deviations):,.1f}s  "
          f"({np.mean(deviations)/3600:.2f} hrs)")
    print(f"  Median deviation        : {np.median(deviations):,.1f}s  "
          f"({np.median(deviations)/3600:.2f} hrs)")
    print(f"  (Measured against all 49 GT events including 33 non-detectable)")
    return deviations


# attack chain metrics
def attack_chain_metrics(chains):
    if not chains:
        print("\n  No chains detected")
        return 0
    sizes = [len(c) for c in chains]
    print(f"\n  Chains detected         : {len(chains)}")
    print(f"  Avg nodes per chain     : {sum(sizes)/len(sizes):.2f}")
    print(f"  Longest chain           : {max(sizes)} nodes")
    print(f"  Shortest chain          : {min(sizes)} nodes")
    return sum(sizes) / len(sizes)


# workload reduction
def workload_reduction(graph, flagged_nodes):
    total     = graph.number_of_nodes()
    reduction = 1 - len(flagged_nodes) / max(total, 1)
    print(f"\n  Total events            : {total}")
    print(f"  Events for review       : {len(flagged_nodes)}")
    print(f"  Workload reduction      : {reduction*100:.2f}%")
    return reduction


# save evaluation summary CSV
def saveEvalSummary(metrics, chains, flagged_nodes, total_nodes,
                    output_path=os.path.join("results", "evaluation_summary.csv")):
    sizes = [len(c) for c in chains] if chains else [0]
    row = {
        "TP":                metrics["TP"],
        "FP":                metrics["FP"],
        "FN":                metrics["FN"],
        "Precision":         round(metrics["precision"], 4),
        "Recall":            round(metrics["recall"],    4),
        "F1":                round(metrics["f1"],        4),
        "FlaggedEvents":     len(flagged_nodes),
        "TotalEvents":       total_nodes,
        "WorkloadReduction": round((1 - len(flagged_nodes) / max(total_nodes, 1)) * 100, 2),
        "ChainsDetected":    len(chains),
        "AvgChainLength":    round(sum(sizes) / max(len(sizes), 1), 2),
    }
    pd.DataFrame([row]).to_csv(output_path, index=False)
    print(f"\n  Evaluation summary saved:  {output_path}")

