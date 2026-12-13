"""The trust report: the thing a customer actually pays for.

Given each model's metrics on a task, decide whether a foundation model is
worth trusting on this data, i.e. whether it beats the classical baseline.
"""


def build_trust_report(results, baseline_name="PCA_baseline", margin=0.01):
    """`results`: {model_name: metrics_dict} from a task.

    Returns a structured verdict plus a human-readable summary.
    """
    baseline = results.get(baseline_name)
    if baseline is None:
        raise ValueError(f"No baseline '{baseline_name}' in results.")
    base_acc = baseline["accuracy"]

    verdicts = {}
    for name, m in results.items():
        if name == baseline_name:
            continue
        delta = m["accuracy"] - base_acc
        if delta > margin:
            verdict = "TRUST: beats baseline"
        elif delta < -margin:
            verdict = "DO NOT TRUST: worse than baseline"
        else:
            verdict = "NO ADVANTAGE: ties baseline (use the simpler method)"
        verdicts[name] = {
            "accuracy": m["accuracy"],
            "delta_vs_baseline": round(delta, 4),
            "mean_confidence": m["mean_confidence"],
            "verdict": verdict,
        }
    return {"baseline_accuracy": base_acc, "models": verdicts}


def render(report):
    lines = ["=" * 60, "TRUECELL TRUST REPORT  (task: cell-type annotation)", "=" * 60,
             f"Baseline (PCA) accuracy: {report['baseline_accuracy']:.3f}", ""]
    for name, v in report["models"].items():
        lines += [
            f"Model: {name}",
            f"  accuracy        : {v['accuracy']:.3f}",
            f"  vs baseline     : {v['delta_vs_baseline']:+.3f}",
            f"  mean confidence : {v['mean_confidence']:.3f}",
            f"  --> {v['verdict']}",
            "",
        ]
    lines.append("=" * 60)
    return "\n".join(lines)
