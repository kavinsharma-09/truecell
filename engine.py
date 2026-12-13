"""Reusable TrueCell engine: preprocess -> embed (several models) -> score ->
trust report. Shared by the CLI benchmark and the web app.
"""
import datetime
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from truecell.tasks import annotation_task


# ---------------- preprocessing ----------------
def to_dense(X):
    return np.asarray(X.todense() if hasattr(X, "todense") else X, dtype=np.float32)

def preprocess(X):
    """Light, safe normalization. If values look like raw counts, library-size
    normalize + log1p. Then hand off; models standardize internally."""
    X = to_dense(X)
    if np.nanmax(X) > 50:                      # looks like counts
        libsize = X.sum(axis=1, keepdims=True)
        libsize[libsize == 0] = 1.0
        X = np.log1p(X / libsize * 1e4)
    return np.nan_to_num(X)


# ---------------- models (each exposes .embed(X)) ----------------
class PCABaseline:
    name = "PCA baseline (classical)"
    def __init__(self, k=50): self.k = k
    def embed(self, X):
        Xs = StandardScaler().fit_transform(X)
        k = min(self.k, Xs.shape[1], Xs.shape[0])
        return PCA(n_components=k, random_state=0).fit_transform(Xs)

class RawGenes:
    name = "Raw genes (no model)"
    def embed(self, X):
        return StandardScaler().fit_transform(X)

class Autoencoder:
    name = "Autoencoder (learned, 32-d)"
    def __init__(self, bottleneck=32, seed=0): self.b = bottleneck; self.seed = seed
    def embed(self, X):
        Xs = StandardScaler().fit_transform(X)
        net = MLPRegressor(hidden_layer_sizes=(128, self.b, 128), activation="tanh",
                           max_iter=300, random_state=self.seed)
        net.fit(Xs, Xs)
        a = Xs
        for i in range(2):
            a = np.tanh(a @ net.coefs_[i] + net.intercepts_[i])
        return a

def default_models():
    return [PCABaseline(), RawGenes(), Autoencoder()]


# ---------------- run + report ----------------
def run_benchmark(X, y, classes, dataset_name, note=""):
    X = preprocess(X)
    results = {}
    for m in default_models():
        results[m.name] = annotation_task(m.embed(X), y, test_size=0.3, k=15, seed=0)
    base = results["PCA baseline (classical)"]["accuracy"]
    rows = []
    for name, mm in results.items():
        delta = round(mm["accuracy"] - base, 4)
        if name == "PCA baseline (classical)": verdict = "BASELINE"
        elif delta > 0.01: verdict = "TRUST: beats baseline"
        elif delta < -0.01: verdict = "DO NOT TRUST: worse than baseline"
        else: verdict = "NO ADVANTAGE: ties baseline"
        rows.append({"model": name, "accuracy": round(mm["accuracy"], 3),
                     "f1": round(mm["macro_f1"], 3), "confidence": round(mm["mean_confidence"], 3),
                     "delta": delta, "verdict": verdict})
    rows.sort(key=lambda r: r["accuracy"], reverse=True)
    return {"dataset": dataset_name, "n_cells": int(X.shape[0]), "n_genes": int(X.shape[1]),
            "n_types": len(classes), "classes": list(classes),
            "task": "cell-type annotation, held-out accuracy (kNN, k=15)",
            "baseline": "PCA baseline (classical)", "note": note,
            "generated": datetime.date.today().isoformat(), "rows": rows}


def render_report_html(p):
    def badge(v):
        if v == "BASELINE": return '<span class="bg base">BASELINE</span>'
        if v.startswith("TRUST"): return '<span class="bg win">TRUST</span>'
        if v.startswith("DO NOT"): return '<span class="bg fail">DO NOT TRUST</span>'
        return '<span class="bg tie">NO ADVANTAGE</span>'
    def dcell(d):
        if d == 0: return '<span class="z">—</span>'
        c = "pos" if d > 0 else "neg"
        return f'<span class="{c}">{"+" if d>0 else ""}{d*100:.1f} pts</span>'
    tr = "".join(
        f"<tr><td class='m'>{r['model']}</td><td>{r['accuracy']:.3f}</td>"
        f"<td>{r['f1']:.3f}</td><td>{r['confidence']:.3f}</td>"
        f"<td>{dcell(r['delta'])}</td><td>{badge(r['verdict'])}</td></tr>" for r in p["rows"])
    best = p["rows"][0]
    headline = (f"On this dataset the top performer is <b>{best['model']}</b> at "
                f"{best['accuracy']:.1%} accuracy. "
                + ("A learned model beats the classical baseline here."
                   if best["model"].startswith(("Autoencoder",))
                   else "No learned model beats the classical PCA baseline here, so the simpler method wins."))
    note = f"<div class='foot'>{p['note']}</div>" if p.get("note") else ""
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>TrueCell Trust Report</title>
<style>
:root{{color-scheme:light}}*{{box-sizing:border-box}}
body{{margin:0;background:#f7f8fa;color:#16181d;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;line-height:1.5}}
.wrap{{max-width:840px;margin:0 auto;padding:36px 22px 60px}}
.logo{{width:26px;height:26px;border-radius:7px;background:linear-gradient(135deg,#0FA3A3,#1FB6A6);display:inline-block;vertical-align:middle}}
h1{{display:inline-block;font-size:22px;margin:0 0 0 10px;vertical-align:middle}}
.meta{{color:#5b6472;font-size:13px;margin:14px 0 22px}}.meta b{{color:#16181d}}
.headline{{background:#eef7f6;border:1px solid #bfe3df;border-radius:12px;padding:14px 16px;font-size:15px;color:#0E3A4D;margin-bottom:22px}}
.grid{{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:22px}}
.stat{{flex:1 1 150px;background:#fff;border:1px solid #e6e8ec;border-radius:12px;padding:13px 15px}}
.stat .n{{font-size:22px;font-weight:700}}.stat .l{{font-size:12px;color:#6b7280;margin-top:2px}}
table{{width:100%;border-collapse:collapse;font-size:14px;background:#fff;border:1px solid #e6e8ec;border-radius:12px;overflow:hidden}}
th,td{{text-align:left;padding:11px 14px;border-top:1px solid #f0f1f3}}
th{{font-size:11px;text-transform:uppercase;letter-spacing:.4px;color:#9099a6;border-top:none;background:#fafbfc}}
td.m{{font-weight:600}}
.bg{{font-size:11px;font-weight:700;padding:3px 8px;border-radius:999px;white-space:nowrap}}
.base{{background:#eef2ff;color:#4338ca}}.win{{background:#dcfce7;color:#15803d}}.tie{{background:#f1f5f9;color:#475569}}.fail{{background:#fee2e2;color:#b91c1c}}
.pos{{color:#15803d}}.neg{{color:#b91c1c}}.z{{color:#64748b}}
.foot{{margin-top:22px;color:#6b7280;font-size:12px}}h2{{font-size:15px;margin:26px 0 10px}}
a.back{{display:inline-block;margin-top:24px;font-size:13px;color:#0FA3A3;text-decoration:none;font-weight:600}}
</style></head><body><div class="wrap">
<div><span class="logo"></span><h1>TrueCell Trust Report</h1></div>
<div class="meta">Dataset: <b>{p['dataset']}</b> &nbsp;·&nbsp; task: {p['task']} &nbsp;·&nbsp; generated {p['generated']}</div>
<div class="headline"><b>Verdict:</b> {headline}</div>
<div class="grid">
<div class="stat"><div class="n">{p['n_cells']}</div><div class="l">cells</div></div>
<div class="stat"><div class="n">{p['n_genes']}</div><div class="l">genes</div></div>
<div class="stat"><div class="n">{p['n_types']}</div><div class="l">cell types</div></div>
<div class="stat"><div class="n">{len(p['rows'])}</div><div class="l">models compared</div></div>
</div>
<h2>Results</h2>
<table><thead><tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th><th>Confidence</th><th>vs baseline</th><th>Verdict</th></tr></thead>
<tbody>{tr}</tbody></table>
<div class="foot">Method: each model embeds the cells; a kNN classifier (k=15) trains on 70% and scores a held-out 30%, stratified by cell type. Every model is judged against the classical PCA baseline on identical data. Plug scGPT/Geneformer embeddings as additional models to benchmark real foundation models.</div>
{note}
<a class="back" href="/">&larr; Analyze another dataset</a>
</div></body></html>"""
