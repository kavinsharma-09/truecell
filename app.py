"""TrueCell self-serve web app.

A lab uploads a single-cell AnnData file (.h5ad), picks (or lets us detect) the
cell-type label column, and gets a trust report: which model to trust on THEIR
data, benchmarked against a classical baseline. No code required.

    pip install flask anndata scikit-learn scanpy
    python app.py           # then open http://127.0.0.1:5000

This is the Layer-2 product. The compute runs server-side on the real TrueCell
engine (truecell/engine.py).
"""
import os, tempfile, traceback
import numpy as np
from flask import Flask, request, Response
from truecell.engine import run_benchmark, render_report_html

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB cap

LABEL_HINTS = ("cell_type", "celltype", "cell type", "labels", "label",
               "bulk_labels", "annotation", "cluster", "type")

PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>TrueCell</title>
<style>
:root{color-scheme:light}*{box-sizing:border-box}
body{margin:0;background:#f7f8fa;color:#16181d;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;line-height:1.5}
.wrap{max-width:640px;margin:0 auto;padding:60px 22px}
.logo{width:30px;height:30px;border-radius:8px;background:linear-gradient(135deg,#0FA3A3,#1FB6A6);display:inline-block;vertical-align:middle}
h1{display:inline-block;font-size:26px;margin:0 0 0 12px;vertical-align:middle}
p.tag{color:#5b6472;font-size:16px;margin:16px 0 30px}
.card{background:#fff;border:1px solid #e6e8ec;border-radius:16px;padding:26px;box-shadow:0 1px 3px rgba(0,0,0,.04)}
label{display:block;font-size:13px;font-weight:600;color:#374151;margin:0 0 6px}
input[type=file],input[type=text]{width:100%;padding:11px 12px;border:1px solid #d1d5db;border-radius:10px;font-size:14px;margin-bottom:18px;background:#fafbfc}
.btn{background:#0FA3A3;color:#fff;border:none;font-size:15px;font-weight:600;padding:12px 20px;border-radius:10px;cursor:pointer}
.btn:hover{background:#0c8a8a}
.muted{font-size:13px;color:#6b7280;margin-top:16px}
.demo{display:inline-block;margin-top:14px;font-size:14px;color:#0FA3A3;text-decoration:none;font-weight:600}
.err{background:#fee2e2;border:1px solid #fecaca;color:#b91c1c;border-radius:10px;padding:12px 14px;font-size:14px;margin-bottom:20px}
</style></head><body><div class="wrap">
<div><span class="logo"></span><h1>TrueCell</h1></div>
<p class="tag">Upload your single-cell dataset. We tell you which model to trust on it, measured against an honest classical baseline.</p>
__ERR__
<div class="card">
<form action="/analyze" method="post" enctype="multipart/form-data">
<label>Single-cell data file (.h5ad)</label>
<input type="file" name="file" accept=".h5ad" required>
<label>Cell-type label column in obs (optional, we auto-detect)</label>
<input type="text" name="label_col" placeholder="e.g. cell_type">
<button class="btn" type="submit">Run trust report</button>
</form>
</div>
<a class="demo" href="/demo">Or try it on a built-in real dataset &rarr;</a>
<p class="muted">Your file is processed in memory on this machine and not stored. Benchmark compares a PCA baseline, raw genes, and a learned autoencoder; drop in scGPT/Geneformer embeddings to benchmark real foundation models.</p>
</div></body></html>"""


def page(err=""):
    block = f'<div class="err">{err}</div>' if err else ""
    return PAGE.replace("__ERR__", block)


def detect_label(ad, requested):
    cols = list(ad.obs.columns)
    if requested and requested in cols:
        return requested
    n = ad.n_obs
    candidates = []
    for c in cols:
        s = ad.obs[c]
        try:
            nun = s.nunique()
        except Exception:
            continue
        if 2 <= nun <= max(2, n // 5) and (str(s.dtype) in ("category", "object") or s.dtype == object):
            score = 0
            lc = c.lower()
            for h in LABEL_HINTS:
                if h in lc:
                    score += 10
            candidates.append((score, -nun, c))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][2]


def analyze_file(path, label_col=None, dataset_name=None):
    """Core pipeline, usable without the web server (so it's testable)."""
    import anndata as adata
    ad = adata.read_h5ad(path)
    col = detect_label(ad, label_col)
    if col is None:
        raise ValueError("Could not find a cell-type label column in .obs. "
                         "Pass the column name explicitly.")
    labels = ad.obs[col].astype(str).values
    classes = sorted(set(labels))
    if len(classes) < 2:
        raise ValueError(f"Label column '{col}' has fewer than 2 classes.")
    y = np.array([classes.index(l) for l in labels])
    X = ad.X
    name = dataset_name or os.path.basename(path)
    payload = run_benchmark(X, y, classes, name,
                            note=f"Label column used: '{col}'. {ad.n_obs} cells, {ad.n_vars} genes.")
    return render_report_html(payload)


@app.route("/")
def home():
    return page()


@app.route("/analyze", methods=["POST"])
def analyze():
    f = request.files.get("file")
    if not f or f.filename == "":
        return page("Please choose a .h5ad file."), 400
    if not f.filename.lower().endswith(".h5ad"):
        return page("File must be a .h5ad (AnnData) file."), 400
    label_col = (request.form.get("label_col") or "").strip() or None
    tmp = tempfile.NamedTemporaryFile(suffix=".h5ad", delete=False)
    try:
        f.save(tmp.name)
        html = analyze_file(tmp.name, label_col, dataset_name=f.filename)
        return Response(html, mimetype="text/html")
    except Exception as e:
        traceback.print_exc()
        return page(f"Could not analyze that file: {e}"), 400
    finally:
        try: os.unlink(tmp.name)
        except OSError: pass


@app.route("/demo")
def demo():
    try:
        import scanpy as sc
        ad = sc.datasets.pbmc68k_reduced()
        labels = ad.obs["bulk_labels"].astype(str).values
        classes = sorted(set(labels))
        y = np.array([classes.index(l) for l in labels])
        payload = run_benchmark(ad.X, y, classes,
                                "pbmc68k_reduced (built-in real dataset)",
                                note="Built-in demo: 700 real PBMCs, label column 'bulk_labels'.")
        return Response(render_report_html(payload), mimetype="text/html")
    except Exception as e:
        traceback.print_exc()
        return page(f"Demo failed: {e}"), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
