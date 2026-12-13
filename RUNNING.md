# Running TrueCell

## The self-serve web app (the product)

```bash
pip install flask anndata scikit-learn scanpy numpy
cd truecell_mvp
python app.py
# open http://127.0.0.1:5000
```

- Upload a `.h5ad` single-cell file. The app auto-detects the cell-type label
  column in `.obs` (or type the column name in the box).
- You get a **trust report**: each model's accuracy, confidence, and whether it
  beats the classical PCA baseline on your data.
- No file is stored; it's processed in memory.
- Click "try it on a built-in real dataset" to see it run on 700 real PBMCs.

Tested routes: `/` (upload), `/demo` (built-in real data), `/analyze` (upload handler).

## The command-line benchmark

```bash
cd truecell_mvp
python real_benchmark.py        # runs on real pbmc68k_reduced, writes an HTML report
python -m truecell.run          # the original synthetic demo
python gen_leaderboard.py       # regenerates the public leaderboard JSON
```

## Where real foundation models plug in

The engine (`truecell/engine.py`) lists models in `default_models()`. Add a
wrapper exposing `.embed(X) -> (n_cells, dim)` that loads scGPT or Geneformer
weights and returns their cell embeddings. Everything else — scoring, verdicts,
report, web app — stays the same. Model weights need network access, which this
sandbox blocks but your laptop has.
```

## File map

- `app.py` — Flask web app (upload -> trust report)
- `truecell/engine.py` — preprocess, models, benchmark, report (shared core)
- `truecell/tasks.py` — the annotation scoring task
- `real_benchmark.py` — CLI benchmark on real data
- `gen_leaderboard.py` — builds leaderboard data for the public page
