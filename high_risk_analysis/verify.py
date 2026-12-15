"""Checks that fast_model returns exactly (bit for bit) the same S/I/R as model.run_spatial_simulation."""
import time, numpy as np
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
_SRC = HERE.parent / "src"          # repo layout: high_risk_analysis/ next to src/
if (_SRC / "model.py").exists():
    sys.path.insert(0, str(_SRC))   # otherwise: model.py/data.py are in the same folder
from data import load_swiss_vineyards, calibrate_params_from_data
from model import build_vineyard_graph, run_spatial_simulation
from fast_model import prepare, run_fast

df = load_swiss_vineyards()
params, _ = calibrate_params_from_data(df)
ok = True
for max_km in [50.0, 75.0]:  # calibrated threshold and the one used in the main analysis
    params["max_connection_km"] = max_km
    edges = build_vineyard_graph(df, max_km)
    prep = prepare(df, edges)
    print(f"max_connection_km = {max_km:g}: {len(edges)} edges")
    for start in [9, 18, 14, 0]:
        for seed in [1, 7, 123, 10042, 10499]:
            t0 = time.time(); hist, _ = run_spatial_simulation(df, edges, params, [start], n_steps=40, seed=seed); t1 = time.time()
            tr = run_fast(prep, params, [start], 40, seed); t2 = time.time()
            for k, c in enumerate("SIR"):
                orig = hist.pivot(index="step", columns="id", values=c).to_numpy()
                if not np.array_equal(orig, tr[k]):
                    ok = False; print("MISMATCH", start, seed, c, np.abs(orig - tr[k]).max())
        print(f"  start {start}: original {t1-t0:.2f}s, fast {t2-t1:.3f}s")
msg = "ALL IDENTICAL" if ok else "MISMATCH FOUND"
print(msg)
