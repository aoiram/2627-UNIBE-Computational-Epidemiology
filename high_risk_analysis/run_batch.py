"""Batch: 500 runs per start location, mode 'Two-Level (Cluster SIR + Graph)', n_steps=40.
Parameters from data.calibrate_params_from_data, edges from build_vineyard_graph.
Seeds: run r uses seed = 10000 + r for every start location (common random numbers),
so results are reproducible and paired across start locations.
Main analysis uses max_connection_km = 75 (at 50 km, Basel and Bündner Herrschaft have no edges).
Only the edge threshold changes; distance_decay etc. stay at their calibrated values.
Usage: python run_batch.py [--runs 500] [--out results.csv] [--noise 0] [--max-km 75]"""
import argparse, time
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
_SRC = HERE.parent / "src"          # repo layout: high_risk_analysis/ next to src/
if (_SRC / "model.py").exists():
    sys.path.insert(0, str(_SRC))   # otherwise: model.py/data.py are in the same folder
import numpy as np, pandas as pd
from data import load_swiss_vineyards, calibrate_params_from_data
from model import build_vineyard_graph
from fast_model import prepare, run_fast

STARTS = {9: "Genève", 18: "Bündner Herrschaft", 14: "Basel-Landschaft & Fricktal", 0: "Sottoceneri"}
N_STEPS, SEED_BASE, THRESH = 40, 10000, 0.01

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--out", default=str(HERE / "results.csv"))
    ap.add_argument("--noise", type=float, default=None, help="Sensitivity analysis: override random_noise_prob")
    ap.add_argument("--max-km", type=float, default=75.0,
                    help="max_connection_km for the graph edges (default 75; calibrated value is 50)")
    a = ap.parse_args()
    df = load_swiss_vineyards()
    params, _ = calibrate_params_from_data(df)
    if a.noise is not None:
        params["random_noise_prob"] = a.noise
    params["max_connection_km"] = a.max_km
    edges = build_vineyard_graph(df, params["max_connection_km"])
    prep = prepare(df, edges)
    ids = df["id"].to_numpy(); names = df["name"].to_numpy()
    rows = []; t0 = time.time()
    for sid, sname in STARTS.items():
        for r in range(a.runs):
            seed = SEED_BASE + r
            S, I, R = run_fast(prep, params, [sid], N_STEPS, seed)
            hit = I >= THRESH                       # (steps, n)
            infected = hit.any(axis=0)
            first = np.where(infected, hit.argmax(axis=0), -1)
            for k in range(len(ids)):
                rows.append((sid, sname, r, seed, int(ids[k]), names[k], int(ids[k]) == sid,
                             bool(infected[k]), int(first[k]) if infected[k] else np.nan,
                             float(I[:, k].max()), float(I[-1, k]), float(R[-1, k])))
    out = pd.DataFrame(rows, columns=["start_id", "start_name", "run", "seed", "region_id", "region_name",
                                      "is_start", "infected", "first_step", "max_I", "final_I", "final_R"])
    out["final_affected"] = out.final_I + out.final_R  # affected share at the end (I+R)
    out["max_km"] = a.max_km                            # so analyse.py rebuilds the same graph
    out["noise_prob"] = params["random_noise_prob"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"{len(out)} rows in {time.time()-t0:.1f}s -> {a.out}")

if __name__ == "__main__":
    main()
