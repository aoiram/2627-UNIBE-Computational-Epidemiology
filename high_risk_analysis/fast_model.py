"""Fast copy of model.run_spatial_simulation that gives identical results (mode
'Two-Level (Cluster SIR + Graph)' only). Instead of the history/summary DataFrames it
returns the S/I/R trajectories as arrays of shape (n_steps+1, n). The order of all
random draws and floating-point operations is identical to the original."""
import math
import numpy as np
from model import sir_step, ca_infection_prob


def prepare(df, edges_df):
    n = len(df)
    id_to_idx = {int(r["id"]): idx for idx, r in df.iterrows()}
    adj = {i: [] for i in range(n)}
    for _, e in edges_df.iterrows():
        u, v = id_to_idx[int(e["src"])], id_to_idx[int(e["dst"])]
        adj[u].append((v, float(e["distance_km"]), bool(e["crosses_barrier"])))
        adj[v].append((u, float(e["distance_km"]), bool(e["crosses_barrier"])))
    return {
        "n": n, "id_to_idx": id_to_idx, "adj": adj,
        "areas": df["area_ha"].to_numpy(dtype=float),
        "suit": df["vector_suitability"].to_numpy(dtype=float),
    }


def run_fast(prep, params, seed_ids, n_steps=40, seed=42):
    rng = np.random.default_rng(seed)
    n, adj, areas, suitability = prep["n"], prep["adj"], prep["areas"], prep["suit"]
    median_area = float(np.median(areas))
    S, I, R = np.ones(n), np.zeros(n), np.zeros(n)
    init_inf = float(params["initial_infected_portion"])
    for sid in seed_ids:
        if sid in prep["id_to_idx"]:
            idx = prep["id_to_idx"][sid]
            S[idx], I[idx], R[idx] = 1.0 - init_inf, init_inf, 0.0
    vec_density = float(params["vector_density"]); base_beta = float(params["base_beta"])
    breakthrough = float(params["breakthrough_threshold"]); base_rec = float(params["cluster_recovery_rate"])
    dist_decay = float(params["distance_decay"]); barrier_pen = float(params["alpine_barrier_penalty"])
    p_graph = float(params["graph_transmission_p"]); sev_w = float(params["severity_weight"])
    noise_prob = float(params["random_noise_prob"])

    traj = np.empty((3, n_steps + 1, n))
    for t in range(n_steps + 1):
        traj[0, t], traj[1, t], traj[2, t] = S, I, R
        if t == n_steps:
            break
        S_next, I_next, R_next = S.copy(), I.copy(), R.copy()
        for i in range(n):
            k_eff = 0.0
            for nbr, dist_km, is_barrier in adj[i]:
                if I[nbr] <= 0.0:
                    continue
                dist_factor = math.exp(-dist_decay * dist_km)
                barrier_factor = (1.0 - barrier_pen) if is_barrier else 1.0
                sev = min(1.0, (I[nbr] / max(breakthrough, 0.01)) * sev_w) * I[nbr] * 2.5
                k_eff += dist_factor * barrier_factor * sev
            p_nbr = ca_infection_prob(p_graph, k_eff) if k_eff > 0 else 0.0
            p_jump = 1.0 - (1.0 - p_nbr) * (1.0 - noise_prob)
            if I[i] < 0.001 and S[i] > 0.05 and rng.random() < p_jump:
                intro = min(init_inf, S[i])
                S_next[i] -= intro
                I_next[i] += intro
            if I_next[i] > 0.0:
                beta_c = base_beta * vec_density * suitability[i]
                size_scale = (median_area / areas[i]) ** 0.35
                gamma_c = base_rec * size_scale * (1.0 if I_next[i] >= breakthrough else 0.15)
                s_new, i_new, r_new = sir_step(S_next[i], I_next[i], R_next[i], beta_c, gamma_c, dt=0.5)
                if i_new < 0.005 and r_new > 0.25:
                    r_new = min(1.0, r_new + i_new)
                    i_new = 0.0
                S_next[i], I_next[i], R_next[i] = s_new, i_new, r_new
        S, I, R = S_next, I_next, R_next
    return traj
