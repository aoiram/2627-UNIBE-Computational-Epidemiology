import math
import numpy as np
import pandas as pd
from data import haversine_km, crosses_alpine_barrier


# --- Adapted from course tutorials (T1, T2, T5) ---

def sir_step(S, I, R, beta, gamma, dt=0.25):
    dS = -beta * S * I
    dI = beta * S * I - gamma * I
    dR = gamma * I
    S = max(0.0, S + dS * dt)
    I = max(0.0, I + dI * dt)
    R = min(1.0, R + dR * dt)
    tot = S + I + R
    return S / tot, I / tot, R / tot


def gillespie_sir(N, beta, gamma, I0=1, tmax=50.0, seed=1):
    rng = np.random.default_rng(seed)
    S, I, R, t = N - I0, I0, 0, 0.0
    rec = [(t, S, I, R)]
    while I > 0 and t < tmax:
        a_inf = beta * S * I / N
        a_rec = gamma * I
        a_tot = a_inf + a_rec
        if a_tot <= 0:
            break
        t = t + rng.exponential(1.0 / a_tot)
        if rng.random() < a_inf / a_tot:
            S -= 1
            I += 1
        else:
            I -= 1
            R += 1
        rec.append((t, S, I, R))
    return pd.DataFrame(rec, columns=["time", "S", "I", "R"])


def ca_infection_prob(p, k):
    return 1.0 - (1.0 - p) ** k


# --- Spatial vineyard graph model ---

def build_vineyard_graph(df, max_km):
    edges = []
    n = len(df)
    for i in range(n):
        a = df.iloc[i]
        for j in range(i + 1, n):
            b = df.iloc[j]
            d = haversine_km(a["lat"], a["lon"], b["lat"], b["lon"])
            if d <= max_km:
                barrier = crosses_alpine_barrier(a, b)
                edges.append({
                    "src": int(a["id"]),
                    "dst": int(b["id"]),
                    "lon1": float(a["lon"]),
                    "lat1": float(a["lat"]),
                    "lon2": float(b["lon"]),
                    "lat2": float(b["lat"]),
                    "distance_km": round(d, 1),
                    "crosses_barrier": barrier,
                    "edge_color": [234, 88, 12, 140] if barrier else [120, 130, 145, 110],
                    "edge_width": 2 if barrier else 1.5,
                })
    return pd.DataFrame(edges)


def node_color(S, I, R, threshold):
    # Red = infected, Blue = uprooted/recovered, Green = healthy
    if I >= 0.01:
        sev = min(1.0, I / max(threshold * 2.0, 0.15))
        return [int(200 + 45 * sev), int(110 * (1 - sev)), int(40 * (1 - sev)), 225]
    if R >= 0.50:
        return [37, 99, 235, 220]
    if R >= 0.10:
        return [56, 152, 210, 210]
    return [34, 160, 70, 210]


def run_spatial_simulation(df, edges_df, params, seed_ids, mode="Two-Level (Cluster SIR + Graph)", n_steps=40, seed=42):
    rng = np.random.default_rng(seed)
    n = len(df)
    id_to_idx = {int(r["id"]): idx for idx, r in df.iterrows()}

    adj = {i: [] for i in range(n)}
    if not edges_df.empty:
        for _, e in edges_df.iterrows():
            u, v = id_to_idx[int(e["src"])], id_to_idx[int(e["dst"])]
            adj[u].append((v, float(e["distance_km"]), bool(e["crosses_barrier"])))
            adj[v].append((u, float(e["distance_km"]), bool(e["crosses_barrier"])))

    areas = df["area_ha"].to_numpy(dtype=float)
    median_area = float(np.median(areas))
    suitability = df["vector_suitability"].to_numpy(dtype=float)

    S = np.ones(n)
    I = np.zeros(n)
    R = np.zeros(n)

    init_inf = float(params["initial_infected_portion"])
    for sid in seed_ids:
        if sid in id_to_idx:
            idx = id_to_idx[sid]
            if mode == "Boolean Graph (Prof. Simplified)":
                S[idx], I[idx], R[idx] = 0.0, 1.0, 0.0
            else:
                S[idx], I[idx], R[idx] = 1.0 - init_inf, init_inf, 0.0

    vec_density = float(params["vector_density"])
    base_beta = float(params["base_beta"])
    plants_per_ha = int(params["plants_per_ha"])
    breakthrough = float(params["breakthrough_threshold"])
    base_rec = float(params["cluster_recovery_rate"])
    dist_decay = float(params["distance_decay"])
    barrier_pen = float(params["alpine_barrier_penalty"])
    p_graph = float(params["graph_transmission_p"])
    sev_w = float(params["severity_weight"])
    noise_prob = float(params["random_noise_prob"])

    history = []
    summary = []

    for t in range(n_steps + 1):
        for i in range(n):
            row = df.iloc[i]
            if I[i] >= breakthrough:
                status = "Infected (Breakthrough)"
            elif I[i] >= 0.01:
                status = "Infected (Early)"
            elif R[i] >= 0.50:
                status = "Recovered (Uprooted)"
            else:
                status = "Healthy"

            history.append({
                "step": t,
                "id": int(row["id"]),
                "name": row["name"],
                "canton": row["canton"],
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "area_ha": float(areas[i]),
                "n_plants": int(areas[i] * plants_per_ha),
                "S": float(S[i]),
                "I": float(I[i]),
                "R": float(R[i]),
                "S_pct": f"{S[i] * 100:.1f}%",
                "I_pct": f"{I[i] * 100:.1f}%",
                "R_pct": f"{R[i] * 100:.1f}%",
                "status": status,
                "radius": int(3500 + 220 * math.sqrt(areas[i])),
                "color": node_color(S[i], I[i], R[i], breakthrough),
            })

        summary.append({
            "step": t,
            "Healthy_ha": float(np.sum(S * areas)),
            "Infected_ha": float(np.sum(I * areas)),
            "Recovered_ha": float(np.sum(R * areas)),
            "Infected_clusters": int(np.sum(I >= 0.01)),
            "Recovered_clusters": int(np.sum((I < 0.01) & (R >= 0.50))),
            "Healthy_clusters": int(np.sum((I < 0.01) & (R < 0.50))),
            "Cumulative_affected_ha": float(np.sum((I + R) * areas)),
        })

        if t == n_steps:
            break

        S_next, I_next, R_next = S.copy(), I.copy(), R.copy()
        global_pressure = float(np.mean(I)) * 4.0  # Well-mixed reference (like T5 mixed=TRUE)

        for i in range(n):
            if mode == "Well-Mixed Reference (T5)":
                k_eff = global_pressure * sev_w
            else:
                k_eff = 0.0
                for nbr, dist_km, is_barrier in adj[i]:
                    if I[nbr] <= 0.0:
                        continue
                    dist_factor = math.exp(-dist_decay * dist_km)
                    barrier_factor = (1.0 - barrier_pen) if is_barrier else 1.0
                    if mode == "Boolean Graph (Prof. Simplified)":
                        sev = 1.0
                    else:
                        sev = min(1.0, (I[nbr] / max(breakthrough, 0.01)) * sev_w) * I[nbr] * 2.5
                    k_eff += dist_factor * barrier_factor * sev

            p_nbr = ca_infection_prob(p_graph, k_eff) if k_eff > 0 else 0.0
            # Combine neighbor spread with rare long-range jumps (e.g. insect in a car)
            p_jump = 1.0 - (1.0 - p_nbr) * (1.0 - noise_prob)

            if mode == "Boolean Graph (Prof. Simplified)":
                if S[i] == 1.0 and rng.random() < p_jump:
                    S_next[i], I_next[i], R_next[i] = 0.0, 1.0, 0.0
                elif I[i] == 1.0:
                    q_size = float(np.clip(base_rec * math.sqrt(median_area / areas[i]), 0.02, 0.95))
                    if rng.random() < q_size:
                        S_next[i], I_next[i], R_next[i] = 0.0, 0.0, 1.0
            else:
                # New introduction into a clean cluster
                if I[i] < 0.001 and S[i] > 0.05 and rng.random() < p_jump:
                    intro = min(init_inf, S[i])
                    S_next[i] -= intro
                    I_next[i] += intro

                # Within-cluster SIR update
                if I_next[i] > 0.0:
                    beta_c = base_beta * vec_density * suitability[i]
                    size_scale = (median_area / areas[i]) ** 0.35
                    # Uprooting ramps up once infection passes the breakthrough threshold
                    gamma_c = base_rec * size_scale * (1.0 if I_next[i] >= breakthrough else 0.15)

                    s_new, i_new, r_new = sir_step(S_next[i], I_next[i], R_next[i], beta_c, gamma_c, dt=0.5)

                    # Extinction floor to avoid tiny ODE leftovers
                    if i_new < 0.005 and r_new > 0.25:
                        r_new = min(1.0, r_new + i_new)
                        i_new = 0.0
                    S_next[i], I_next[i], R_next[i] = s_new, i_new, r_new

        S, I, R = S_next, I_next, R_next

    return pd.DataFrame(history), pd.DataFrame(summary)