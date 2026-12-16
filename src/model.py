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


def _pick_infection_source(rng, mode, dst_idx, I, nbr_contribs, k_eff, p_graph, noise_prob):
    """Sample which other cluster (or long-range noise) caused a migration using competing hazards."""
    log_p = -math.log(max(1.0 - p_graph, 1e-9))
    h_noise = -math.log(max(1.0 - noise_prob, 1e-9))

    other_infected = np.where((I > 0.0) & (np.arange(len(I)) != dst_idx))[0]
    sources = []
    weights = []

    if mode == "Well-Mixed Reference (T5)":
        total_i = float(np.sum(I[other_infected]))
        h_nbr_total = k_eff * log_p
        if total_i > 0.0 and h_nbr_total > 0.0:
            for j in other_infected:
                sources.append((int(j), False))
                weights.append(h_nbr_total * float(I[j]) / total_i)
    else:
        for nbr, contrib in nbr_contribs:
            if contrib > 0.0 and nbr != dst_idx:
                sources.append((int(nbr), False))
                weights.append(contrib * log_p)

    if h_noise > 0.0:
        sources.append((-1, True))
        weights.append(h_noise)

    total_w = sum(weights)
    if total_w <= 0.0:
        return -1, True

    r = rng.random() * total_w
    acc = 0.0
    chosen_src, is_noise = sources[-1]
    for (src, noise_flag), w in zip(sources, weights):
        acc += w
        if r <= acc:
            chosen_src, is_noise = src, noise_flag
            break

    # Attribute long-range noise jumps to another active infected cluster when available
    if is_noise and len(other_infected) > 0:
        probs = I[other_infected] / np.sum(I[other_infected])
        chosen_src = int(rng.choice(other_infected, p=probs))

    return chosen_src, is_noise


def precompute_player_data(df, edges_df, history_df, summary_df, ref_summary_df, events, params, mode, seed_ids):
    """Precompute all simulation frames, flow events, and graph metadata into one compact dict."""
    median_area = float(df["area_ha"].median())
    plants_per_ha = int(params["plants_per_ha"])
    base_beta = float(params["base_beta"])
    vec_density = float(params["vector_density"])
    base_rec = float(params["cluster_recovery_rate"])

    id_to_idx = {int(cid): idx for idx, cid in enumerate(df["id"])}
    nodes = []
    for r in df.itertuples(index=False):
        area = float(r.area_ha)
        suit = float(r.vector_suitability)
        beta_c = base_beta * vec_density * suit
        gamma_c = base_rec * (median_area / area) ** 0.35
        r0_c = beta_c / max(gamma_c, 1e-6)
        nodes.append({
            "id": int(r.id),
            "name": str(r.name),
            "canton": str(r.canton),
            "lat": float(r.lat),
            "lon": float(r.lon),
            "area_ha": area,
            "n_plants": int(area * plants_per_ha),
            "suitability": round(suit, 2),
            "local_r0": round(r0_c, 2),
            "radius": int(3000 + 160 * math.sqrt(area)),
        })

    edges = []
    if not edges_df.empty:
        for e in edges_df.itertuples(index=False):
            edges.append({
                "src_idx": id_to_idx[int(e.src)],
                "dst_idx": id_to_idx[int(e.dst)],
                "lon1": float(e.lon1),
                "lat1": float(e.lat1),
                "lon2": float(e.lon2),
                "lat2": float(e.lat2),
                "distance_km": float(e.distance_km),
                "crosses_barrier": bool(e.crosses_barrier),
                "edge_color": list(e.edge_color),
                "edge_width": float(e.edge_width),
            })

    frames = []
    for step, grp in history_df.groupby("step", sort=True):
        s_idx = int(step)
        s_row = summary_df.iloc[s_idx]
        ref_row = ref_summary_df.iloc[s_idx]
        sir = [
            [round(float(r.S), 4), round(float(r.I), 4), round(float(r.R), 4)]
            for r in grp.itertuples(index=False)
        ]
        frames.append({
            "t": s_idx,
            "sir": sir,
            "h_ha": round(float(s_row["Healthy_ha"])),
            "i_ha": round(float(s_row["Infected_ha"])),
            "r_ha": round(float(s_row["Recovered_ha"])),
            "h_c": int(s_row["Healthy_clusters"]),
            "i_c": int(s_row["Infected_clusters"]),
            "r_c": int(s_row["Recovered_clusters"]),
            "cum_ha": round(float(s_row["Cumulative_affected_ha"])),
            "ref_cum_ha": round(float(ref_row["Cumulative_affected_ha"])),
        })

    seed_idxs = [id_to_idx[sid] for sid in seed_ids if sid in id_to_idx]
    default_sel = seed_idxs[0] if seed_idxs else 0
    return {
        "nodes": nodes,
        "edges": edges,
        "frames": frames,
        "events": events,
        "seed_idxs": seed_idxs,
        "breakthrough": float(params["breakthrough_threshold"]),
        "mode_name": mode,
        "n_edges": len(edges),
        "n_alps": int(edges_df["crosses_barrier"].sum()) if not edges_df.empty else 0,
        "default_selected": default_sel,
    }


def run_spatial_simulation(df, edges_df, params, seed_ids, mode="Two-Level (Cluster SIR + Graph)", n_steps=40, seed=42):
    rng = np.random.default_rng(seed)
    n = len(df)

    ids = df["id"].astype(int).tolist()
    areas = df["area_ha"].to_numpy(dtype=float)
    median_area = float(np.median(areas))
    suitability = df["vector_suitability"].to_numpy(dtype=float)
    id_to_idx = {cid: idx for idx, cid in enumerate(ids)}

    adj = {i: [] for i in range(n)}
    if not edges_df.empty:
        for e in edges_df.itertuples(index=False):
            u, v = id_to_idx[int(e.src)], id_to_idx[int(e.dst)]
            adj[u].append((v, float(e.distance_km), bool(e.crosses_barrier)))
            adj[v].append((u, float(e.distance_km), bool(e.crosses_barrier)))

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
    breakthrough = float(params["breakthrough_threshold"])
    base_rec = float(params["cluster_recovery_rate"])
    dist_decay = float(params["distance_decay"])
    barrier_pen = float(params["alpine_barrier_penalty"])
    p_graph = float(params["graph_transmission_p"])
    sev_w = float(params["severity_weight"])
    noise_prob = float(params["random_noise_prob"])

    history = []
    summary = []
    events = []

    for t in range(n_steps + 1):
        for i in range(n):
            history.append({
                "step": t,
                "id": ids[i],
                "S": float(S[i]),
                "I": float(I[i]),
                "R": float(R[i]),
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
            nbr_contribs = []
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
                    contrib = dist_factor * barrier_factor * sev
                    k_eff += contrib
                    nbr_contribs.append((nbr, contrib))

            p_nbr = ca_infection_prob(p_graph, k_eff) if k_eff > 0 else 0.0
            p_jump = 1.0 - (1.0 - p_nbr) * (1.0 - noise_prob)

            if mode == "Boolean Graph (Prof. Simplified)":
                if S[i] == 1.0 and rng.random() < p_jump:
                    src_idx, is_noise = _pick_infection_source(
                        rng, mode, i, I, nbr_contribs, k_eff, p_graph, noise_prob
                    )
                    events.append({
                        "step": t + 1, "src_idx": src_idx, "dst_idx": i,
                        "is_noise": is_noise, "is_reintro": False,
                    })
                    S_next[i], I_next[i], R_next[i] = 0.0, 1.0, 0.0
                elif I[i] == 1.0:
                    # Log ongoing migrations into already-infected clusters
                    if rng.random() < p_jump:
                        src_idx, is_noise = _pick_infection_source(
                            rng, mode, i, I, nbr_contribs, k_eff, p_graph, noise_prob
                        )
                        if src_idx >= 0:
                            events.append({
                                "step": t + 1, "src_idx": src_idx, "dst_idx": i,
                                "is_noise": is_noise, "is_reintro": True,
                            })
                    q_size = float(np.clip(base_rec * math.sqrt(median_area / areas[i]), 0.02, 0.95))
                    if rng.random() < q_size:
                        S_next[i], I_next[i], R_next[i] = 0.0, 0.0, 1.0
            else:
                # Allow migrations into both clean and already-infected clusters while susceptibles remain
                if S[i] > 0.05 and rng.random() < p_jump:
                    was_infected = bool(I[i] >= 0.001)
                    src_idx, is_noise = _pick_infection_source(
                        rng, mode, i, I, nbr_contribs, k_eff, p_graph, noise_prob
                    )
                    if (not was_infected) or (src_idx >= 0):
                        events.append({
                            "step": t + 1, "src_idx": src_idx, "dst_idx": i,
                            "is_noise": is_noise, "is_reintro": was_infected,
                        })
                        intro = min(init_inf * S[i], S_next[i])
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

    return pd.DataFrame(history), pd.DataFrame(summary), events