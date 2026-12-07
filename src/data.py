import math
import numpy as np
import pandas as pd



def load_swiss_vineyards():
    # Swiss wine regions: areas from BLW "Das Weinjahr 2025", FD/vector status from Agroscope/BLW
    rows = [
        # South of Alps
        (0, "Sottoceneri (Lugano/Mendrisio)", "TI", 45.870, 8.985, 650, "South_Alps", "FD Confirmed (2004)", 1.00, 2004),
        (1, "Sopraceneri (Bellinzona/Locarno)", "TI", 46.195, 9.015, 450, "South_Alps", "FD Confirmed (2004)", 0.95, 2004),
        (2, "Misox (Mesolcina)", "GR", 46.235, 9.135, 35, "South_Alps", "Vector Present", 0.85, 2010),

        # Valais
        (3, "Lower Valais (Martigny/Fully)", "VS", 46.135, 7.115, 1350, "Valais_Alps", "FD Confirmed (2020)", 0.90, 2020),
        (4, "Central Valais (Sion/Sierre)", "VS", 46.233, 7.360, 2350, "Valais_Alps", "FD Confirmed (2020)", 0.90, 2020),
        (5, "Upper Valais (Salgesch/Visp)", "VS", 46.310, 7.575, 880, "Valais_Alps", "Vector Present", 0.75, 2022),

        # Lake Geneva
        (6, "Chablais Vaudois (Aigle/Yvorne)", "VD", 46.318, 6.968, 600, "North_Alps", "FD Confirmed (2015)", 0.85, 2015),
        (7, "Lavaux", "VD", 46.495, 6.725, 830, "North_Alps", "FD Confirmed (2015)", 0.85, 2015),
        (8, "La Côte", "VD", 46.475, 6.385, 1980, "North_Alps", "FD Confirmed (2015)", 0.85, 2015),
        (9, "Genève (Mandement/Arve-Lac)", "GE", 46.215, 6.040, 1375, "North_Alps", "FD Confirmed (2021)", 0.90, 2021),
        (10, "Côtes de l'Orbe & Bonvillars", "VD", 46.775, 6.605, 380, "North_Alps", "Vector Present", 0.70, 2021),

        # Three-Lakes
        (11, "Neuchâtel", "NE", 46.995, 6.935, 600, "North_Alps", "Vector Detected (2025)", 0.65, 2025),
        (12, "Vully (Lac de Morat)", "FR", 46.955, 7.095, 150, "North_Alps", "Surveillance", 0.60, 0),
        (13, "Bielersee (Twann/Ligerz)", "BE", 47.095, 7.155, 250, "North_Alps", "Surveillance", 0.55, 0),

        # Northern & Eastern Switzerland
        (14, "Basel-Landschaft & Fricktal", "BL/AG", 47.495, 7.825, 505, "North_Alps", "Vector Detected (2025)", 0.60, 2025),
        (15, "Zürich (Weinland & Zürichsee)", "ZH", 47.550, 8.630, 600, "North_Alps", "Surveillance", 0.50, 0),
        (16, "Schaffhausen (Klettgau/Hallau)", "SH", 47.695, 8.460, 460, "North_Alps", "Surveillance", 0.50, 0),
        (17, "Thurgau & St. Gallen", "TG/SG", 47.560, 9.080, 465, "North_Alps", "Surveillance", 0.45, 0),
        (18, "Bündner Herrschaft (Maienfeld)", "GR", 47.008, 9.532, 425, "North_Alps", "Surveillance", 0.55, 0),
    ]

    cols = [
        "id", "name", "canton", "lat", "lon", "area_ha",
        "topo_zone", "fd_status", "vector_suitability", "first_year",
    ]
    return pd.DataFrame(rows, columns=cols)


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def crosses_alpine_barrier(a, b):
    z1, z2 = a["topo_zone"], b["topo_zone"]
    if z1 == z2:
        return False
    if "South_Alps" in (z1, z2):
        return True

    # St-Maurice corridor connects Lower Valais and Chablais without crossing high Alps
    pair = {a["name"], b["name"]}
    if pair == {"Lower Valais (Martigny/Fully)", "Chablais Vaudois (Aigle/Yvorne)"}:
        return False
    return True


def calibrate_params_from_data(df):
    """Estimate baseline slider parameters from the loaded vineyard table."""
    n = len(df)
    dists = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(n):
            if i != j:
                dists[i, j] = haversine_km(
                    df.iloc[i]["lat"], df.iloc[i]["lon"],
                    df.iloc[j]["lat"], df.iloc[j]["lon"],
                )

    # Connect up to the 80th percentile of 2nd-nearest-neighbor distances
    sorted_d = np.sort(dists, axis=1)
    k = min(1, n - 2) if n >= 2 else 0
    max_km = round(float(np.clip(np.percentile(sorted_d[:, k], 80), 30.0, 140.0)) / 5.0) * 5.0

    # Half-life of distance decay at max_km / 2
    decay = round(math.log(2.0) / max(max_km * 0.5, 10.0), 3)

    mean_suit = float(df["vector_suitability"].mean()) if "vector_suitability" in df else 0.7
    vec_density = round(mean_suit * 1.5, 2)

    fd_frac = float(df["fd_status"].astype(str).str.contains("FD Confirmed", case=False, na=False).mean())
    graph_p = round(float(np.clip(0.15 + 0.35 * fd_frac, 0.15, 0.60)), 2)

    params = {
        "vector_density": vec_density,
        "base_beta": 0.45,
        "plants_per_ha": 5000,
        "initial_infected_portion": 0.05,
        "breakthrough_threshold": 0.10,
        "cluster_recovery_rate": 0.18,
        "max_connection_km": max_km,
        "distance_decay": decay,
        "alpine_barrier_penalty": 0.85,
        "graph_transmission_p": graph_p,
        "severity_weight": 1.0,
        "random_noise_prob": 0.008,
    }

    notes = [
        f"Max edge distance = {max_km:.0f} km (80th percentile of 2nd-nearest neighbors)",
        f"Distance decay = {decay:.3f}/km (50% transmission at {max_km * 0.5:.0f} km)",
        f"Vector density = {vec_density:.2f} (from mean regional suitability {mean_suit:.2f})",
        f"Graph transmission p = {graph_p:.2f} (from {fd_frac:.0%} confirmed FD regions)",
        "Alpine barrier penalty = 85% (TI 2004 -> VD 2015 delay)",
    ]
    return params, notes