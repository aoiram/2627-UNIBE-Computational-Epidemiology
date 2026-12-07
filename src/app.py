import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from data import load_swiss_vineyards, calibrate_params_from_data
from model import build_vineyard_graph, run_spatial_simulation, gillespie_sir


st.set_page_config(page_title="Flavescence Dorée — Switzerland", layout="wide")
st.title("Flavescence dorée Spread in Swiss Vineyards")

if "vineyard_df" not in st.session_state:
    st.session_state["vineyard_df"] = load_swiss_vineyards()

df_vineyards = st.session_state["vineyard_df"]
cal_params, cal_notes = calibrate_params_from_data(df_vineyards)

for k, v in cal_params.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_to_data():
    new_p, _ = calibrate_params_from_data(st.session_state["vineyard_df"])
    for k, v in new_p.items():
        st.session_state[k] = v


# --- Sidebar parameters ---

with st.sidebar:
    st.header("Parameters")
    st.button("Adapt parameters to data", on_click=reset_to_data, use_container_width=True, type="primary")

    model_mode = st.selectbox(
        "Model mode",
        ["Two-Level (Cluster SIR + Graph)", "Boolean Graph (Prof. Simplified)", "Well-Mixed Reference (T5)"],
    )

    all_names = df_vineyards["name"].tolist()
    default_seed = ["Sottoceneri (Lugano/Mendrisio)"] if "Sottoceneri (Lugano/Mendrisio)" in all_names else [all_names[0]]
    seed_names = st.multiselect("Starting outbreaks (t = 0)", all_names, default=default_seed)
    seed_ids = df_vineyards[df_vineyards["name"].isin(seed_names)]["id"].tolist()

    n_steps = st.slider("Time steps", 10, 500, 40, 5)
    random_seed = st.number_input("Random seed", 0, 9999, 42, 1)

    st.subheader("Cluster")
    vector_density = st.slider("Carrier vector density", 0.10, 3.00, step=0.05, key="vector_density")
    base_beta = st.slider("Base transmission (beta)", 0.05, 1.50, step=0.05, key="base_beta")
    plants_per_ha = st.slider("Vines per hectare", 2000, 10000, step=500, key="plants_per_ha")
    initial_infected_portion = st.slider("Initial infected fraction (I0)", 0.01, 0.50, step=0.01, key="initial_infected_portion")
    breakthrough_threshold = st.slider("Breakthrough threshold", 0.02, 0.50, step=0.02, key="breakthrough_threshold")
    cluster_recovery_rate = st.slider("Recovery / uprooting rate (gamma)", 0.02, 0.80, step=0.02, key="cluster_recovery_rate")

    st.subheader("Graph")
    max_connection_km = st.slider("Max edge distance (km)", 20.0, 200.0, step=5.0, key="max_connection_km")
    distance_decay = st.slider("Distance penalty (/km)", 0.000, 0.080, step=0.002, format="%.3f", key="distance_decay")
    alpine_barrier_penalty = st.slider("Alpine barrier penalty", 0.00, 1.00, step=0.05, key="alpine_barrier_penalty")
    graph_transmission_p = st.slider("Edge transmission prob (p)", 0.02, 0.90, step=0.02, key="graph_transmission_p")
    severity_weight = st.slider("Severity scaling", 0.20, 3.00, step=0.10, key="severity_weight")
    random_noise_prob = st.slider("Long-range random jump", 0.000, 0.050, step=0.001, format="%.3f", key="random_noise_prob")

active_params = {
    "vector_density": vector_density,
    "base_beta": base_beta,
    "plants_per_ha": plants_per_ha,
    "initial_infected_portion": initial_infected_portion,
    "breakthrough_threshold": breakthrough_threshold,
    "cluster_recovery_rate": cluster_recovery_rate,
    "max_connection_km": max_connection_km,
    "distance_decay": distance_decay,
    "alpine_barrier_penalty": alpine_barrier_penalty,
    "graph_transmission_p": graph_transmission_p,
    "severity_weight": severity_weight,
    "random_noise_prob": random_noise_prob,
}

# --- Run simulation + well-mixed reference ---

edges_df = build_vineyard_graph(df_vineyards, max_connection_km)
history_df, summary_df = run_spatial_simulation(
    df_vineyards, edges_df, active_params, seed_ids, mode=model_mode, n_steps=n_steps, seed=int(random_seed)
)
_, ref_summary_df = run_spatial_simulation(
    df_vineyards, edges_df, active_params, seed_ids, mode="Well-Mixed Reference (T5)", n_steps=n_steps, seed=int(random_seed)
)

tab_sim, tab_data, tab_t2 = st.tabs(["Simulation Map", "Data & Calibration", "Cluster Stochasticity (T2)"])

# --- Tab 1: PyDeck map and SIR curves ---

with tab_sim:
    current_step = st.slider("Time step (t)", 0, n_steps, min(15, n_steps), 1)
    step_nodes = history_df[history_df["step"] == current_step]
    stats = summary_df[summary_df["step"] == current_step].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Healthy (Green)", f"{stats['Healthy_ha']:,.0f} ha", f"{int(stats['Healthy_clusters'])} clusters")
    c2.metric("Infected (Red)", f"{stats['Infected_ha']:,.0f} ha", f"{int(stats['Infected_clusters'])} clusters")
    c3.metric("Uprooted / Recovered (Blue)", f"{stats['Recovered_ha']:,.0f} ha", f"{int(stats['Recovered_clusters'])} clusters")
    c4.metric("Graph Edges", len(edges_df), f"{int(edges_df['crosses_barrier'].sum()) if not edges_df.empty else 0} cross Alps")

    show_edges = st.checkbox("Show edges (orange = crosses Alps)", value=True)

    layers = []
    if show_edges and not edges_df.empty and model_mode != "Well-Mixed Reference (T5)":
        layers.append(pdk.Layer(
                          "LineLayer",
                          data=edges_df,
                          get_source_position="[lon1, lat1]",
                          get_target_position="[lon2, lat2]",
                          get_color="edge_color",
                          get_width="edge_width",
                      ))

    layers.append(pdk.Layer(
                      "ScatterplotLayer",
                      data=step_nodes,
                      get_position="[lon, lat]",
                      get_fill_color="color",
                      get_radius="radius",
                      radius_min_pixels=7,
                      radius_max_pixels=36,
                      stroked=True,
                      get_line_color=[25, 25, 25, 180],
                      line_width_min_pixels=1,
                      pickable=True,
                  ))

    st.pydeck_chart(pdk.Deck(
                        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
                        initial_view_state=pdk.ViewState(latitude=46.80, longitude=8.00, zoom=7.1),
                        layers=layers,
                        tooltip={
                            "html": "<b>{name} ({canton})</b><br/>{area_ha} ha ({n_plants} vines)<br/>{status}<br/>S: {S_pct} | I: {I_pct} | R: {R_pct}",
                            "style": {"backgroundColor": "#1e293b", "color": "white", "fontSize": "12px"},
                        },
                    ))
    st.caption("Green = Healthy (S) | Red = Infected (I) | Blue = Uprooted/Recovered (R) | Circle size = vineyard area")

    col1, col2 = st.columns(2)
    with col1:
        fig1, ax1 = plt.subplots(figsize=(6, 3.5))
        ax1.plot(summary_df["step"], summary_df["Healthy_ha"], color="#22a046", lw=2, label="Healthy (S)")
        ax1.plot(summary_df["step"], summary_df["Infected_ha"], color="#dc2626", lw=2, label="Infected (I)")
        ax1.plot(summary_df["step"], summary_df["Recovered_ha"], color="#2563eb", lw=2, label="Recovered (R)")
        ax1.axvline(current_step, color="black", ls="--", alpha=0.4)
        ax1.set_xlabel("Time step")
        ax1.set_ylabel("Area (ha)")
        ax1.set_title("Vineyard compartments")
        ax1.legend(frameon=False, fontsize=9)
        ax1.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig1)
        plt.close(fig1)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(6, 3.5))
        ax2.plot(summary_df["step"], summary_df["Cumulative_affected_ha"], color="#dc2626", lw=2, label=model_mode)
        ax2.plot(ref_summary_df["step"], ref_summary_df["Cumulative_affected_ha"], color="#64748b", lw=2, ls="--", label="Well-mixed reference")
        ax2.axvline(current_step, color="black", ls=":", alpha=0.4)
        ax2.set_xlabel("Time step")
        ax2.set_ylabel("Cumulative affected (ha)")
        ax2.set_title("Spatial vs. well-mixed")
        ax2.legend(frameon=False, fontsize=9)
        ax2.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig2)
        plt.close(fig2)

# --- Tab 2: Empirical data and CSV upload ---

with tab_data:
    st.caption("Sources: BLW (Das Weinjahr 2025) & Agroscope/BLW Flavescence dorée surveillance.")

    c_up, c_dl = st.columns(2)
    with c_up:
        uploaded = st.file_uploader("Upload custom CSV", type=["csv"])
        if uploaded is not None:
            custom_df = pd.read_csv(uploaded)
            req = {"id", "name", "canton", "lat", "lon", "area_ha", "topo_zone", "fd_status", "vector_suitability"}
            if req.issubset(custom_df.columns):
                st.session_state["vineyard_df"] = custom_df
                st.success("Loaded CSV. Click 'Adapt parameters to data' in the sidebar.")
            else:
                st.error(f"Missing columns: {sorted(req - set(custom_df.columns))}")

    with c_dl:
        st.download_button(
            "Download Swiss dataset (CSV)",
            data=df_vineyards.to_csv(index=False).encode("utf-8"),
            file_name="swiss_vineyards_fd.csv",
            mime="text/csv",
        )

    raw_df = df_vineyards.copy()
    def raw_color(s):
        if "FD Confirmed" in s:
            return [220, 38, 38, 220]
        if "Vector" in s:
            return [245, 158, 11, 220]
        return [34, 160, 70, 210]

    raw_df["color"] = raw_df["fd_status"].astype(str).apply(raw_color)
    raw_df["radius"] = raw_df["area_ha"].apply(lambda a: int(3500 + 220 * np.sqrt(a)))

    st.pydeck_chart(pdk.Deck(
                        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
                        initial_view_state=pdk.ViewState(latitude=46.80, longitude=8.00, zoom=7.0),
                        layers=[pdk.Layer(
                                    "ScatterplotLayer",
                                    data=raw_df,
                                    get_position="[lon, lat]",
                                    get_fill_color="color",
                                    get_radius="radius",
                                    radius_min_pixels=7,
                                    radius_max_pixels=36,
                                    stroked=True,
                                    get_line_color=[30, 30, 30, 180],
                                    pickable=True,
                                )],
                        tooltip={"html": "<b>{name} ({canton})</b><br/>{area_ha} ha<br/>{fd_status}"},
                    ))
    st.caption("Red = FD confirmed | Orange = Vector present | Green = Surveillance")

    st.subheader("Calibration from data")
    for note in cal_notes:
        st.markdown(f"- {note}")

    st.dataframe(df_vineyards, use_container_width=True, hide_index=True)

# --- Tab 3: Within-cluster Gillespie takeoff (T2) ---

with tab_t2:
    chosen = st.selectbox("Cluster to inspect", all_names)
    row = df_vineyards[df_vineyards["name"] == chosen].iloc[0]

    beta_loc = base_beta * vector_density * float(row["vector_suitability"])
    gamma_loc = cluster_recovery_rate
    r0_loc = beta_loc / max(gamma_loc, 1e-6)
    p_takeoff = max(0.0, 1.0 - 1.0 / r0_loc) if r0_loc > 1.0 else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Local beta", f"{beta_loc:.2f}")
    m2.metric("Local R0", f"{r0_loc:.2f}")
    m3.metric("P(takeoff) = 1 - 1/R0", f"{p_takeoff * 100:.1f}%")

    fig_g, ax_g = plt.subplots(figsize=(8, 3.6))
    n_demo = 500
    takeoffs = 0
    for i in range(15):
        sim = gillespie_sir(N=n_demo, beta=beta_loc, gamma=gamma_loc, I0=1, tmax=30.0, seed=int(random_seed) + i)
        if sim["I"].max() >= 25:
            takeoffs += 1
        ax_g.step(sim["time"], sim["I"], color="#dc2626", alpha=0.55, lw=1.2)

    ax_g.set_title(f"{chosen} — 15 runs from I0=1 (N={n_demo}, {takeoffs}/15 took off)")
    ax_g.set_xlabel("Time")
    ax_g.set_ylabel("Infected vines")
    ax_g.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig_g)
    plt.close(fig_g)