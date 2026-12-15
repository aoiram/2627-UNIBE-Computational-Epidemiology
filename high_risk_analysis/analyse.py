"""Analysis of results.csv: Wilson CIs, Kaplan-Meier, rank correlation, logit model, network measures, plots.
Usage: python analyse.py [results.csv] [output-subfolder/]
Paths are relative to the script folder (HERE); works in the repo layout (high_risk_analysis/ next to src/) and in a flat folder."""
import math
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
_SRC = HERE.parent / "src"          # repo layout: high_risk_analysis/ next to src/
if (_SRC / "model.py").exists():
    sys.path.insert(0, str(_SRC))   # otherwise: model.py/data.py are in the same folder
import numpy as np, pandas as pd, networkx as nx
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load_swiss_vineyards, calibrate_params_from_data
from model import build_vineyard_graph

src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results.csv"
if not src.is_absolute() and not src.exists():
    src = HERE / src
OUT = HERE / (sys.argv[2] if len(sys.argv) > 2 else "")
OUT.mkdir(parents=True, exist_ok=True)
def out(name):
    return OUT / name
N_STEPS = 40
d = pd.read_csv(src)
df = load_swiss_vineyards()
params, _ = calibrate_params_from_data(df)
if "max_km" in d:  # use the same edge threshold as the simulation
    params["max_connection_km"] = float(d.max_km.iloc[0])
edges = build_vineyard_graph(df, params["max_connection_km"])
print(f"Graph: max_connection_km = {params['max_connection_km']:g}, {len(edges)} edges")
short = {r.id: r.name.split(" (")[0] for r in df.itertuples()}
d["region"] = d.region_id.map(short)
STARTS = list(dict.fromkeys(d.start_name))
XLBL = [s.replace("Basel-Landschaft & ", "Basel-Land.\n& ").replace("Bündner ", "Bündner\n") for s in STARTS]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
COLS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
                     "axes.spines.right": False})

# ---------- 1. Infection probability with Wilson CI ----------
g = d.groupby(["region_id", "region", "start_name"]).agg(n=("infected", "size"), k=("infected", "sum"),
                                                          is_start=("is_start", "first")).reset_index()
lo, hi = proportion_confint(g.k, g.n, method="wilson")
g["p"], g["ci_lo"], g["ci_hi"] = g.k / g.n, lo, hi

# ---------- 2. Kaplan-Meier for arrival time (censored at step 40) ----------
def km(times, events):
    t_ev = np.sort(np.unique(times[events]))
    surv, s, out = [], 1.0, []
    for t in t_ev:
        at_risk = (times >= t).sum(); ev = ((times == t) & events).sum()
        s *= 1 - ev / at_risk; out.append((t, s))
    return out
def km_quantile(curve, q):  # smallest t with S(t) <= 1-q
    for t, s in curve:
        if s <= 1 - q + 1e-12: return t
    return np.nan
rows = []
for (rid, st), sub in d[~d.is_start].groupby(["region_id", "start_name"]):
    T = sub.first_step.fillna(N_STEPS).to_numpy(); E = sub.infected.to_numpy()
    c = km(T, E); obs = sub.first_step.dropna()
    rows.append(dict(region_id=rid, start_name=st,
                     km_q25=km_quantile(c, .25), km_median=km_quantile(c, .5), km_q75=km_quantile(c, .75),
                     obs_median=obs.median(), obs_q25=obs.quantile(.25), obs_q75=obs.quantile(.75)))
km_tab = pd.DataFrame(rows)
g = g.merge(km_tab, on=["region_id", "start_name"], how="left")
if "final_affected" not in d:  # older results.csv without final_I
    d["final_affected"] = d.final_R
g = g.merge(d.groupby(["region_id", "start_name"]).agg(mean_maxI=("max_I", "mean"), mean_finalR=("final_R", "mean"),
                                                        mean_affected=("final_affected", "mean")).reset_index(),
            on=["region_id", "start_name"])
g.to_csv(out("region_start_stats.csv"), index=False)

# ---------- 3. Rank correlation between start locations ----------
P = g.pivot(index="region", columns="start_name", values="p")[STARTS]
start_regions = set(d.loc[d.is_start, "region"])
Pn = P.drop(index=list(start_regions))  # drop start regions (otherwise trivially p=1)
rho = pd.DataFrame(index=STARTS, columns=STARTS, dtype=float)
for a in STARTS:
    for b in STARTS:
        rho.loc[a, b] = stats.spearmanr(Pn[a], Pn[b]).statistic
rho.round(3).to_csv(out("spearman_start_locations.csv"))

# ---------- 4. Logistic model ----------
m = d[~d.is_start].copy()
m["infected"] = m.infected.astype(int)
m["region"] = m.region.str.replace(r"[^A-Za-z]", "_", regex=True)
ref_r = m.groupby("region").infected.mean().idxmin()
lr = ddf = float("nan")
try:
    fit = smf.logit(f"infected ~ C(region, Treatment('{ref_r}')) + C(start_name, Treatment('Bündner Herrschaft'))", m).fit(disp=0)
    # Interaction model region x start = saturated cell-means model (start cells are missing, so computed directly)
    cell = m.groupby(["region", "start_name"]).infected.agg(["sum", "size"])
    pc = (cell["sum"] / cell["size"]).clip(1e-12, 1 - 1e-12)
    llf_int = float((cell["sum"] * np.log(pc) + (cell["size"] - cell["sum"]) * np.log(1 - pc)).sum())
    k_int = len(cell)
    lr = 2 * (llf_int - fit.llf); ddf = (k_int - 1) - fit.df_model
    with open(out("logit.txt"), "w") as f:
        f.write(str(fit.summary()) + "\n\nOdds ratios (95% CI):\n")
        f.write(np.exp(pd.concat([fit.params, fit.conf_int()], axis=1).set_axis(["OR", "lo", "hi"], axis=1)).round(3).to_string())
        f.write(f"\n\nLR test interaction region x start: chi2={lr:.1f}, df={ddf:.0f}, p={stats.chi2.sf(lr, ddf):.2e}\n"
                f"AIC additive={fit.aic:.1f}, AIC with interaction={2 * k_int - 2 * llf_int:.1f}\n")
except Exception as ex:  # e.g. perfect separation when whole cells are 0 or 1
    with open(out("logit.txt"), "w") as f:
        f.write(f"Logit not estimable: {type(ex).__name__}: {ex}\n(typical for perfect separation, e.g. without random_noise_prob)\n")

# ---------- 5. Network measures ----------
G = nx.Graph(); G.add_nodes_from(df.id)
for e in edges.itertuples():
    w = math.exp(-params["distance_decay"] * e.distance_km) * ((1 - params["alpine_barrier_penalty"]) if e.crosses_barrier else 1)
    G.add_edge(e.src, e.dst, w=w, dist=e.distance_km)
net = pd.DataFrame({"region_id": df.id, "region": df.id.map(short),
                    "degree": [G.degree(i) for i in df.id],
                    "w_degree": [G.degree(i, weight="w") for i in df.id],
                    "betweenness": pd.Series(nx.betweenness_centrality(G)).reindex(df.id).values,
                    "closeness": pd.Series(nx.closeness_centrality(G)).reindex(df.id).values,
                    "component_size": [len(nx.node_connected_component(G, i)) for i in df.id],
                    "suitability": df.vector_suitability, "area_ha": df.area_ha})
# Risk per region = mean infection probability over the start locations where it is not the start itself
risk = g[~g.is_start].groupby("region_id").p.mean().rename("mean_p")
net = net.merge(risk, on="region_id")
net.to_csv(out("network_vs_risk.csv"), index=False)
corr = pd.DataFrame([(c, *stats.spearmanr(net[c], net.mean_p)) for c in
                     ["degree", "w_degree", "betweenness", "closeness", "component_size", "suitability", "area_ha"]],
                    columns=["measure", "spearman_rho", "p_value"])
corr.round(4).to_csv(out("network_correlation.csv"), index=False)

# ---------- Plots ----------
order = net.sort_values("mean_p", ascending=False).region.tolist()
H = P.loc[order]
fig, ax = plt.subplots(figsize=(6.4, 7.2))
im = ax.imshow(H.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#84b9f3", "#257de0", "#0e3d7e"]), vmin=0, vmax=1, aspect="auto")
for i, r in enumerate(order):
    for j, s in enumerate(STARTS):
        v = H.iloc[i, j]; is_s = r in start_regions and d[(d.region == r) & (d.start_name == s)].is_start.iloc[0]
        ax.text(j, i, "Start" if is_s else f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="#ffffff" if v > 0.6 else INK)
ax.set_xticks(range(len(STARTS)), XLBL, fontsize=8)
ax.set_yticks(range(len(order)), order); ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_xlabel("Start location of first outbreak")
cb = fig.colorbar(im, ax=ax, shrink=0.6); cb.set_label("P(region infected, I ≥ 0.01) within 40 steps")
ax.set_title("Infection probability per region × start location\n(500 runs per start location; sorted by mean)", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig(out("heatmap_infection_probability.png"), dpi=160); plt.close(fig)

# Heatmap 2: how severely affected? Mean over all 500 runs (non-infected runs count as 0)
BLUES = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#84b9f3", "#257de0", "#0e3d7e"])
fig, axes = plt.subplots(1, 2, figsize=(10.5, 7.2), sharey=True)
for ax, col, title in zip(axes, ["mean_affected", "mean_maxI"],
                          ["Affected share at the end (I + R, step 40)", "Peak infected share (max I)"]):
    M = g.pivot(index="region", columns="start_name", values=col).loc[order, STARTS]
    vmax = max(0.05, float(np.ceil(M.values.max() * 20) / 20))
    im = ax.imshow(M.values, cmap=BLUES, vmin=0, vmax=vmax, aspect="auto")
    for i, r in enumerate(order):
        for j, s in enumerate(STARTS):
            v = M.iloc[i, j]; is_s = bool(g[(g.region == r) & (g.start_name == s)].is_start.iloc[0])
            ax.text(j, i, f"{v:.2f}" + ("*" if is_s else ""), ha="center", va="center", fontsize=8,
                    color="#ffffff" if v > 0.6 * vmax else INK, fontweight="bold" if is_s else "normal")
    ax.set_xticks(range(len(STARTS)), XLBL, fontsize=8)
    ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(title, fontsize=9, loc="left"); ax.set_xlabel("Start location of first outbreak")
    cb = fig.colorbar(im, ax=ax, shrink=0.55); cb.set_label("Mean over 500 runs (share of vineyard area)")
axes[0].set_yticks(range(len(order)), order)
fig.suptitle("How severely are the regions affected?  (* = start region; same order as infection heatmap)", fontsize=10, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(out("heatmap_severity.png"), dpi=160); plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(13, 6.5), sharey=True)
for ax, s, c in zip(axes, STARTS, COLS):
    sub = d[(d.start_name == s) & (~d.is_start) & d.infected]
    data = [sub[sub.region == r].first_step.values for r in order]
    bp = ax.boxplot(data, vert=False, widths=0.6, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    for b in bp["boxes"]: b.set(facecolor=c, alpha=0.75, edgecolor="#ffffff", lw=1)
    ax.set_title(s, fontsize=9, loc="left"); ax.set_xlim(0, 40); ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("First infection step (infected runs only)")
axes[0].set_yticks(range(1, len(order) + 1), order); axes[0].invert_yaxis()
fig.suptitle("Arrival time per region and start location (box = IQR, line = median; non-infected runs are censored and omitted here)", fontsize=10, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(out("boxplot_arrival_time.png"), dpi=160); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, c, lab in zip(axes, ["w_degree", "betweenness", "component_size"], ["Weighted degree", "Betweenness", "Size of network component"]):
    ax.scatter(net[c], net.mean_p, s=40, color=COLS[0], edgecolor="#ffffff", lw=1.5, zorder=3)
    for r in net.itertuples():
        top_c = getattr(r, c) == net[c].max() and c == "betweenness"   # mark the main bridge node
        if r.mean_p < 0.4 or r.mean_p == net.mean_p.max() or top_c:
            dy = -10 if r.region.startswith("Bündner") else 3
            ax.annotate(r.region, (getattr(r, c), r.mean_p), fontsize=7, color=INK2, xytext=(5, dy), textcoords="offset points")
    rr = corr.set_index("measure").loc[c]
    ax.set_title(f"{lab}  (Spearman ρ = {rr.spearman_rho:.2f})", fontsize=9, loc="left")
    ax.set_xlabel(lab); ax.grid(color=GRID, lw=0.6); ax.set_ylim(0, 1)
axes[0].set_ylabel("Mean P(infected) across start locations")
fig.tight_layout(); fig.savefig(out("network_vs_risk.png"), dpi=160); plt.close(fig)

print("Spearman between start locations:\n", rho.round(2))
print(corr.round(3)); print(f"LR interaction chi2={lr:.1f} df={ddf}")
print(net.sort_values("mean_p", ascending=False)[["region", "degree", "betweenness", "component_size", "mean_p"]].round(3).to_string())
