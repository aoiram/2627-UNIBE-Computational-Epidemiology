# UNIBE - Computational Epidemiology

Modelling the spread of **Flavescence dorée** (FD) in Swiss vineyards.

FD is a quarantine grapevine disease caused by a phytoplasma and transmitted by the leafhopper
*Scaphoideus titanus*. It was confirmed in Ticino in 2004 and north of the Alps from 2015 on.
This project models its spread between the 19 Swiss wine regions with a two-level stochastic
model (within-region SIR clusters coupled by a distance-weighted graph with an Alpine barrier)
and ranks the regions by risk with a Monte Carlo study.

## Team members
Mario Amos
Andy Mucyo Nkunzimana

## Repository layout

| Folder | Content |
|---|---|
| `src/` | the model (`model.py`, `data.py`) and the interactive Streamlit app (`app.py`) — see `src/README.md` |
| `high_risk_analysis/` | Monte Carlo risk study: batch runs, statistics and plots — see `high_risk_analysis/README.md` |
| `report/` | the LaTeX report (`report.tex`, `chapters/`, `biblio.bib`, `figures/`) |

## Building the report

```bash
cd report
latexmk -pdf -shell-escape report.tex
```

`minted` needs `-shell-escape` and Pygments (`pip install pygments`). The figures in
`report/figures/` are produced by `high_risk_analysis/analyse.py`; see
`report/chapters/5_appendices.tex` for the exact commands.
