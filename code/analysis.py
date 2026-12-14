"""
ECO346 Data Visualization Techniques for Economists
Assignment 2, Fall 2026, Section B
Registration: FA24-BED-105
Language: Python
Focus country: Viet Nam (VNM)
Country set: VNM, FIN, IND, IDN, BHR and the common benchmark PAK

All data are read directly from the course repository (no local copies):
    https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/
Run from anywhere with:  python code/analysis.py
Figures are written to ../figures as SVG.
"""

import io
import os
import time

import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patheffects as pe
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from statsmodels.tsa.filters.hp_filter import hpfilter

BASE_URL = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.abspath(os.path.join(HERE, "..", "figures"))
PREVIEW_DIR = os.environ.get("ECO346_PREVIEW_DIR")
os.makedirs(FIG_DIR, exist_ok=True)
if PREVIEW_DIR:
    os.makedirs(PREVIEW_DIR, exist_ok=True)

FOCUS = "VNM"
SIX = ["VNM", "FIN", "IND", "IDN", "BHR", "PAK"]
NAME = {
    "VNM": "Viet Nam",
    "FIN": "Finland",
    "IND": "India",
    "IDN": "Indonesia",
    "BHR": "Bahrain",
    "PAK": "Pakistan",
}
COL = {
    "VNM": "#D55E00",
    "FIN": "#0072B2",
    "IND": "#009E73",
    "IDN": "#E69F00",
    "BHR": "#CC79A7",
    "PAK": "#56B4E9",
}
ACCENT = COL["VNM"]
DARK = "#333333"
GRID = "#E6E6E6"
GREY = "#C8C8C8"

IND8 = [
    "gdppc_ppp",
    "life_exp",
    "u5mr",
    "ter_gross",
    "internet",
    "lfp_female",
    "fertility",
    "urban",
]
SCORE_VARS = ["gdp", "life", "u5", "ter", "net", "flfp"]
SCORE_LABEL = {
    "gdp": "GDP pc\n(log)",
    "life": "Life\nexpectancy",
    "u5": "Under-5\nmortality",
    "ter": "Tertiary\nenrolment",
    "net": "Internet\nuse",
    "flfp": "Female\nLFP",
}
IND8_LABEL = {
    "gdppc_ppp": "GDP pc (log)",
    "life_exp": "Life expectancy",
    "u5mr": "Under-5 mortality",
    "ter_gross": "Tertiary enrolment",
    "internet": "Internet use",
    "lfp_female": "Female LFP",
    "fertility": "Fertility",
    "urban": "Urban share",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": "#1A1A1A",
        "axes.labelsize": 10.5,
        "axes.labelcolor": DARK,
        "axes.edgecolor": "#B0B0B0",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.dpi": 120,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": "#1A1A1A",
    }
)


def load_csv(name):
    url = BASE_URL + name
    last = None
    for _ in range(4):
        try:
            r = requests.get(url, timeout=240)
            r.raise_for_status()
            return pd.read_csv(io.StringIO(r.text))
        except Exception as exc:
            last = exc
            time.sleep(3)
    raise RuntimeError(f"Could not read {url}: {last}")


def minmax(x, lo, hi):
    return ((x - lo) / (hi - lo)).clip(0.0, 1.0)


def style_axes(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    ax.xaxis.grid(False)
    ax.yaxis.grid(False)
    if grid_axis == "y":
        ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    elif grid_axis == "x":
        ax.xaxis.grid(True, color=GRID, linewidth=0.7)
    elif grid_axis == "both":
        ax.xaxis.grid(True, color=GRID, linewidth=0.7)
        ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.tick_params(colors=DARK, labelsize=9.5, length=3, width=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#B0B0B0")
        ax.spines[side].set_linewidth(0.8)


def figure_title(fig, main, sub=None):
    fig.text(
        0.01,
        0.975,
        main,
        ha="left",
        va="top",
        fontsize=14,
        fontweight="bold",
        color="#1A1A1A",
    )
    if sub:
        fig.text(
            0.01,
            0.933,
            sub,
            ha="left",
            va="top",
            fontsize=9.5,
            color="#666666",
        )


def source_note(fig, text):
    fig.text(
        0.01,
        -0.015,
        text,
        ha="left",
        va="top",
        fontsize=7.6,
        color="#666666",
    )


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, format="svg", bbox_inches="tight", facecolor="white")
    if PREVIEW_DIR:
        fig.savefig(
            os.path.join(PREVIEW_DIR, name.replace(".svg", ".png")),
            dpi=150,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    print("wrote", path)


wdi = load_csv("wdi_multi.csv")
countries = load_csv("countries.csv")
mpd = load_csv("mpd2023.csv")


def build_cross_section(wdi, indicators):
    win = wdi[(wdi["year"] >= 2019) & (wdi["year"] <= 2024)].sort_values(
        ["iso3", "year"]
    )
    recs = {}
    for iso, grp in win.groupby("iso3"):
        rec = {}
        for col in indicators:
            pair = grp[["year", col]].dropna()
            rec[col] = float(pair.iloc[-1][col]) if len(pair) else np.nan
        recs[iso] = rec
    out = pd.DataFrame.from_dict(recs, orient="index")
    out.index.name = "iso3"
    return out.dropna()


cs = build_cross_section(wdi, IND8)
assert len(cs) == 137, len(cs)
cs = cs.join(countries.set_index("iso3")["country"])
print("cross-section countries:", len(cs))

sc = pd.DataFrame(index=cs.index)
sc["gdp"] = minmax(np.log(cs["gdppc_ppp"]), np.log(100), np.log(75000))
sc["life"] = minmax(cs["life_exp"], 20, 85)
sc["u5"] = minmax(cs["u5mr"], 200, 0)
sc["ter"] = minmax(cs["ter_gross"], 0, 100)
sc["net"] = minmax(cs["internet"], 0, 100)
sc["flfp"] = minmax(cs["lfp_female"], 0, 100)

five = ["gdp", "life", "u5", "ter", "net"]
cs["I1"] = sc[five].mean(axis=1)
with np.errstate(divide="ignore"):
    cs["I2"] = np.exp(np.log(sc[five]).mean(axis=1))
cs.loc[(sc[five] <= 0).any(axis=1), "I2"] = 0.0
cs["I3"] = sc[five + ["flfp"]].mean(axis=1)
for idx in ["I1", "I2", "I3"]:
    cs[idx + "_rank"] = cs[idx].rank(ascending=False, method="min").astype(int)

print(
    "\nFocus ranks (I1, I2, I3):",
    cs.loc[FOCUS, ["I1_rank", "I2_rank", "I3_rank"]].tolist(),
)
print("\nSix-country ranks:")
print(cs.loc[SIX, ["I1_rank", "I2_rank", "I3_rank"]].to_string())

rank_shift_formula = (cs["I1_rank"] - cs["I2_rank"]).abs().mean()
rank_shift_indicators = (cs["I1_rank"] - cs["I3_rank"]).abs().mean()
print(
    "mean |rank change| I1->I2 = %.2f ; I1->I3 = %.2f"
    % (rank_shift_formula, rank_shift_indicators)
)

corr_input = cs[IND8].copy()
corr_input["gdppc_ppp"] = np.log(corr_input["gdppc_ppp"])
rho, _ = spearmanr(corr_input[IND8])
rho = pd.DataFrame(rho, index=IND8, columns=IND8)
mean_abs = (rho.abs().sum(axis=1) - 1) / (len(IND8) - 1)
print("\nMean absolute Spearman correlation with the other indicators:")
print(mean_abs.sort_values().round(3).to_string())
least = mean_abs.idxmin()
print("least correlated:", least)


def figure1():
    fig, ax = plt.subplots(figsize=(9.6, 6.0))
    xs = [0, 1, 2]
    xt = [
        "I1\nmean of 5 scores",
        "I2\ngeometric mean of 5",
        "I3\nmean of 6 scores",
    ]
    for t in [1, 25, 50, 75, 100, 125]:
        ax.axhline(t, color=GRID, lw=0.8, zorder=0)

    focus_halo = [
        pe.Stroke(linewidth=6.8, foreground="white", alpha=0.95),
        pe.Normal(),
    ]
    for c in SIX:
        rk = cs.loc[c, ["I1_rank", "I2_rank", "I3_rank"]].astype(float).tolist()
        focus = c == FOCUS
        ax.plot(
            xs,
            rk,
            "-o",
            color=COL[c],
            lw=3.6 if focus else 1.9,
            ms=9 if focus else 6.5,
            zorder=5 if focus else 3,
            solid_capstyle="round",
            path_effects=focus_halo if focus else None,
        )
        ax.annotate(
            f"{NAME[c]}  {int(rk[2])}",
            xy=(2, rk[2]),
            xytext=(2.07, rk[2]),
            va="center",
            ha="left",
            fontsize=10.5 if focus else 9.5,
            fontweight="bold" if focus else "normal",
            color=COL[c],
            annotation_clip=False,
        )

    ax.set_xlim(-0.12, 2.78)
    ax.set_ylim(138, -4)
    ax.set_xticks(xs)
    ax.set_xticklabels(xt, linespacing=1.3)
    ax.set_yticks([1, 25, 50, 75, 100, 125])
    ax.set_ylabel("World rank (1 = highest)")
    style_axes(ax, "y")
    ax.tick_params(axis="x", length=0)
    figure_title(
        fig,
        "Figure 1. World ranks of the six countries under three indices",
        "137 countries - latest available value 2019-2024 - rank 1 = highest",
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.14)
    source_note(
        fig,
        "Source: wdi_multi.csv. I1 and I2 average GDP pc (log), life expectancy, under-5 mortality, tertiary enrolment and internet use; I3 adds female labour-force participation.",
    )
    save(fig, "fig1_ranks_slopegraph.svg")


def figure2a():
    dist = squareform(1.0 - rho.values, checks=False)
    order = [IND8[i] for i in leaves_list(linkage(dist, method="average"))]
    order = list(reversed(order))
    mat = rho.loc[order, order]
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    im = ax.imshow(mat.values, cmap="RdBu_r", norm=norm, aspect="equal")
    n = len(order)
    for i in range(n):
        for j in range(n):
            v = mat.iloc[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=9.0,
                color="white" if abs(v) > 0.52 else "#1A1A1A",
            )
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(
        [IND8_LABEL[v] for v in order],
        rotation=35,
        ha="right",
        rotation_mode="anchor",
        fontsize=9.5,
    )
    ax.set_yticklabels([IND8_LABEL[v] for v in order], fontsize=9.5)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    cb = fig.colorbar(
        im, ax=ax, fraction=0.046, pad=0.03, ticks=[-1, -0.5, 0, 0.5, 1]
    )
    cb.set_label("Spearman rank correlation", fontsize=10)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9, colors=DARK)
    figure_title(
        fig,
        "Figure 2a. How the eight indicators move together",
        "Spearman rank correlations - 137 countries - GDP per capita in logs - clustered order",
    )
    fig.subplots_adjust(left=0.20, right=0.97, top=0.86, bottom=0.20)
    source_note(
        fig,
        "Rows and columns follow average-linkage clustering on 1 - ? so that co-moving indicators are adjacent. Source: wdi_multi.csv.",
    )
    save(fig, "fig2a_correlation_heatmap.svg")


def figure2b():
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), sharey=True)
    x = np.arange(len(SCORE_VARS))
    world = sc[SCORE_VARS].mean(axis=0).values
    for ax, c in zip(axes.ravel(), SIX):
        ax.plot(
            x,
            world,
            color="#8A8A8A",
            lw=2.0,
            ls="--",
            marker="o",
            ms=4.5,
            zorder=2,
        )
        vals = sc.loc[c, SCORE_VARS].values
        ax.plot(
            x,
            vals,
            color=COL[c],
            lw=3.0,
            marker="o",
            ms=7.0,
            zorder=3,
        )
        ax.fill_between(x, vals, world, color=COL[c], alpha=0.12, zorder=1)
        ax.set_title(
            NAME[c] + (" (focus)" if c == FOCUS else ""),
            color=COL[c],
            fontsize=11.5,
            fontweight="bold" if c == FOCUS else "semibold",
        )
        ax.set_xticks(x)
        ax.set_xticklabels([SCORE_LABEL[v] for v in SCORE_VARS], fontsize=8.5)
        ax.set_ylim(0, 1.03)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        style_axes(ax, "y")
        ax.tick_params(axis="x", length=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("Goalpost score (0-1)")
    mean_handle = Line2D(
        [0],
        [0],
        color="#8A8A8A",
        lw=2.0,
        ls="--",
        marker="o",
        ms=4.5,
        label="137-country mean",
    )
    fig.legend(
        handles=[mean_handle],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        fontsize=9,
    )
    figure_title(
        fig,
        "Figure 2b. Country profiles on the six goalpost scores",
        "Each panel: one country (solid) versus the 137-country mean (dashed)",
    )
    fig.subplots_adjust(
        left=0.07, right=0.985, top=0.85, bottom=0.17, hspace=0.55, wspace=0.12
    )
    source_note(
        fig,
        "Solid lines are countries (one panel each). Scores are (x - min)/(max - min), clipped to [0, 1]; under-5 mortality is reversed and GDP pc is in logs. Source: wdi_multi.csv.",
    )
    save(fig, "fig2b_country_profiles.svg")


def figure3(y):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    years = y.index
    focus_halo = [
        pe.Stroke(linewidth=5.5, foreground="white", alpha=0.9),
        pe.Normal(),
    ]

    ax = axes[0, 0]
    ax.plot(years, y.values, color=ACCENT, lw=2.4, path_effects=focus_halo)
    ax.set_title("(a) Level, linear axis", loc="left")
    ax.set_ylabel("GDP per capita, 2011 int'l $")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.annotate(
        f"{y.loc[1950]:,.0f}",
        xy=(1950, y.loc[1950]),
        xytext=(6, 6),
        textcoords="offset points",
        fontsize=8.5,
        color="#555555",
    )
    ax.annotate(
        f"{y.loc[2022]:,.0f}",
        xy=(2022, y.loc[2022]),
        xytext=(-6, 8),
        textcoords="offset points",
        ha="right",
        fontsize=8.5,
        color="#555555",
    )
    style_axes(ax, "y")

    ax = axes[0, 1]
    ax.plot(years, y.values, color=ACCENT, lw=2.4, path_effects=focus_halo)
    ax.set_yscale("log")
    ax.set_title("(b) Level, log axis", loc="left")
    ax.set_ylabel("GDP per capita (log scale)")
    ax.set_yticks([1000, 1500, 2000, 3000, 5000, 8000])
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.text(
        1951,
        7600,
        "equal vertical distance = equal proportional change",
        fontsize=8.0,
        color="#666666",
        va="top",
    )
    style_axes(ax, "y")

    base = 1990
    ax = axes[1, 0]
    idx = y / y.loc[base] * 100.0
    ax.plot(years, idx.values, color=ACCENT, lw=2.4, path_effects=focus_halo)
    ax.axhline(100, color="#777777", lw=1.0, ls=":")
    ax.set_title(f"(c) Index, {base} = 100", loc="left")
    ax.set_ylabel(f"Index ({base} = 100)")
    ax.annotate(
        f"{base} = 100",
        xy=(base, 100),
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=8.5,
        color="#555555",
    )
    style_axes(ax, "y")

    lny = np.log(y)
    ma = lny.rolling(5, center=True).mean()
    _, hp = hpfilter(lny, 100)
    ax = axes[1, 1]
    ax.axvspan(2020, 2022, color=ACCENT, alpha=0.07, zorder=0)
    ax.plot(years, lny.values, color="#9A9A9A", lw=1.2, label="ln GDP pc")
    ax.plot(ma.index, ma.values, color="#0072B2", lw=2.6, label="Centered 5-year MA")
    ax.plot(
        hp.index,
        hp.values,
        color=ACCENT,
        lw=2.0,
        ls="--",
        label="HP trend (lambda = 100)",
    )
    ax.set_title("(d) Log GDP pc with MA and HP trend", loc="left")
    ax.set_ylabel("ln GDP per capita")
    ax.legend(loc="upper left", fontsize=8.5)
    style_axes(ax, "y")

    for ax in axes.ravel():
        ax.set_xlim(1950, 2022)
        ax.set_xlabel("Year")
        ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
    figure_title(
        fig,
        "Figure 3. Viet Nam: four views of GDP per capita, 1950-2022",
        "Level, log level, index (1990 = 100), and trend-cycle decomposition",
    )
    fig.subplots_adjust(
        left=0.07, right=0.98, top=0.86, bottom=0.08, hspace=0.34, wspace=0.22
    )
    source_note(
        fig,
        "Source: Maddison Project Database 2023 (mpd2023.csv). GDP per capita in 2011 international dollars. The moving average is centered with a full five-year window; the HP filter uses lambda = 100.",
    )
    save(fig, "fig3_focus_four_views.svg")


def figure4a(piv, keep):
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    for c in keep:
        if c not in SIX:
            ax.plot(
                piv.index,
                piv[c],
                color=GREY,
                lw=0.45,
                alpha=0.45,
                zorder=1,
            )
    focus_halo = [
        pe.Stroke(linewidth=6.0, foreground="white", alpha=0.95),
        pe.Normal(),
    ]
    for c in SIX:
        ax.plot(
            piv.index,
            piv[c],
            color=COL[c],
            lw=3.4 if c == FOCUS else 2.1,
            zorder=5 if c == FOCUS else 3,
            solid_capstyle="round",
            path_effects=focus_halo if c == FOCUS else None,
        )
    ax.set_yscale("log")
    ax.set_yticks(
        [250, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 160000]
    )
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(1950, 2022)
    ax.set_xlabel("Year")
    ax.set_ylabel("GDP per capita, 2011 int'l $ (log scale)")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
    style_axes(ax, "y")

    end = piv.loc[2022, SIX].astype(float)
    order = end.sort_values().index.tolist()
    lmax = np.log10(end.max())
    gap = 0.125
    placed = []
    for c in order:
        ly = np.log10(end[c])
        if placed and ly - placed[-1][1] < gap:
            ly = placed[-1][1] + gap
        placed.append((c, ly))
    shift = max(0.0, placed[-1][1] - (lmax + 0.012))
    placed = [(c, ly - shift) for c, ly in placed]
    for c, ly in placed:
        yy = 10 ** ly
        ax.annotate(
            "",
            xy=(2024, yy),
            xytext=(2022, end[c]),
            arrowprops=dict(
                arrowstyle="-",
                color=COL[c],
                lw=0.9,
                shrinkA=0,
                shrinkB=0,
                alpha=0.8,
            ),
            annotation_clip=False,
        )
        ax.text(
            2024.05,
            yy,
            NAME[c],
            va="center",
            ha="left",
            fontsize=9.5 if c != FOCUS else 10.5,
            fontweight="bold" if c == FOCUS else "normal",
            color=COL[c],
            clip_on=False,
        )
    figure_title(
        fig,
        "Figure 4a. The world's income trajectories, 1950-2022",
        "Log GDP per capita; the six countries are highlighted and labeled at 2022",
    )
    fig.subplots_adjust(left=0.08, right=0.84, top=0.86, bottom=0.11)
    source_note(
        fig,
        "Grey lines are the other 135 countries of the balanced 141-country panel. Source: mpd2023.csv.",
    )
    save(fig, "fig4a_world_trajectories.svg")


def figure4b(piv):
    fig, ax = plt.subplots(figsize=(9.8, 6.0))
    ax.axvspan(-10, 0, color="#D9D9D9", alpha=0.35, zorder=0)
    ax.axvline(0, color="#444444", ls=":", lw=1.2, zorder=1)
    ax.axhline(100, color="#444444", ls=":", lw=1.0, zorder=1)
    handles = []
    focus_halo = [
        pe.Stroke(linewidth=6.0, foreground="white", alpha=0.95),
        pe.Normal(),
    ]
    max_idx = 0.0
    for c in SIX:
        base = piv[c].loc[1950]
        dy = piv.index[piv[c].values >= 2.0 * base][0]
        idx = piv[c] / piv[c].loc[dy] * 100.0
        t = idx.index.to_numpy() - dy
        m = (t >= -10) & (t <= 25)
        max_idx = max(max_idx, float(idx.values[m].max()))
        ax.plot(
            t[m],
            idx.values[m],
            color=COL[c],
            lw=3.4 if c == FOCUS else 2.1,
            zorder=5 if c == FOCUS else 3,
            path_effects=focus_halo if c == FOCUS else None,
        )
        handles.append(
            Line2D(
                [0],
                [0],
                color=COL[c],
                lw=3.4 if c == FOCUS else 2.1,
                label=f"{NAME[c]} ({dy})",
            )
        )
    ax.set_yscale("log")
    ax.set_ylim(50, 400)
    ax.set_yticks([50, 60, 80, 100, 150, 200, 300, 400])
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(-10, 25)
    ax.set_xticks([-10, -5, 0, 5, 10, 15, 20, 25])
    ax.set_xlabel("Years from the doubling year (t = 0)")
    ax.set_ylabel("Index (doubling year = 100, log scale)")
    style_axes(ax, "y")
    ax.legend(
        handles=handles,
        loc="upper left",
        title="Country (doubling year)",
        title_fontsize=9,
        fontsize=9,
    )
    ax.text(
        0.6,
        372,
        "t = 0: doubling year",
        fontsize=8.5,
        color="#555555",
        style="italic",
    )
    figure_title(
        fig,
        "Figure 4b. Event time: growth around the doubling year",
        "Index = 100 at each country's doubling year; shaded area is before t = 0",
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.86, bottom=0.12)
    source_note(
        fig,
        "The doubling year is the first year in which GDP per capita reaches at least twice its 1950 value. Source: mpd2023.csv.",
    )
    print("figure 4b maximum index in window:", round(max_idx, 1))
    save(fig, "fig4b_event_time.svg")


def figure4c(piv, keep):
    lg = np.log(piv)
    sd6 = lg[SIX].std(axis=1)
    sd141 = lg[keep].std(axis=1)
    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    ax.plot(
        sd141.index,
        sd141.values,
        color="#4D4D4D",
        lw=2.0,
        label="All 141 countries",
    )
    ax.plot(sd6.index, sd6.values, color=ACCENT, lw=3.0, label="Our six countries")
    ax.scatter(
        [1950, 2022], [sd6.loc[1950], sd6.loc[2022]], color=ACCENT, s=34, zorder=5
    )
    ax.scatter(
        [1950, 2022],
        [sd141.loc[1950], sd141.loc[2022]],
        color="#4D4D4D",
        s=30,
        zorder=5,
    )
    for yr in [1950, 2022]:
        ha = "left" if yr == 1950 else "right"
        dx = 5 if yr == 1950 else -5
        ax.annotate(
            f"{sd6.loc[yr]:.2f}",
            xy=(yr, sd6.loc[yr]),
            xytext=(dx, 9),
            textcoords="offset points",
            ha=ha,
            fontsize=8.6,
            color=ACCENT,
            fontweight="bold",
        )
        ax.annotate(
            f"{sd141.loc[yr]:.2f}",
            xy=(yr, sd141.loc[yr]),
            xytext=(dx, -15),
            textcoords="offset points",
            ha=ha,
            fontsize=8.6,
            color="#4D4D4D",
            fontweight="bold",
        )
    ax.set_xlim(1950, 2022)
    ax.set_ylim(0.75, 1.32)
    ax.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
    ax.set_xlabel("Year")
    ax.set_ylabel("SD of log GDP per capita")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
    style_axes(ax, "y")
    ax.legend(loc="upper left", fontsize=9)
    figure_title(
        fig,
        "Figure 4c. Sigma convergence: dispersion of log GDP per capita",
        "Sample SD (n - 1); six countries 0.80 -> 0.86, world 0.94 -> 1.27",
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.86, bottom=0.12)
    source_note(
        fig,
        "Source: mpd2023.csv. A fall in the SD indicates sigma-convergence; a rise indicates divergence.",
    )
    save(fig, "fig4c_sigma_convergence.svg")


mpd = mpd[mpd["year"].notna()].copy()
mpd["year"] = mpd["year"].astype(int)
panel = mpd[(mpd["year"] >= 1950) & (mpd["year"] <= 2022)]
counts = panel.groupby("countrycode")["gdppc"].apply(lambda s: s.notna().sum())
keep = sorted(
    c for c in counts[counts == 73].index if c not in {"RUS", "SUN", "CSK", "YUG"}
)
panel = panel[panel["countrycode"].isin(keep)].sort_values(["countrycode", "year"])
piv = panel.pivot(index="year", columns="countrycode", values="gdppc").sort_index()
assert piv.shape[1] == 141, piv.shape
assert all(c in piv.columns for c in SIX)
print(
    "\npanel countries:",
    piv.shape[1],
    "years:",
    piv.index.min(),
    "-",
    piv.index.max(),
)

y_focus = piv[FOCUS].astype(float)
growth = 100.0 * (np.log(y_focus.loc[2022]) - np.log(y_focus.loc[1950])) / 72.0
print("focus base year 1990; average annual growth 1950-2022 = %.2f%%" % growth)

doubling = {}
for c in SIX:
    base = piv[c].loc[1950]
    hit = piv.index[piv[c].values >= 2.0 * base]
    doubling[c] = int(hit[0]) if len(hit) else None
print("doubling years:", doubling)

lg = np.log(piv)
sd6 = lg[SIX].std(axis=1)
sd141 = lg[keep].std(axis=1)
print(
    "SD log GDP pc, six: 1950 = %.2f, 2022 = %.2f"
    % (sd6.loc[1950], sd6.loc[2022])
)
print(
    "SD log GDP pc, 141: 1950 = %.2f, 2022 = %.2f"
    % (sd141.loc[1950], sd141.loc[2022])
)

figure1()
figure2a()
figure2b()
figure3(y_focus)
figure4a(piv, keep)
figure4b(piv)
figure4c(piv, keep)

print("\nScores for the six countries:")
print(sc.loc[SIX, SCORE_VARS].round(2).to_string())
print("\nDone.")
