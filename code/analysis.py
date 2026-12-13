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
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from statsmodels.tsa.filters.hp_filter import hpfilter

BASE_URL = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.abspath(os.path.join(HERE, "..", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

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
    "VNM": "#d62728",
    "FIN": "#1f77b4",
    "IND": "#2ca02c",
    "IDN": "#ff7f0e",
    "BHR": "#9467bd",
    "PAK": "#8c564b",
}
ACCENT = COL["VNM"]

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
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "figure.dpi": 120,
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


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, format="svg", bbox_inches="tight", facecolor="white")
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

print("\nFocus ranks (I1, I2, I3):", cs.loc[FOCUS, ["I1_rank", "I2_rank", "I3_rank"]].tolist())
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
    fig, ax = plt.subplots(figsize=(9.2, 5.9))
    xs = [0, 1, 2]
    xt = ["I1\narithmetic mean\nof 5 scores", "I2\ngeometric mean\nof 5 scores", "I3\narithmetic mean\nof 6 scores"]
    ticks = [1, 25, 50, 75, 100, 125]
    for t in ticks:
        ax.axhline(t, color="#e6e6e6", lw=0.8, zorder=0)

    for c in SIX:
        rk = cs.loc[c, ["I1_rank", "I2_rank", "I3_rank"]].astype(float).tolist()
        focus = c == FOCUS
        ax.plot(
            xs,
            rk,
            "-o",
            color=COL[c],
            lw=3.4 if focus else 1.9,
            ms=9 if focus else 6,
            zorder=5 if focus else 3,
            solid_capstyle="round",
        )
        ax.annotate(
            f"{NAME[c]}  {int(rk[2])}",
            xy=(2, rk[2]),
            xytext=(2.06, rk[2]),
            va="center",
            ha="left",
            fontsize=10 if focus else 9.5,
            fontweight="bold" if focus else "normal",
            color=COL[c],
        )

    ax.set_xlim(-0.12, 2.72)
    ax.set_ylim(138, -4)
    ax.set_xticks(xs)
    ax.set_xticklabels(xt, linespacing=1.25)
    ax.set_yticks(ticks)
    ax.set_ylabel("World rank (1 = highest)")
    ax.grid(axis="x", visible=False)
    ax.set_title(
        "Figure 1. World rank of the six countries under three indices\n"
        "137 countries, latest available value 2019\u20132024",
        loc="left",
    )
    fig.text(
        0.01,
        -0.02,
        "Source: WDI extract wdi_multi.csv. I1/I2 use GDP pc (log), life expectancy, under-5 mortality, "
        "tertiary enrolment and internet use; I3 adds female labour-force participation.",
        fontsize=7.6,
        color="#555555",
    )
    save(fig, "fig1_ranks_slopegraph.svg")


def figure2a():
    dist = squareform(1.0 - rho.values, checks=False)
    order = [IND8[i] for i in leaves_list(linkage(dist, method="average"))]
    order = list(reversed(order))
    mat = rho.loc[order, order]
    fig, ax = plt.subplots(figsize=(8.0, 6.9))
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    im = ax.imshow(mat.values, cmap="RdBu_r", norm=norm)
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
                fontsize=8.6,
                color="white" if abs(v) > 0.55 else "#1a1a1a",
            )
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([IND8_LABEL[v] for v in order], rotation=38, ha="right")
    ax.set_yticklabels([IND8_LABEL[v] for v in order])
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    ax.set_title(
        "Figure 2a. Spearman rank correlations among eight indicators\n"
        "137 countries, GDP per capita in logs",
        loc="left",
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Spearman rank correlation")
    cb.outline.set_visible(False)
    fig.text(
        0.01,
        -0.01,
        "Rows and columns are ordered by average-linkage clustering on 1 - rho so that co-moving indicators are adjacent. "
        "Source: wdi_multi.csv.",
        fontsize=7.6,
        color="#555555",
    )
    save(fig, "fig2a_correlation_heatmap.svg")


def figure2b():
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.0), sharey=True)
    x = np.arange(len(SCORE_VARS))
    world = sc[SCORE_VARS].mean(axis=0).values
    for ax, c in zip(axes.ravel(), SIX):
        ax.plot(
            x,
            world,
            color="#9a9a9a",
            lw=2.0,
            ls="--",
            marker="o",
            ms=4.5,
            zorder=2,
            label="137-country mean",
        )
        vals = sc.loc[c, SCORE_VARS].values
        ax.plot(
            x,
            vals,
            color=COL[c],
            lw=2.8,
            marker="o",
            ms=7,
            zorder=3,
            label=NAME[c],
        )
        ax.fill_between(x, vals, world, color=COL[c], alpha=0.12, zorder=1)
        ax.set_title(
            NAME[c] + (" (focus)" if c == FOCUS else ""),
            color=COL[c] if c != FOCUS else COL[c],
            fontsize=11.5,
        )
        ax.set_xticks(x)
        ax.set_xticklabels([SCORE_LABEL[v] for v in SCORE_VARS], fontsize=8.2)
        ax.set_ylim(0, 1.03)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("Goalpost score (0\u20131)")
    handles = [
        Line2D([0], [0], color="#444444", lw=2.8, marker="o", ms=7, label="Country profile"),
        Line2D([0], [0], color="#9a9a9a", lw=2.0, ls="--", marker="o", ms=4.5, label="137-country mean"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.045))
    fig.suptitle(
        "Figure 2b. Profiles of the six countries on the six goalpost scores",
        x=0.01,
        y=0.975,
        ha="left",
        fontweight="bold",
        fontsize=13,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.17, hspace=0.55, wspace=0.10)
    fig.text(
        0.01,
        0.005,
        "Scores are (x - min)/(max - min), clipped to [0, 1]; under-5 mortality is reversed and GDP pc is in logs. "
        "Source: wdi_multi.csv.",
        fontsize=7.6,
        color="#555555",
    )
    save(fig, "fig2b_country_profiles.svg")


def figure3(y):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8))
    years = y.index

    ax = axes[0, 0]
    ax.plot(years, y.values, color=ACCENT, lw=2.2)
    ax.set_title("(a) Level, linear axis", loc="left")
    ax.set_ylabel("GDP per capita, 2011 int'l $")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.annotate(
        f"{y.loc[1950]:,.0f}",
        xy=(1950, y.loc[1950]),
        xytext=(6, 6),
        textcoords="offset points",
        fontsize=8.5,
        color="#444444",
    )
    ax.annotate(
        f"{y.loc[2022]:,.0f}",
        xy=(2022, y.loc[2022]),
        xytext=(-6, 8),
        textcoords="offset points",
        ha="right",
        fontsize=8.5,
        color="#444444",
    )

    ax = axes[0, 1]
    ax.plot(years, y.values, color=ACCENT, lw=2.2)
    ax.set_yscale("log")
    ax.set_title("(b) Level, log axis", loc="left")
    ax.set_ylabel("GDP per capita, 2011 int'l $ (log scale)")
    ax.set_yticks([1000, 1500, 2000, 3000, 5000, 8000])
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    base = 1990
    ax = axes[1, 0]
    idx = y / y.loc[base] * 100.0
    ax.plot(years, idx.values, color=ACCENT, lw=2.2)
    ax.axhline(100, color="#666666", lw=1, ls=":")
    ax.set_title(f"(c) Index, {base} = 100", loc="left")
    ax.set_ylabel(f"Index ({base} = 100)")
    ax.annotate(
        f"{base} = 100",
        xy=(base, 100),
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=8.5,
        color="#444444",
    )

    lny = np.log(y)
    ma = lny.rolling(5, center=True).mean()
    _, hp = hpfilter(lny, 100)
    ax = axes[1, 1]
    ax.plot(years, lny.values, color="#9a9a9a", lw=1.2, label="ln GDP pc")
    ax.plot(ma.index, ma.values, color="#1f77b4", lw=2.6, label="Centered 5-year MA")
    ax.plot(hp.index, hp.values, color="#d62728", lw=2.0, ls="--", label="HP trend (\u03bb = 100)")
    ax.set_title("(d) Log GDP pc with MA and HP trend", loc="left")
    ax.set_ylabel("ln GDP per capita")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.axvspan(2020, 2022, color="#d62728", alpha=0.06)
    ax.annotate(
        "MA ends 2020",
        xy=(2020, ma.loc[2020]),
        xytext=(-8, -26),
        textcoords="offset points",
        ha="right",
        fontsize=8.0,
        color="#1f77b4",
    )
    ax.annotate(
        "HP to 2022",
        xy=(2022, hp.loc[2022]),
        xytext=(-4, 8),
        textcoords="offset points",
        ha="right",
        fontsize=8.0,
        color="#d62728",
    )

    for ax in axes.ravel():
        ax.set_xlim(1950, 2022)
        ax.set_xlabel("Year")
        ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
    fig.suptitle(
        "Figure 3. Viet Nam, four views of GDP per capita, 1950\u20132022",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=13.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.text(
        0.01,
        -0.01,
        "Source: Maddison Project Database 2023 (mpd2023.csv). GDP per capita in 2011 international dollars. "
        "Moving average is centered with a full 5-year window.",
        fontsize=7.6,
        color="#555555",
    )
    save(fig, "fig3_focus_four_views.svg")


def figure4a(piv, keep):
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    for c in keep:
        if c not in SIX:
            ax.plot(piv.index, piv[c], color="#c9c9c9", lw=0.5, alpha=0.55, zorder=1)
    for c in SIX:
        ax.plot(
            piv.index,
            piv[c],
            color=COL[c],
            lw=3.2 if c == FOCUS else 2.0,
            zorder=5 if c == FOCUS else 3,
            solid_capstyle="round",
        )
    ax.set_yscale("log")
    ax.set_yticks([250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000])
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlim(1950, 2022)
    ax.set_xlabel("Year")
    ax.set_ylabel("GDP per capita, 2011 int'l $ (log scale)")
    ax.set_title(
        "Figure 4a. All 141 countries, with the six countries highlighted",
        loc="left",
    )

    end = piv.loc[2022, SIX].astype(float)
    order = end.sort_values().index.tolist()
    lmin = np.log10(end.min())
    lmax = np.log10(end.max())
    gap = 0.052
    placed = []
    for c in order:
        ly = np.log10(end[c])
        if placed and ly - placed[-1][1] < gap:
            ly = placed[-1][1] + gap
        placed.append((c, ly))
    shift = max(0.0, placed[-1][1] - (lmax + 0.01))
    placed = [(c, ly - shift) for c, ly in placed]
    for c, ly in placed:
        yy = 10 ** ly
        ax.annotate(
            NAME[c],
            xy=(2022, end[c]),
            xytext=(2024, yy),
            va="center",
            ha="left",
            fontsize=9.2 if c != FOCUS else 10.2,
            fontweight="bold" if c == FOCUS else "normal",
            color=COL[c],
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
    ax.set_xlim(1950, 2022)
    fig.subplots_adjust(right=0.86)
    fig.text(
        0.01,
        -0.02,
        "Grey lines are the other 135 countries of the balanced 141-country panel. "
        "Source: mpd2023.csv.",
        fontsize=7.6,
        color="#555555",
    )
    save(fig, "fig4a_world_trajectories.svg")


def figure4b(piv):
    fig, ax = plt.subplots(figsize=(9.8, 6.0))
    ax.axvspan(-10, 0, color="#bdbdbd", alpha=0.14, zorder=0)
    ax.axvline(0, color="#444444", ls=":", lw=1.2, zorder=1)
    ax.axhline(100, color="#444444", ls=":", lw=1.0, zorder=1)
    handles = []
    for c in SIX:
        base = piv[c].loc[1950]
        dy = piv.index[piv[c].values >= 2.0 * base][0]
        idx = piv[c] / piv[c].loc[dy] * 100.0
        t = idx.index.to_numpy() - dy
        m = (t >= -10) & (t <= 25)
        ax.plot(
            t[m],
            idx.values[m],
            color=COL[c],
            lw=3.2 if c == FOCUS else 2.0,
            zorder=5 if c == FOCUS else 3,
        )
        handles.append(
            Line2D(
                [0],
                [0],
                color=COL[c],
                lw=3.2 if c == FOCUS else 2.0,
                label=f"{NAME[c]} ({dy})",
            )
        )
    ax.set_yscale("log")
    ax.set_ylim(50, 440)
    ax.set_yticks([60, 80, 100, 150, 200, 300, 400])
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlim(-10, 25)
    ax.set_xlabel("Years from the doubling year (t = 0)")
    ax.set_ylabel("GDP per capita index (t = 0 is 100, log scale)")
    ax.set_title(
        "Figure 4b. Event time: years before and after GDP per capita doubled",
        loc="left",
    )
    ax.legend(
        handles=handles,
        loc="upper left",
        title="Country (doubling year)",
        title_fontsize=9,
        fontsize=9,
    )
    ax.text(
        -9.7,
        405,
        "before doubling",
        fontsize=8.5,
        color="#555555",
        style="italic",
    )
    ax.text(
        0.5,
        405,
        "after doubling",
        fontsize=8.5,
        color="#555555",
        style="italic",
    )
    fig.text(
        0.01,
        -0.02,
        "The doubling year is the first year in which GDP per capita reaches at least twice its 1950 value. "
        "Source: mpd2023.csv.",
        fontsize=7.6,
        color="#555555",
    )
    save(fig, "fig4b_event_time.svg")


def figure4c(piv, keep):
    lg = np.log(piv)
    sd6 = lg[SIX].std(axis=1)
    sd141 = lg[keep].std(axis=1)
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.plot(sd141.index, sd141.values, color="#4d4d4d", lw=2.0, label="All 141 countries")
    ax.plot(sd6.index, sd6.values, color=ACCENT, lw=2.8, label="Our six countries")
    ax.scatter([1950, 2022], [sd6.loc[1950], sd6.loc[2022]], color=ACCENT, s=34, zorder=5)
    ax.scatter(
        [1950, 2022], [sd141.loc[1950], sd141.loc[2022]], color="#4d4d4d", s=30, zorder=5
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
            color="#4d4d4d",
            fontweight="bold",
        )
    ax.set_xlim(1950, 2022)
    ax.set_xlabel("Year")
    ax.set_ylabel("SD of log GDP per capita")
    ax.set_title(
        "Figure 4c. Sigma convergence: dispersion of log GDP per capita",
        loc="left",
    )
    ax.legend(loc="upper left", fontsize=9)
    fig.text(
        0.01,
        -0.02,
        "Standard deviations use the sample formula (n - 1). Source: mpd2023.csv.",
        fontsize=7.6,
        color="#555555",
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
print("\npanel countries:", piv.shape[1], "years:", piv.index.min(), "-", piv.index.max())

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
