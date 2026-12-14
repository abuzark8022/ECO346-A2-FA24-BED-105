# ECO346 - Assignment 2 - Fall 2026 - Section B

**Registration number:** FA24-BED-105  
**Section:** B  
**Language:** Python  
**Focus country:** Viet Nam (VNM)  
**Country set:** Viet Nam (focus), Finland (FIN), India (IND), Indonesia (IDN), Bahrain (BHR), and Pakistan (PAK) as the common benchmark.  
**Repository:** <https://github.com/abuzark8022/ECO346-A2-FA24-BED-105>

All data are read directly from the course repository at run time; no local copies of the data are used.

---

## Results at a glance

| Question | Reported value |
| --- | --- |
| 1. World ranks of the focus country | **I1 = 87**, **I2 = 87**, **I3 = 75** |
| 2. Least correlated indicator | **Women's labour-force participation** (`lfp_female`), mean absolute Spearman rho = **0.04** |
| 3. Base year; average annual growth of GDP per capita, 1950-2022 | **1990**; **2.83%** |
| 4. Doubling year of the focus country; SD of log GDP per capita, 1950 / 2022 | **1995**; **0.80 / 0.86** |

---

## Repository structure

```
ECO346-A2-FA24-BED-105/
|-- code/
|   |-- analysis.py          # reads the course data, computes everything, writes the SVGs
|   `-- requirements.txt
|-- figures/
|   |-- fig1_ranks_slopegraph.svg
|   |-- fig2a_correlation_heatmap.svg
|   |-- fig2b_country_profiles.svg
|   |-- fig3_focus_four_views.svg
|   |-- fig4a_world_trajectories.svg
|   |-- fig4b_event_time.svg
|   `-- fig4c_sigma_convergence.svg
`-- README.md                # this file (written answers)
```

---

## Data and common definitions

- **Cross-section (Questions 1-2).** From `wdi_multi.csv`, for every country and every one of the eight indicators, I take the latest non-missing value in 2019-2024, then keep countries with all eight values. This gives **137 countries**.
- **Panel (Questions 3-4).** From `mpd2023.csv`, I keep 1950-2022 and countries with a GDP-per-capita value in all 73 years, dropping RUS, SUN, CSK and YUG. This gives **141 countries**.
- **Goalpost scores.** `score = (x ? min)/(max ? min)`, clipped to [0, 1]. GDP per capita is entered in logs (min ln 100, max ln 75,000); under-5 mortality is reversed (min 200, max 0); life expectancy 20-85; tertiary enrolment, internet use and female labour-force participation 0-100.
- **Indices and ranks.** I1 = arithmetic mean of the five scores (GDP, life expectancy, under-5 mortality, tertiary enrolment, internet). I2 = geometric mean of the same five. I3 = arithmetic mean of all six scores (I1 plus female labour-force participation). Ranks run from 1 (highest) to 137.
- **Dispersion.** Standard deviations of log GDP per capita use the sample formula (n ? 1), the default in R, pandas and Stata.

---

## Method notes (background, not part of the word-limited answers)

- **Goalpost score.** A min-max rescaling to [0, 1] with fixed bounds. The bounds are normative choices, so the scores show distance from an agreed goal, not a data-driven distribution.
- **Arithmetic vs geometric mean.** The arithmetic mean is compensatory: a high score can offset a low one. The geometric mean is non-compensatory and penalises low scores, so I2 <= I1 for the same five components.
- **Spearman rank correlation.** The correlation of ranks, not levels. It captures any monotonic association, is robust to outliers, and is unchanged by the log transform because logging preserves the ranking.
- **?-convergence.** A fall over time in the cross-country standard deviation of log GDP per capita. It is distinct from ?-convergence, which asks whether poorer countries grow faster.
- **HP filter and moving average.** The HP filter (lambda = 100 for annual data) separates a smooth trend from a cycle; its endpoints are sensitive to the terminal observations. A centred five-year moving average needs two future years, so it stops two years before the end of the sample.
- **Event time.** Each country is aligned at its own doubling year (t = 0), so the comparison is about proportional growth around a common milestone rather than about the same calendar year.
- **Small multiples vs parallel coordinates.** Small multiples make each country's shape and its gap from the mean easy to see and avoid overplotting; cross-country comparisons of exact values require switching panels. Parallel coordinates make those cross-country comparisons easy but overplot six lines and obscure individual shapes.

---

## Question 1 - Ranking the world three ways

<img src="figures/fig1_ranks_slopegraph.svg" alt="Figure 1: slopegraph of world ranks under I1, I2 and I3" width="100%">

**World ranks of the six countries**

| Country | I1 rank | I2 rank | I3 rank |
| --- | ---: | ---: | ---: |
| Finland | 5 | 5 | 5 |
| Bahrain | 35 | 38 | 45 |
| **Viet Nam (focus)** | **87** | **87** | **75** |
| Indonesia | 91 | 88 | 85 |
| India | 103 | 98 | 107 |
| Pakistan | 116 | 117 | 128 |

**Answer (~120 words).** On average, changing the indicator set moved my countries more than changing the formula. Viet Nam stays 87th under I1 and I2 and rises to 75th under I3; Indonesia, Bahrain and Pakistan move six to twelve places once women's participation enters, while Finland does not move. Across all 137 countries the mean absolute rank change is 4.4 for I1 -> I3 but only 2.5 for I1 -> I2. The five core indicators are strongly correlated, so the two means order countries almost identically (rank correlation 0.99). Women's participation is almost uncorrelated with the other five, so adding it injects independent information and reshuffles the table. Caveat: a reader should not conclude that one country is unambiguously better; ranks hide small gaps and depend on goalposts, weights and components.

**Reported value:** the focus country (Viet Nam) is ranked **87 (I1)**, **87 (I2)** and **75 (I3)** in the world.

---

## Question 2 - How the indicators move together

<img src="figures/fig2a_correlation_heatmap.svg" alt="Figure 2a: heatmap of Spearman rank correlations" width="100%">

<img src="figures/fig2b_country_profiles.svg" alt="Figure 2b: profiles of the six countries on the six goalpost scores" width="100%">

**Answer (~120 words).** (i) Women's labour-force participation is least correlated with the other seven indicators: its mean absolute Spearman correlation is 0.04, and its largest is only 0.13 (with GDP per capita). Including it adds a largely independent dimension, so I3 is less a pure income-health-education index and more a broader gender-inclusive one. (ii) Bahrain departs from the heatmap: its income, life-expectancy and internet scores are near the top (0.96, 0.94, 1.00), but tertiary enrolment is only 0.58 versus about 0.74 predicted by its income, and female participation is 0.42, below the 137-country mean. (iii) I chose small multiples because they make each country's profile shape and its gap from the world mean easy to read; the cost is that comparing exact values across countries requires switching panels.

**Reported value:** the least correlated indicator is **women's labour-force participation** (`lfp_female`); its mean absolute rank correlation with the other seven indicators is **0.04**.

---

## Question 3 - One country, four views

<img src="figures/fig3_focus_four_views.svg" alt="Figure 3: four views of GDP per capita for Viet Nam" width="100%">

**Answer (~150 words).** (i) Panel (b), the log axis, gives the truer picture of growth. On a log scale equal proportional increases are equal vertical distances, so Viet Nam's sustained expansion reads as a fairly steady climb; on the linear axis the same record looks flat before 1990 and explosive afterwards because each later year adds a larger absolute amount. (ii) I chose 1990, just after the Doi Moi reforms, so the index isolates the post-reform record while still showing four decades below 100. The base year is only a normalization: another base rescales the line, and with 2000 every earlier year would sit below 100, making the pre-2000 record look like a shortfall rather than growth. (iii) The centred five-year average ends in 2020 because 2021-2022 need future observations; its last point averages 2018-2022. The HP filter runs to 2022 but, lacking future data, its endpoints are revised and overshoot the recorded 2021-2022 values.

**Reported values:** base year = **1990**; average annual growth of GDP per capita over 1950-2022 = **2.83%**.

---

## Question 4 - Your countries among the world's trajectories

<img src="figures/fig4a_world_trajectories.svg" alt="Figure 4a: all 141 countries with the six highlighted" width="100%">

<img src="figures/fig4b_event_time.svg" alt="Figure 4b: event-time trajectories around the doubling year" width="100%">

<img src="figures/fig4c_sigma_convergence.svg" alt="Figure 4c: sigma convergence, six countries versus all 141" width="100%">

**Answer (~150 words).** (i) My six countries diverged slightly: the standard deviation of log GDP per capita rose from 0.80 in 1950 to 0.86 in 2022. The world diverged much more, from 0.94 to 1.27. The six-country group looks unusually stable: only India and Pakistan swapped rank, and the gaps widened only modestly, while Finland and Bahrain stayed at the top. (ii) Figure 4b shows timing that 4a hides. In calendar time Viet Nam looks poor throughout; in event time, aligned at each country's doubling year (Finland 1969, Bahrain 1973, Indonesia 1977, Pakistan 1983, India 1989, Viet Nam 1995), we see how growth behaved around the same proportional milestone and that Viet Nam's doubling came more than two decades after Finland's. (iii) Six countries are a tiny, non-random sample: their dispersion depends on which six are chosen and on single outliers, so it cannot support general claims about global convergence; sigma-convergence is also not beta-convergence.

**Reported values:** doubling year of the focus country (Viet Nam) = **1995**; standard deviation of log GDP per capita across the six countries = **0.80 in 1950** and **0.86 in 2022** (the same statistic for all 141 countries is 0.94 and 1.27).

---

## Reproducing the results

```bash
pip install -r code/requirements.txt
python code/analysis.py
```

`code/analysis.py` reads the three CSVs directly from

- `https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/wdi_multi.csv`
- `https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/countries.csv`
- `https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/mpd2023.csv`

prints every number reported above (including the 137-country and 141-country checks), and writes the seven SVG figures to `figures/`. The HP filter uses lambda = 100 on log GDP per capita, and the moving average is a centred five-year average that requires the full window.

## Submission

Google Form: <https://docs.google.com/forms/d/e/1FAIpQLSexlHMuruv5Wlm-NktWnbqjq7FGlYKkoiCWVWlAn8nkUqiAuA/viewform>
