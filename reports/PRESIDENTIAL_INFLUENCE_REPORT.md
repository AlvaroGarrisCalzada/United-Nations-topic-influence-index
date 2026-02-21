# Presidential Influence Analysis Report — 12-Metric Network Model

**Generated:** 2026-02-16 20:47:10
**Dataset:** UN General Assembly Voting Records
**Analysis Period:** 1946 - 2025
**Network Model:** 12-metric IPI (expanded from original 5-component model)

---

## 1. PRESIDENCY-BASED ANALYSIS

### Presidencies Analyzed
8 US presidencies covering 79 years.

### Polarization Trends

| Presidency | Years | Clusters | Silhouette | Centroid Sep | B/W Ratio | Pro-US Mean |
|-----------|-------|----------|------------|--------------|-----------|-------------|
| Reagan | 1981-1988 | 5 | 0.286 | 13.340 | 1.835 | -0.033 |
| Bush_Sr | 1989-1992 | 4 | 0.320 | 10.538 | 1.935 | 0.031 |
| Clinton | 1993-2000 | 4 | 0.417 | 13.096 | 1.242 | 0.007 |
| Bush_Jr | 2001-2008 | 4 | 0.533 | 11.361 | 1.700 | -0.111 |
| Obama | 2009-2016 | 4 | 0.416 | 12.969 | 2.299 | -0.057 |
| Trump_I | 2017-2020 | 4 | 0.432 | 10.725 | 2.487 | -0.077 |
| Biden | 2021-2024 | 4 | 0.431 | 9.714 | 2.565 | -0.012 |
| Trump_II | 2025-2030 | 9 | 0.423 | 5.303 | 1.493 | -0.170 |


### Key Findings

**Cluster Stability:**
- Cluster switching rates range from 29.3% to 97.4%
- Highest switching: Biden -> Trump_II

---

## 2. INFLUENCE POWER INDEX (IPI) — 12-METRIC MODEL

### Methodology

IPI = mean(z-scores of 13 component metrics):

| # | Metric | Description |
|---|--------|-------------|
| 1 | **Degree Centrality** | Number of connections in KNN similarity graph |
| 2 | **Betweenness Centrality** | Bridge role between communities |
| 3 | **Closeness Centrality** | Average distance to all other nodes |
| 4 | **Eigenvector Centrality** | Influence from highly-connected neighbors |
| 5 | **PageRank** | Recursive importance (random-walk stationary distribution) |
| 6 | **Brokerage** | 1 − Burt's constraint (structural holes) |
| 7 | **Core-Periphery** | k-core number (core vs peripheral position) |
| 8 | **Community Importance** | Size of detected community (Greedy Modularity) |
| 9 | **K-Shell** | Shell index from k-shell decomposition |
| 10 | **Multiplex Centrality** | Mean eigenvector centrality across 2 graph layers |
| 11 | **Flow Centrality** | Current-flow betweenness (random walk) |
| 12 | **Global Gravity** | Proximity to PCA centroid of global voting |
| 13 | **Predictiveness** | Mean Pearson correlation with all other countries |

**Temporal Metrics** (computed post-hoc):
- IPI Volatility, IPI Trend, Centrality Stability, Community Switches

### Top Influencers (Latest Presidency: Trump_II)

| Rank | Country | IPI | Eigenvector | PageRank | Brokerage | Flow |
|------|---------|-----|-------------|----------|-----------|------|
| 1 | TKM | 0.992 | 0.0035 | 0.0178 | 0.9401 | 0.0120 |
| 2 | SWZ | 0.851 | 0.0034 | 0.0180 | 0.9461 | 0.0140 |
| 3 | BFA | 0.779 | 0.0027 | 0.0126 | 0.9338 | 0.0132 |
| 4 | LUX | 0.725 | 0.2783 | 0.0103 | 0.8920 | 0.0108 |
| 5 | BWA | 0.719 | 0.0029 | 0.0135 | 0.9293 | 0.0145 |
| 6 | MCO | 0.676 | 0.2323 | 0.0098 | 0.8986 | 0.0113 |
| 7 | SWE | 0.670 | 0.2448 | 0.0089 | 0.8843 | 0.0106 |
| 8 | MNE | 0.550 | 0.2419 | 0.0086 | 0.8815 | 0.0108 |
| 9 | STP | 0.536 | 0.0050 | 0.0134 | 0.9423 | 0.0170 |
| 10 | ARM | 0.535 | 0.0430 | 0.0030 | 0.8511 | 0.0504 |
| 11 | PRT | 0.515 | 0.2347 | 0.0083 | 0.8782 | 0.0107 |
| 12 | DNK | 0.508 | 0.2141 | 0.0079 | 0.8777 | 0.0105 |
| 13 | TCD | 0.507 | 0.0017 | 0.0076 | 0.9006 | 0.0128 |
| 14 | MRT | 0.481 | 0.0014 | 0.0093 | 0.9032 | 0.0118 |
| 15 | SRB | 0.475 | 0.0678 | 0.0039 | 0.8704 | 0.0369 |


### Temporal Analysis

**Most volatile countries (IPI σ):**
- SYC: σ = 1.489, trend = +0.1503
- TKM: σ = 1.226, trend = +0.3994
- TUV: σ = 0.834, trend = +0.3042
- KIR: σ = 0.801, trend = +0.2518
- CPV: σ = 0.670, trend = -0.1343
- URY: σ = 0.662, trend = -0.1586
- YUG: σ = 0.621, trend = +0.2474
- BRB: σ = 0.532, trend = -0.1403
- MDA: σ = 0.524, trend = -0.1707
- SWZ: σ = 0.523, trend = +0.1857

**Rising influence:**
- TKM: trend = +0.3994
- TUV: trend = +0.3042
- KIR: trend = +0.2518
- YUG: trend = +0.2474
- PLW: trend = +0.1879

**Declining influence:**
- MDA: trend = -0.1707
- URY: trend = -0.1586
- EST: trend = -0.1546
- TJK: trend = -0.1462
- AND: trend = -0.1459


---

## 3. DIRECTIONAL INFLUENCE

### USA Leadership
1. ISR (score: 0.739)
2. FSM (score: 0.547)
3. GBR (score: 0.497)
4. PLW (score: 0.487)
5. CAN (score: 0.468)
6. MHL (score: 0.465)
7. GER (score: 0.462)
8. FRA (score: 0.436)
9. AUS (score: 0.423)
10. HRV (score: 0.409)

### CHN Leadership
1. PRK (score: 0.830)
2. PAK (score: 0.766)
3. IRN (score: 0.760)
4. ZWE (score: 0.754)
5. CUB (score: 0.752)
6. SYR (score: 0.732)
7. SDN (score: 0.731)
8. VNM (score: 0.723)
9. LAO (score: 0.717)
10. BRN (score: 0.714)

### RUS Leadership
1. BLR (score: 0.709)
2. CSK (score: 0.672)
3. TJK (score: 0.615)
4. KGZ (score: 0.606)
5. UZB (score: 0.602)
6. KAZ (score: 0.600)
7. YUG (score: 0.597)
8. ARM (score: 0.582)
9. CHN (score: 0.559)
10. PRK (score: 0.551)


---

## 4. VISUALIZATIONS

- `radar_<PRES>.png` — 12-metric radar for major powers
- `heatmap_metrics_<COUNTRY>.png` — Metric evolution heatmap
- `ipi_component_breakdown.png` — Z-score contributions top-10
- `community_kshell_<PRES>.png` — Community & K-Shell distributions
- `temporal_network_metrics.png` — Volatility, trend, stability, switches
- `metric_correlation_matrix.png` — Inter-metric correlations
- `ipi_ranking_evolution.png` — Rank trajectory of 16 key countries
- `broker_vs_connector_<PRES>.png` — Structural Holes vs Eigenvector
- `pca_<PRES>.png` — Spatial clustering
- `pro_us_hist_<PRES>.png` — Alignment distributions
- `influence_ipi_trends.png` — IPI time series

---

**End of Report**
