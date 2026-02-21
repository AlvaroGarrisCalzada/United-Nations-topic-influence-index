# Influence Power Index: A 12-Metric Network Science Model for the United Nations General Assembly

## Measuring Structural Influence Through Graph Theory, Community Detection, and Temporal Network Dynamics (1981-2025)

**Author:** Alvaro Garriscalzada  
**Date:** February 2026  
**Dataset:** United Nations Digital Library -- 947,434 vote records, 5,694 resolutions, 202 member states  

---

### Abstract

This repository presents the Influence Power Index (IPI), a composite network science metric designed to quantify structural influence in the United Nations General Assembly. The IPI aggregates 13 z-scored network metrics computed on voting similarity graphs: degree centrality, betweenness centrality, closeness centrality, eigenvector centrality, PageRank, brokerage (Burt's structural holes), k-core position, k-shell decomposition, multiplex centrality across two graph layers, current-flow betweenness, global gravity (PCA-based distance from the global centroid), bloc leadership (proximity to cluster centroid), and predictiveness (mean Pearson correlation with all other states). The model is applied to 947,434 vote records across 5,694 resolutions and 202 member states, segmented by eight U.S. presidential administrations (1981-2025). The principal finding is that the most influential countries by this measure are consistently mid-tier states occupying cross-cutting positions between voting blocs, while the United States and Israel are structurally locked as the two least influential nations across all presidencies. The United States ranked in the bottom 2% in every presidency analyzed, with its best performance (IPI = -0.902, rank 192 of 193) occurring under Biden. Temporal analysis reveals that Turkmenistan experienced the most dramatic influence trajectory, moving from the least influential country (IPI = -2.455 under Bush Sr) to the most influential (IPI = +0.992 under Trump II). Community detection identifies the Dominican Republic, Fiji, Panama, and Papua New Guinea as the most diplomatically fluid states, each switching voting communities six times across eight presidencies.

---

### Repository Structure

```
unga-influence-power-index/
|-- paper/
|   |-- INFLUENCE_POWER_INDEX_PAPER.md        # Full academic paper
|-- code/
|   |-- un_presidency_influence.py            # 12-metric IPI computation
|   |-- interactive_influence_map.py          # Interactive visualization generation
|   |-- topic_influence_map.py                # Topic-based influence maps
|-- data/
|   |-- influence_power_index_presidency.csv  # 13-metric IPI per country per presidency
|   |-- influence_power_index_yearly.csv      # Annual IPI scores
|   |-- temporal_network_metrics.csv          # Volatility, trend, stability, community switches
|   |-- influence_actors.csv                  # Centrality and predictiveness metrics
|   |-- leader_followers_USA.csv              # U.S. follower rankings
|   |-- leader_followers_CHN.csv              # China follower rankings
|   |-- leader_followers_RUS.csv              # Russia follower rankings
|-- figures/
|   |-- radar_*.png                           # 12-metric radar charts per presidency
|   |-- heatmap_metrics_*.png                 # Z-score evolution heatmaps (USA, CHN, RUS)
|   |-- ipi_component_breakdown.png           # Stacked z-score contributions
|   |-- community_kshell_*.png                # Community and K-Shell distributions
|   |-- temporal_network_metrics.png          # Volatility, trend, stability panels
|   |-- metric_correlation_matrix.png         # 13x13 inter-metric correlations
|   |-- ipi_ranking_evolution.png             # Rank trajectory of 16 key countries
|   |-- broker_vs_connector_*.png             # Structural holes vs eigenvector scatter
|   |-- influence_ipi_trends.png              # IPI time series for major actors
|-- interactive_maps/
|   |-- un_alignment_interactive_map.html     # Interactive global IPI choropleth
|-- LICENSE
```

### Model Architecture

The Influence Power Index is computed as the arithmetic mean of z-scored values across 13 network metrics, each weighted equally (1/13):

| Component | Metric | Description |
|---|---|---|
| 1 | Degree Centrality | Number of connections in KNN voting similarity graph |
| 2 | Betweenness Centrality | Frequency on shortest paths between other nodes |
| 3 | Closeness Centrality | Average distance to all other nodes |
| 4 | Eigenvector Centrality | Connection to well-connected nodes |
| 5 | PageRank | Random-walk stationary distribution importance |
| 6 | Brokerage | 1 minus Burt's constraint (structural holes) |
| 7 | Core-Periphery | k-core number (depth of embedding in network core) |
| 8 | K-Shell | Shell index from k-shell decomposition |
| 9 | Multiplex Centrality | Mean eigenvector centrality across voting similarity and PCA distance layers |
| 10 | Flow Centrality | Current-flow betweenness (random-walk brokerage) |
| 11 | Global Gravity | PCA-based distance from global centroid (inverted) |
| 12 | Bloc Leadership | Proximity to own cluster centroid in PCA space |
| 13 | Predictiveness | Mean Pearson correlation with all other countries |

Temporal metrics computed post-hoc: IPI Volatility (standard deviation across presidencies), IPI Trend (linear slope), Centrality Stability, and Community Switches.

### Key Findings

1. The most influential countries are consistently mid-tier nations occupying cross-cutting positions between voting blocs. New entrants to the UN system (Slovenia, Tajikistan after the Cold War) and states with ambiguous alignments (Turkmenistan, Serbia) score highest.
2. The United States and Israel are structurally locked as the two least influential nations across all eight presidencies, ranking in the bottom 2% consistently. This is a consequence of their extreme minority voting positions, not a reflection of geopolitical power.
3. Biden achieved the highest U.S. IPI score (-0.902) of any presidency, but the U.S. still ranked 192nd out of 193 countries.
4. Brokerage (structural holes) and eigenvector centrality are weakly correlated, confirming that bridging between communities is a distinct structural role from being embedded in a well-connected cluster.
5. The 13 metrics form two correlated clusters: a connectivity cluster (degree, closeness, eigenvector, PageRank, multiplex) and a brokerage cluster (betweenness, structural holes, flow centrality).
6. The five most diplomatically volatile countries are Seychelles, Turkmenistan, Tuvalu, Kiribati, and Cabo Verde.

### Requirements

```
pandas >= 1.5
numpy >= 1.23
scikit-learn >= 1.2
scipy >= 1.10
matplotlib >= 3.6
seaborn >= 0.12
networkx >= 3.0
python-louvain >= 0.16
```

### Citation

```
Garriscalzada, A. (2026). Influence Power Index: A 12-Metric Network Science Model 
for the United Nations General Assembly (1981-2025). GitHub repository.
```

### License

This project is licensed under the MIT License. The underlying UN voting data is in the public domain.
