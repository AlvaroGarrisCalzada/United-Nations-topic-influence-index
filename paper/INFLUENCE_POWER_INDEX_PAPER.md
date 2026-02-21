# Influence Power Index: A 12-Metric Network Science Model for the United Nations General Assembly (1981-2025)

**Alvaro Garriscalzada**

February 2026

---

## 1. Introduction

Measuring influence in multilateral institutions is a persistent challenge in quantitative international relations. Traditional approaches rely on observable outcomes such as resolution passage rates, amendment success, or coalition size, which capture only partial dimensions of influence. Network science offers an alternative framework by modeling the voting similarity structure of multilateral bodies as graphs and applying centrality, community detection, and brokerage measures to quantify the structural position of each state.

This study introduces the Influence Power Index (IPI), a composite metric that aggregates 13 z-scored network measures computed on voting similarity graphs constructed from United Nations General Assembly records. The IPI is designed to capture multiple dimensions of structural influence simultaneously: connectivity (how many states a country votes similarly to), brokerage (whether a country bridges distinct voting communities), core-periphery position (how deeply embedded a country is in the network core), and predictiveness (whether a country's votes predict the behavior of the broader Assembly).

The model is applied to 947,434 vote records across 5,694 resolutions and 202 member states, segmented into eight U.S. presidential administration periods from 1981 through 2025.

## 2. Data and Methods

### 2.1 Data Source

The dataset consists of all recorded roll-call votes in the United Nations General Assembly from the UN Digital Library (digitallibrary.un.org), snapshot dated 2026-02-06. Votes are encoded in ternary format: Yes = +1, No = -1, Abstain = 0, Absent = NaN. The analysis window covers 1981 through 2025, partitioned into eight presidency periods.

### 2.2 Network Construction

For each presidency period, a voting similarity graph is constructed as follows. The Pearson correlation coefficient is computed between every pair of countries based on their ternary vote vectors across all resolutions in that period, excluding pairs where either country was absent. A k-nearest-neighbor (KNN) graph is then constructed where each country is connected to its k most similar voting partners, with k selected to ensure graph connectivity while maintaining structural discrimination.

Two additional graph layers are constructed for multiplex analysis: a cosine similarity layer and a PCA-distance layer. The PCA-distance graph connects countries based on their proximity in the first two principal components of the vote matrix.

### 2.3 IPI Components

The Influence Power Index aggregates 13 network metrics, each z-scored within each presidency period to ensure cross-temporal comparability. The components are:

**Connectivity Metrics:**

Degree centrality measures the number of connections each country has in the KNN voting similarity graph. Countries with high degree centrality vote similarly to many other states.

Closeness centrality measures the average shortest-path distance from each country to all other countries in the network. Countries with high closeness can reach any other state through a short chain of similar-voting intermediaries.

Eigenvector centrality measures whether a country is connected to other well-connected countries. It captures the recursive nature of network importance, where a state gains influence not just from having many connections, but from being connected to important nodes.

PageRank computes the stationary distribution of a random walk on the voting similarity graph. It captures a probabilistic notion of importance: the fraction of time a random surfer would spend at each node.

Multiplex centrality computes the mean eigenvector centrality across two graph layers (voting similarity and PCA distance), capturing influence that is robust across different network representations.

**Brokerage Metrics:**

Betweenness centrality measures how often a country lies on the shortest path between other countries. States with high betweenness serve as bridges between distinct voting communities.

Brokerage is computed as one minus Burt's constraint coefficient. Burt's structural holes theory posits that actors bridging gaps between otherwise disconnected communities hold disproportionate influence. Low constraint (high brokerage) indicates that a country's connections span multiple communities rather than being concentrated within one.

Current-flow betweenness centrality (flow centrality) is a random-walk variant of betweenness that accounts for all paths between nodes, not just shortest paths. It provides a more robust measure of brokerage in dense networks.

**Positional Metrics:**

K-core position identifies the innermost core of the network by iteratively removing nodes with degree below k. A country's k-core number indicates how deeply embedded it is in the dense core of the voting network.

K-shell decomposition assigns each country to the shell at which it would be removed during the k-core peeling process. Countries in higher shells are more structurally integrated.

**Alignment Metrics:**

Global gravity measures each country's distance from the global centroid in PCA-reduced vote space. Countries near the center of global vote space, where the plurality of countries cluster, score higher. This metric is inverted so that proximity to the centroid yields a higher score.

Bloc leadership measures each country's proximity to the centroid of its own K-means cluster in PCA space. Countries near the center of their voting bloc are strong representatives of that bloc's position.

Predictiveness is the mean Pearson correlation between a country's vote vector and the vote vectors of all other countries. Countries with high predictiveness vote in ways that are representative of the broader Assembly's behavior.

### 2.4 IPI Computation

For each presidency period, each of the 13 component metrics is computed for every country. Each metric is then z-scored (standardized to mean zero and unit standard deviation) within the period. The IPI is the arithmetic mean of the 13 z-scored values:

$$IPI_i = \frac{1}{13} \sum_{j=1}^{13} z_{ij}$$

where $z_{ij}$ is the z-score of metric $j$ for country $i$ in a given presidency period.

### 2.5 Temporal Metrics

Four temporal metrics are computed post-hoc across all presidency periods for each country:

IPI Volatility is the standard deviation of a country's IPI across all presidencies in which it participated.

IPI Trend is the slope of a linear regression of IPI on presidency order.

Centrality Stability is the standard deviation of eigenvector centrality across presidencies.

Community Switches is the number of times a country changed its greedy modularity community assignment across consecutive presidencies.

### 2.6 Community Detection

Greedy modularity community detection (Newman, 2004) is applied to the voting similarity graph for each presidency period to identify groups of countries that vote similarly. The modularity score quantifies the quality of the partition. Community assignments are used to compute the community switches temporal metric and to analyze the structure of voting blocs.

## 3. Results

### 3.1 Most Influential Countries

The most influential countries by IPI are consistently mid-tier nations occupying cross-cutting positions between major voting blocs. Under Trump II (2025), the top five are Turkmenistan (IPI = 0.992), Eswatini (0.851), Burkina Faso (0.779), Luxembourg (0.725), and Botswana (0.719).

Across all eight presidencies, the top-ranked countries are never major geopolitical powers. Instead, they are states that sit at the intersection of voting communities, where they bridge between blocs and vote in ways representative of the global center. New entrants to the UN system, such as Slovenia and Tajikistan after the dissolution of the Soviet Union, score particularly high in the period immediately following their entry, as their voting patterns have not yet consolidated into a fixed bloc position.

### 3.2 Least Influential Countries

The United States and Israel are consistently among the least influential countries across all eight presidencies:

| Presidency | USA IPI | USA Rank | Israel IPI | Israel Rank |
|---|---|---|---|---|
| Reagan | -1.719 | 158/158 | -1.309 | 157/158 |
| Bush Sr | -1.183 | 179/180 | -0.913 | 178/180 |
| Clinton | -1.509 | 186/188 | -1.394 | 185/188 |
| Bush Jr | -1.334 | 193/194 | -1.258 | 192/194 |
| Obama | -1.360 | 193/193 | -1.323 | 192/193 |
| Trump I | -1.415 | 192/193 | -1.430 | 193/193 |
| Biden | -0.902 | 192/193 | -1.130 | 193/193 |
| Trump II | -1.131 | 187/191 | -1.232 | 186/191 |

The United States has never escaped the bottom three countries in any presidency. Biden achieved the highest U.S. IPI score (-0.902) but still ranked 192nd out of 193 countries. The United States and Israel occupy this position not because they lack geopolitical power in the traditional sense, but because their voting positions are so far from the global consensus that they cannot predict outcomes, bridge between communities, or connect to well-connected states.

### 3.3 Metric Correlation Structure

The 13 metrics form two identifiable clusters with distinct properties.

The connectivity cluster comprises degree centrality, closeness centrality, eigenvector centrality, PageRank, and multiplex centrality. These metrics are strongly inter-correlated (Pearson r > 0.7), reflecting the fact that well-connected countries tend to score high on all measures of network connectivity.

The brokerage cluster comprises betweenness centrality, structural holes, and current-flow betweenness. These are moderately correlated with each other but weakly correlated with the connectivity cluster, confirming that bridging between communities is a structurally distinct role from being embedded in a well-connected cluster.

Global gravity and bloc leadership are moderately correlated with each other and with the connectivity cluster, but the correlation is not perfect, indicating that a country can be a strong leader within its own bloc without being near the center of the global voting space.

Predictiveness is moderately correlated with most other metrics, validating the expectation that network-central countries tend to vote with winning majorities.

### 3.4 Temporal Dynamics

The five most volatile countries by IPI standard deviation across presidencies are Seychelles (1.489), Turkmenistan (1.226), Tuvalu (0.834), Kiribati (0.801), and Cabo Verde (0.670).

Turkmenistan experienced the most dramatic trajectory of any country in the dataset, moving from the least influential country in the entire Assembly (IPI = -2.455 under Bush Sr) to the most influential (IPI = +0.992 under Trump II). This trajectory reflects Turkmenistan's transition from an extreme outlier position immediately after independence to a centrally positioned state that votes at the intersection of multiple communities.

The strongest rising trends belong to Turkmenistan (slope = +0.399), Tuvalu (+0.304), Kiribati (+0.252), Yugoslavia/Serbia (+0.247), and Palau (+0.188). The strongest declining trends belong to Moldova (-0.171), Uruguay (-0.159), Estonia (-0.155), Tajikistan (-0.146), and Andorra (-0.146). The pattern for post-Soviet states (Estonia declining, Turkmenistan rising) reflects a convergence dynamic: new states enter at extreme positions and gradually migrate toward more stable network locations.

### 3.5 Community Switching

The countries that changed voting community most frequently across the eight presidencies are the Dominican Republic (6 switches), Fiji (6), Panama (6), Papua New Guinea (6), and Mexico (5). These are geopolitically cross-pressured states, subject to competing influences from the United States, China, and regional groupings. Their diplomatic flexibility is captured by the model as frequent community transitions rather than stable bloc membership.

### 3.6 USA Network Profile

The United States scores negatively on every IPI component across every presidency. Its strongest (least negative) performance is on bloc leadership, reflecting its clear leadership of the small pro-U.S. voting cluster. Its weakest components are eigenvector centrality (connected only to other peripheral states), closeness centrality (far from most nodes in the network), and predictiveness (its votes are poor predictors of Assembly outcomes).

Biden achieved the highest U.S. IPI score (-0.902) through modest improvements in brokerage and predictiveness, likely reflecting greater U.S. engagement with multilateral negotiations and a more conciliatory voting posture on some issues. Even so, the U.S. remained in the bottom 1% of the influence distribution.

## 4. Discussion

### 4.1 The Paradox of Power and Influence

The IPI reveals a fundamental paradox: the world's most powerful country in conventional geopolitical terms is the least influential in the world's most universal deliberative body by network science measures. This paradox arises because influence in the UNGA, as measured by the IPI, is a function of positional centrality within the voting network, not of military, economic, or diplomatic power in the traditional sense.

The United States votes in a small minority on the issues that dominate the Assembly's agenda: decolonization, Palestinian rights, nuclear disarmament, and economic development. These minority positions place it at the extreme periphery of the voting network, where it cannot bridge communities, predict outcomes, or connect to well-connected states. Israel occupies a similar position for similar reasons.

### 4.2 Mid-Tier Influence

The finding that mid-tier nations consistently top the IPI rankings is consistent with the theoretical prediction of structural holes theory (Burt, 1992). Countries that occupy positions between major voting blocs, rather than being deeply embedded within any single bloc, have structural advantages in terms of brokerage, bridging, and centrality. These countries can vote flexibly, aligning with different blocs on different issues, which places them at the center of the network.

### 4.3 Temporal Instability

The high volatility of IPI scores for many countries, particularly small states and new UN members, suggests that structural influence in the UNGA is not a fixed attribute but a dynamic property that responds to changes in voting behavior, agenda composition, and the overall structure of the voting network. The model captures genuine diplomatic dynamics, as confirmed by the empirical observation that the most community-switching countries (Dominican Republic, Fiji, Panama, Papua New Guinea) are indeed geopolitically cross-pressured states.

### 4.4 Model Validation

The IPI model is validated through several internal consistency checks. The correlation structure of the 13 components reveals interpretable clusters (connectivity versus brokerage) that align with theoretical expectations from network science. The temporal metrics capture known geopolitical dynamics, such as the post-independence repositioning of former Soviet states. The model assigns extreme negative scores to the United States and Israel, which is consistent with the well-documented isolation of these states in UNGA voting, providing external validation.

## 5. Limitations

The IPI treats all 13 components with equal weight (1/13), which is a simplifying assumption. Alternative weighting schemes could produce different rankings, though the strong correlation among connectivity metrics suggests that the overall structure is robust to moderate reweighting. The KNN graph construction depends on the choice of k, and different values could alter the network topology. The ternary vote encoding treats abstentions as a neutral midpoint, which may not capture all diplomatic nuance. Community detection via greedy modularity is one of many available algorithms, and different community detection methods could yield different community assignments and switching counts. The Trump II period is based on 192 resolutions, which is smaller than other periods and may reduce the reliability of network metrics for that presidency.

## 6. Conclusion

The Influence Power Index provides a multidimensional network science framework for quantifying structural influence in the United Nations General Assembly. By aggregating 13 distinct metrics capturing connectivity, brokerage, positional embedding, and predictiveness, the model reveals that structural influence in the Assembly is concentrated among mid-tier states that occupy cross-cutting positions between major voting blocs, while the United States and Israel are permanently situated at the periphery of the voting network. This finding is robust across all eight presidencies analyzed, persisting regardless of administration, and constitutes a structural feature of the Assembly's voting architecture rather than a consequence of any particular foreign policy orientation. The temporal analysis reveals that influence is a dynamic property, with some states undergoing dramatic repositioning over the four decades studied. The model provides a replicable quantitative framework for studying the evolution of multilateral influence and could be extended to other voting bodies, treaty organizations, or multilateral institutions where roll-call data are available.

## References

1. United Nations Digital Library. General Assembly Voting Records. https://digitallibrary.un.org/
2. Burt, R. S. (1992). Structural Holes: The Social Structure of Competition. Harvard University Press.
3. Newman, M. E. J. (2004). Fast Algorithm for Detecting Community Structure in Networks. Physical Review E, 69(6), 066133.
4. Freeman, L. C. (1978). Centrality in Social Networks: Conceptual Clarification. Social Networks, 1(3), 215-239.
5. Brin, S. and Page, L. (1998). The Anatomy of a Large-Scale Hypertextual Web Search Engine. Computer Networks, 30(1-7), 107-117.
6. Brandes, U. (2001). A Faster Algorithm for Betweenness Centrality. Journal of Mathematical Sociology, 25(2), 163-177.
7. Brandes, U. and Fleischer, D. (2005). Centrality Measures Based on Current Flow. Proceedings of the 22nd Symposium on Theoretical Aspects of Computer Science, 533-544.
8. Seidman, S. B. (1983). Network Structure and Minimum Degree. Social Networks, 5(3), 269-287.
9. Blondel, V. D., Guillaume, J.-L., Lambiotte, R., and Lefebvre, E. (2008). Fast Unfolding of Communities in Large Networks. Journal of Statistical Mechanics, P10008.
10. Bailey, M. A., Strezhnev, A., and Voeten, E. (2017). Estimating Dynamic State Preferences from United Nations Voting Data. Journal of Conflict Resolution, 61(2), 430-456.
11. Voeten, E. (2013). Data and Analyses of Voting in the United Nations General Assembly. Routledge Handbook of International Organization.

---

*Data, code, and interactive visualizations are available in the accompanying repository.*
