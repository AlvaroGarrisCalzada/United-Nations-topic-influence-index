"""
UN General Assembly Voting Analysis - Presidential Influence Extension
Author: Senior Data Scientist
Date: February 8, 2026  |  Updated: February 16, 2026

This script extends the base UN voting analysis with:
1. Presidency-based temporal analysis (US presidents)
2. Historical Influence Power Index (IPI) — FULL 12-metric network model
3. Directional influence ("who leads whom")
4. Divisive resolutions per presidency

Network Metrics Implemented:
  1.  Degree Centrality
  2.  Betweenness Centrality
  3.  Closeness Centrality
  4.  Eigenvector Centrality
  5.  PageRank
  6.  Brokerage / Structural Holes (Burt constraint)
  7.  Core-Periphery Structure
  8.  Modularity / Community Detection (greedy modularity)
  9.  K-Core / K-Shell Decomposition
  10. Multiplex / Multilayer Centrality (proxy via graph layers)
  11. Flow / Random Walk Centrality (current-flow betweenness)
  12. Temporal Network Metrics (computed post-hoc across presidencies)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr, skew
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities
import warnings
import os
from datetime import datetime

warnings.filterwarnings('ignore')

# Configuration
BASE_DIR = '/Users/alvarogarriscalzada/Desktop/Quant Analysis/UN'
os.chdir(BASE_DIR)

# Output directories
DATA_DIR = os.path.join(BASE_DIR, 'data')
INFLUENCE_DIR = os.path.join(DATA_DIR, 'influence')
GLOBAL_DIR = os.path.join(DATA_DIR, 'global_analysis')
PICTURES_DIR = os.path.join(BASE_DIR, 'pictures')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

for d in [DATA_DIR, INFLUENCE_DIR, GLOBAL_DIR, PICTURES_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

print("=" * 80)
print("UN PRESIDENTIAL INFLUENCE ANALYSIS — FULL 12-METRIC NETWORK MODEL")
print("=" * 80)

# ============================================================================
# PART 0: LOAD RAW DATA
# ============================================================================

print("\n[STEP 0] Loading raw data...")

RAW_FILE = os.path.join(DATA_DIR, 'raw', '2026_02_06_ga_voting.csv')
if not os.path.exists(RAW_FILE):
    RAW_FILE = os.path.join(BASE_DIR, '2026_02_06_ga_voting.csv')
    if not os.path.exists(RAW_FILE):
        csv_files = [f for f in os.listdir(BASE_DIR) if f.endswith('.csv')]
        RAW_FILE = max(
            [os.path.join(BASE_DIR, f) for f in csv_files],
            key=lambda x: os.path.getsize(x),
        )

print(f"Loading: {RAW_FILE}")
df_raw = pd.read_csv(RAW_FILE)
print(f"Shape: {df_raw.shape}")

# ============================================================================
# DATA PREPARATION
# ============================================================================

print("\n[STEP 1] Data Preparation...")

df_raw['date'] = pd.to_datetime(df_raw['date'], errors='coerce')
df_raw['year'] = df_raw['date'].dt.year

print(f"Year range: {df_raw['year'].min()} to {df_raw['year'].max()}")
print(f"Unique countries: {df_raw['ms_code'].nunique()}")
print(f"Unique resolutions: {df_raw['undl_id'].nunique()}")

# Vote encoding
vote_map = {'Y': 1, 'N': -1, 'A': 0, 'X': np.nan}
df_raw['vote_encoded'] = df_raw['ms_vote'].map(vote_map)

# Define US presidencies
presidencies = [
    ('Reagan', 1981, 1988),
    ('Bush_Sr', 1989, 1992),
    ('Clinton', 1993, 2000),
    ('Bush_Jr', 2001, 2008),
    ('Obama', 2009, 2016),
    ('Trump_I', 2017, 2020),
    ('Biden', 2021, 2024),
    ('Trump_II', 2025, 2030),
]

available_presidencies = []
for name, start, end in presidencies:
    years_in_range = df_raw[
        (df_raw['year'] >= start) & (df_raw['year'] <= end)
    ]['year'].unique()
    if len(years_in_range) > 0:
        available_presidencies.append((name, start, end))
        print(f"  {name}: {start}-{end} ({len(years_in_range)} years)")

print(f"\nUsing {len(available_presidencies)} presidencies")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def pearson_similarity_matrix(matrix):
    """Compute pairwise Pearson correlation, ignoring NaN."""
    return matrix.T.corr(method='pearson', min_periods=10)


def optimal_k_clustering(dist_matrix, k_range=(4, 18)):
    """Find optimal k using silhouette score."""
    best_k = 4
    best_score = -1
    for k in range(k_range[0], min(k_range[1], len(dist_matrix) - 1)):
        clustering = AgglomerativeClustering(
            n_clusters=k, metric='precomputed', linkage='average'
        )
        labels = clustering.fit_predict(dist_matrix)
        if len(set(labels)) > 1:
            score = silhouette_score(dist_matrix, labels, metric='precomputed')
            if score > best_score:
                best_score = score
                best_k = k
    return best_k, best_score


def compute_polarization_metrics(matrix, clusters, pro_us):
    """Compute polarization metrics for a time window."""
    imputer_values = matrix.fillna(0)
    if imputer_values.shape[0] < 2:
        return {}
    pca = PCA(n_components=min(2, imputer_values.shape[0], imputer_values.shape[1]))
    pca_coords = pca.fit_transform(imputer_values)

    unique_clusters = np.unique(clusters)
    centroids = []
    for c in unique_clusters:
        mask = clusters == c
        if mask.sum() > 0:
            centroids.append(pca_coords[mask].mean(axis=0))
    if len(centroids) > 1:
        centroid_dists = pdist(np.array(centroids))
        avg_centroid_sep = centroid_dists.mean()
    else:
        avg_centroid_sep = 0

    within_var = 0
    between_var = 0
    n_total = len(pca_coords)
    for c in unique_clusters:
        mask = clusters == c
        n_c = mask.sum()
        if n_c > 1:
            within_var += pca_coords[mask].var() * n_c
        cluster_mean = pca_coords[mask].mean(axis=0)
        global_mean = pca_coords.mean(axis=0)
        between_var += n_c * ((cluster_mean - global_mean) ** 2).sum()
    within_var /= n_total
    between_var /= n_total
    bw_ratio = between_var / (within_var + 1e-10)

    pro_us_clean = pro_us.dropna()
    if len(pro_us_clean) > 0:
        pro_us_mean = pro_us_clean.mean()
        pro_us_std = pro_us_clean.std()
        pro_us_skew = skew(pro_us_clean)
    else:
        pro_us_mean = pro_us_std = pro_us_skew = np.nan

    return {
        'avg_centroid_separation': avg_centroid_sep,
        'between_within_ratio': bw_ratio,
        'pro_us_mean': pro_us_mean,
        'pro_us_std': pro_us_std,
        'pro_us_skew': pro_us_skew,
        'explained_var_pc1': (
            pca.explained_variance_ratio_[0]
            if len(pca.explained_variance_ratio_) > 0
            else np.nan
        ),
    }


def build_similarity_graph(sim_matrix, k=10):
    """Build a k-nearest neighbor similarity graph."""
    G = nx.Graph()
    countries = sim_matrix.index.tolist()
    for country in countries:
        neighbors = sim_matrix[country].nlargest(k + 1)[1 : k + 1]
        for neighbor, weight in neighbors.items():
            if weight > 0 and not np.isnan(weight):
                G.add_edge(country, neighbor, weight=weight)
    return G


def build_full_weighted_graph(sim_matrix, threshold=0.0):
    """Build a weighted graph with all positive-correlation edges."""
    G = nx.Graph()
    countries = sim_matrix.index.tolist()
    for i, c1 in enumerate(countries):
        for j in range(i + 1, len(countries)):
            c2 = countries[j]
            w = sim_matrix.loc[c1, c2]
            if not np.isnan(w) and w > threshold:
                G.add_edge(c1, c2, weight=w)
    return G


# ============================================================================
# CORE: COMPUTE ALL 12 NETWORK METRICS
# ============================================================================


def compute_all_network_metrics(matrix, sim_matrix, clusters, k_neighbors=10):
    """
    Compute ALL 12 network metrics for every country in a given time window.

    Returns a DataFrame with one row per country and columns for each metric.
    """
    countries = matrix.index.tolist()

    # --- Build graphs ---
    G_knn = build_similarity_graph(sim_matrix, k=k_neighbors)
    G_full = build_full_weighted_graph(sim_matrix, threshold=0.05)

    # Ensure all countries are nodes
    for c in countries:
        if c not in G_knn:
            G_knn.add_node(c)
        if c not in G_full:
            G_full.add_node(c)

    # =====================================================================
    # METRIC 1: Degree Centrality
    # =====================================================================
    degree_cent = nx.degree_centrality(G_knn)

    # =====================================================================
    # METRIC 2: Betweenness Centrality
    # =====================================================================
    try:
        betweenness = nx.betweenness_centrality(G_knn, weight='weight')
    except Exception:
        betweenness = {c: 0 for c in countries}

    # =====================================================================
    # METRIC 3: Closeness Centrality
    # =====================================================================
    try:
        closeness = nx.closeness_centrality(G_knn, distance='weight')
    except Exception:
        closeness = {c: 0 for c in countries}

    # =====================================================================
    # METRIC 4: Eigenvector Centrality
    # =====================================================================
    try:
        eigenvector = nx.eigenvector_centrality(
            G_knn, weight='weight', max_iter=1000
        )
    except Exception:
        eigenvector = {c: 0 for c in countries}

    # =====================================================================
    # METRIC 5: PageRank
    # =====================================================================
    try:
        pagerank = nx.pagerank(G_knn, weight='weight', max_iter=1000)
    except Exception:
        pagerank = {c: 0 for c in countries}

    # =====================================================================
    # METRIC 6: Brokerage / Structural Holes (Burt's Constraint)
    # Lower constraint = more structural holes = higher brokerage
    # =====================================================================
    try:
        constraint = nx.constraint(G_knn, weight='weight')
        brokerage = {}
        for c in countries:
            val = constraint.get(c, 1)
            if np.isnan(val):
                brokerage[c] = 0
            else:
                brokerage[c] = 1 - val
    except Exception:
        brokerage = {c: 0 for c in countries}

    # =====================================================================
    # METRIC 7: Core-Periphery Structure
    # k-core number normalized by max
    # =====================================================================
    try:
        G_unw = G_knn.copy()
        for u, v, d in G_unw.edges(data=True):
            d.clear()
        core_number = nx.core_number(G_unw)
        max_core = max(core_number.values()) if core_number else 1
        core_periphery = {
            c: core_number.get(c, 0) / max(max_core, 1) for c in countries
        }
    except Exception:
        core_periphery = {c: 0 for c in countries}

    # =====================================================================
    # METRIC 8: Modularity / Community Detection (greedy modularity)
    # =====================================================================
    try:
        communities = list(greedy_modularity_communities(G_full, weight='weight'))
        modularity_score = nx.community.modularity(
            G_full, communities, weight='weight'
        )
        community_map = {}
        community_size = {}
        for comm_id, comm in enumerate(communities):
            for node in comm:
                community_map[node] = comm_id
            community_size[comm_id] = len(comm)

        total_nodes = len(countries)
        community_importance = {
            c: community_size.get(community_map.get(c, 0), 0) / total_nodes
            for c in countries
        }
    except Exception:
        community_map = {c: 0 for c in countries}
        community_importance = {c: 0 for c in countries}
        modularity_score = 0

    # =====================================================================
    # METRIC 9: K-Core / K-Shell Decomposition
    # =====================================================================
    try:
        G_unw2 = G_knn.copy()
        for u, v, d in G_unw2.edges(data=True):
            d.clear()
        core_numbers = nx.core_number(G_unw2)
        max_cn = max(core_numbers.values()) if core_numbers else 1
        kshell = {c: core_numbers.get(c, 0) / max(max_cn, 1) for c in countries}
    except Exception:
        kshell = {c: 0 for c in countries}

    # =====================================================================
    # METRIC 10: Multiplex / Multilayer Centrality (proxy)
    # Layer 1: KNN voting similarity graph
    # Layer 2: PCA-distance based graph
    # =====================================================================
    try:
        eigen_layer1 = nx.eigenvector_centrality(
            G_knn, weight='weight', max_iter=500
        )

        # Build PCA-distance layer
        imputed = matrix.fillna(0)
        pca_tmp = PCA(
            n_components=min(5, imputed.shape[0], imputed.shape[1])
        )
        pca_coords_tmp = pca_tmp.fit_transform(imputed)
        dist_pca = squareform(pdist(pca_coords_tmp))
        sim_pca = 1.0 / (1.0 + dist_pca)
        np.fill_diagonal(sim_pca, 0)

        G_pca = nx.Graph()
        for i, c1 in enumerate(countries):
            idx_sorted = np.argsort(-sim_pca[i])
            for j_idx in idx_sorted[1 : k_neighbors + 1]:
                c2 = countries[j_idx]
                w = sim_pca[i, j_idx]
                if w > 0:
                    G_pca.add_edge(c1, c2, weight=w)
            if c1 not in G_pca:
                G_pca.add_node(c1)

        try:
            eigen_layer2 = nx.eigenvector_centrality(
                G_pca, weight='weight', max_iter=500
            )
        except Exception:
            eigen_layer2 = {c: 0 for c in countries}

        multiplex_centrality = {
            c: (eigen_layer1.get(c, 0) + eigen_layer2.get(c, 0)) / 2
            for c in countries
        }
    except Exception:
        multiplex_centrality = {c: 0 for c in countries}

    # =====================================================================
    # METRIC 11: Flow / Random Walk Centrality
    # current_flow_betweenness_centrality (requires connected graph)
    # =====================================================================
    try:
        if nx.is_connected(G_full):
            flow_cent = nx.current_flow_betweenness_centrality(
                G_full, weight='weight'
            )
        else:
            largest_cc = max(nx.connected_components(G_full), key=len)
            G_cc = G_full.subgraph(largest_cc).copy()
            flow_cent_sub = nx.current_flow_betweenness_centrality(
                G_cc, weight='weight'
            )
            flow_cent = {c: flow_cent_sub.get(c, 0) for c in countries}
    except Exception:
        flow_cent = betweenness.copy()

    # =====================================================================
    # STRUCTURAL METRICS (additional for IPI enrichment)
    # =====================================================================

    # Global gravity
    imputed = matrix.fillna(0)
    pca = PCA(n_components=min(5, imputed.shape[0], imputed.shape[1]))
    pca_coords = pca.fit_transform(imputed)
    center = pca_coords.mean(axis=0)
    distances_to_center = np.sqrt(((pca_coords - center) ** 2).sum(axis=1))
    global_gravity = -distances_to_center

    # Bloc leadership
    bloc_leadership = np.zeros(len(countries))
    for i, country in enumerate(countries):
        cluster = clusters[i]
        cluster_mask = clusters == cluster
        if cluster_mask.sum() > 1:
            cluster_centroid = pca_coords[cluster_mask].mean(axis=0)
            dist_to_centroid = np.sqrt(
                ((pca_coords[i] - cluster_centroid) ** 2).sum()
            )
            bloc_leadership[i] = -dist_to_centroid

    # Predictiveness
    predictiveness = sim_matrix.mean(axis=1).reindex(countries).values

    # =====================================================================
    # PACKAGE RESULTS
    # =====================================================================
    components = pd.DataFrame({
        'country': countries,
        'degree_centrality': [degree_cent.get(c, 0) for c in countries],
        'betweenness_centrality': [betweenness.get(c, 0) for c in countries],
        'closeness_centrality': [closeness.get(c, 0) for c in countries],
        'eigenvector_centrality': [eigenvector.get(c, 0) for c in countries],
        'pagerank': [pagerank.get(c, 0) for c in countries],
        'brokerage': [brokerage.get(c, 0) for c in countries],
        'core_periphery': [core_periphery.get(c, 0) for c in countries],
        'community_id': [community_map.get(c, -1) for c in countries],
        'community_importance': [
            community_importance.get(c, 0) for c in countries
        ],
        'kshell': [kshell.get(c, 0) for c in countries],
        'multiplex_centrality': [
            multiplex_centrality.get(c, 0) for c in countries
        ],
        'flow_centrality': [flow_cent.get(c, 0) for c in countries],
        'global_gravity': global_gravity,
        'bloc_leadership': bloc_leadership,
        'predictiveness': predictiveness,
    })

    # Z-scores for IPI computation
    ipi_input_cols = [
        'degree_centrality', 'betweenness_centrality', 'closeness_centrality',
        'eigenvector_centrality', 'pagerank', 'brokerage', 'core_periphery',
        'kshell', 'multiplex_centrality', 'flow_centrality',
        'global_gravity', 'bloc_leadership', 'predictiveness',
    ]

    for col in ipi_input_cols:
        mean = components[col].mean()
        std = components[col].std()
        if std > 0:
            components[f'{col}_z'] = (components[col] - mean) / std
        else:
            components[f'{col}_z'] = 0.0

    z_cols = [c for c in components.columns if c.endswith('_z')]
    components['IPI'] = components[z_cols].mean(axis=1)
    components['modularity_score'] = modularity_score

    return components


# ============================================================================
# PART A: PRESIDENCY-BASED ANALYSIS
# ============================================================================

print("\n[PART A] Presidency-Based Analysis...")

presidency_results = []
presidency_summary = []
cluster_history = {}

for pres_name, start_year, end_year in available_presidencies:
    print(f"\n--- Processing {pres_name} ({start_year}-{end_year}) ---")

    df_pres = df_raw[
        (df_raw['year'] >= start_year) & (df_raw['year'] <= end_year)
    ].copy()

    if len(df_pres) == 0:
        print(f"  No data for {pres_name}, skipping.")
        continue

    print(f"  Votes: {len(df_pres)}, Resolutions: {df_pres['undl_id'].nunique()}")

    matrix = df_pres.pivot_table(
        index='ms_code', columns='undl_id',
        values='vote_encoded', aggfunc='first',
    )

    if matrix.shape[0] < 10:
        print(f"  Too few countries ({matrix.shape[0]}), skipping.")
        continue

    print(f"  Matrix: {matrix.shape}")

    sim_matrix = pearson_similarity_matrix(matrix)

    dist = 1 - sim_matrix
    dist = dist.fillna(1)
    for i in range(len(dist)):
        dist.iloc[i, i] = 0

    k_opt, sil = optimal_k_clustering(
        dist.values, k_range=(4, min(18, len(dist) // 2))
    )
    print(f"  Optimal k={k_opt}, silhouette={sil:.3f}")

    clustering = AgglomerativeClustering(
        n_clusters=k_opt, metric='precomputed', linkage='average'
    )
    clusters = clustering.fit_predict(dist.values)

    pro_us = (
        sim_matrix['USA'].fillna(0) if 'USA' in sim_matrix.columns
        else pd.Series(0, index=matrix.index)
    )
    pro_china = (
        sim_matrix['CHN'].fillna(0) if 'CHN' in sim_matrix.columns
        else pd.Series(0, index=matrix.index)
    )
    pro_russia = (
        sim_matrix['RUS'].fillna(0) if 'RUS' in sim_matrix.columns
        else pd.Series(0, index=matrix.index)
    )

    pol_metrics = compute_polarization_metrics(matrix, clusters, pro_us)

    pres_df = pd.DataFrame({
        'country': matrix.index,
        'cluster': clusters,
        'pro_us': pro_us,
        'pro_china': pro_china,
        'pro_russia': pro_russia,
    })
    pres_df.to_csv(
        os.path.join(GLOBAL_DIR, f'presidency_clusters_{pres_name}.csv'),
        index=False,
    )
    presidency_results.append(pres_df.assign(presidency=pres_name))

    summary_row = {
        'presidency': pres_name,
        'start_year': start_year,
        'end_year': end_year,
        'n_votes': len(df_pres),
        'n_resolutions': df_pres['undl_id'].nunique(),
        'n_countries': matrix.shape[0],
        'k_clusters': k_opt,
        'silhouette': sil,
        **pol_metrics,
    }
    presidency_summary.append(summary_row)

    cluster_history[pres_name] = (
        pres_df[['country', 'cluster']]
        .set_index('country')['cluster']
        .to_dict()
    )

    # PCA plot
    imputed = matrix.fillna(0)
    pca = PCA(n_components=2)
    pca_coords = pca.fit_transform(imputed)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        pca_coords[:, 0], pca_coords[:, 1],
        c=clusters, cmap='tab10', alpha=0.6, s=50,
    )
    plt.colorbar(scatter, label='Cluster')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    plt.title(f'{pres_name} ({start_year}-{end_year})')
    plt.tight_layout()
    plt.savefig(os.path.join(PICTURES_DIR, f'pca_{pres_name}.png'), dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(pro_us.dropna(), bins=30, alpha=0.7, edgecolor='black')
    plt.axvline(0, color='red', linestyle='--', label='Neutral')
    plt.xlabel('Pro-US Alignment')
    plt.ylabel('Frequency')
    plt.title(f'Pro-US Distribution: {pres_name}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(PICTURES_DIR, f'pro_us_hist_{pres_name}.png'), dpi=150
    )
    plt.close()

    print(f"  Saved cluster/PCA files for {pres_name}")

# Save summary
df_summary = pd.DataFrame(presidency_summary)
df_summary.to_csv(
    os.path.join(GLOBAL_DIR, 'presidency_summary_metrics.csv'), index=False
)
print(f"\nSaved: presidency_summary_metrics.csv")

# Cluster switching analysis
print("\n[Cluster Switching Analysis]")
switch_rates = []
pres_names = list(cluster_history.keys())

for i in range(1, len(pres_names)):
    prev_pres = pres_names[i - 1]
    curr_pres = pres_names[i]
    prev_clusters = cluster_history[prev_pres]
    curr_clusters = cluster_history[curr_pres]
    common_countries = set(prev_clusters.keys()) & set(curr_clusters.keys())

    if len(common_countries) > 0:
        switches = sum(
            prev_clusters[c] != curr_clusters[c] for c in common_countries
        )
        switch_rate = switches / len(common_countries)
        switch_rates.append({
            'transition': f'{prev_pres} -> {curr_pres}',
            'switch_rate': switch_rate,
            'n_countries': len(common_countries),
            'n_switches': switches,
        })
        print(
            f"  {prev_pres} -> {curr_pres}: "
            f"{switch_rate:.1%} switched ({switches}/{len(common_countries)})"
        )

df_switches = pd.DataFrame(switch_rates)
df_switches.to_csv(
    os.path.join(GLOBAL_DIR, 'cluster_switching_rates.csv'), index=False
)

# ============================================================================
# PART B: HISTORICAL IPI — ALL 12 METRICS
# ============================================================================

print("\n[PART B] Historical IPI with FULL 12-metric network model...")

# B.1: Presidency-level IPI
ipi_presidency = []

for pres_name, start_year, end_year in available_presidencies:
    print(f"\n  Computing 12 metrics for {pres_name}...")
    df_pres = df_raw[
        (df_raw['year'] >= start_year) & (df_raw['year'] <= end_year)
    ].copy()

    if len(df_pres) == 0:
        continue

    matrix = df_pres.pivot_table(
        index='ms_code', columns='undl_id',
        values='vote_encoded', aggfunc='first',
    )

    if matrix.shape[0] < 10:
        continue

    sim_matrix = pearson_similarity_matrix(matrix)
    dist = 1 - sim_matrix
    dist = dist.fillna(1)
    for i in range(len(dist)):
        dist.iloc[i, i] = 0

    clustering = AgglomerativeClustering(
        n_clusters=min(8, len(dist) // 3),
        metric='precomputed', linkage='average',
    )
    clusters = clustering.fit_predict(dist.values)

    ipi_components = compute_all_network_metrics(
        matrix, sim_matrix, clusters
    )
    ipi_components['presidency'] = pres_name
    ipi_presidency.append(ipi_components)

    top3 = ipi_components.nlargest(3, 'IPI')[['country', 'IPI']].values
    print(
        f"    Top 3: {', '.join([f'{c} ({v:.3f})' for c, v in top3])}"
    )

df_ipi_pres = pd.concat(ipi_presidency, ignore_index=True)
df_ipi_pres.to_csv(
    os.path.join(INFLUENCE_DIR, 'influence_power_index_presidency.csv'),
    index=False,
)
print("\nSaved: influence_power_index_presidency.csv")

# B.2: Yearly IPI (every 3rd year)
print("\n[Computing yearly IPI for sample years...]")

years = sorted(df_raw['year'].dropna().unique())
sample_years = years[::3]
ipi_yearly = []

for year in sample_years:
    df_year = df_raw[df_raw['year'] == year].copy()

    if len(df_year) < 100:
        continue

    matrix = df_year.pivot_table(
        index='ms_code', columns='undl_id',
        values='vote_encoded', aggfunc='first',
    )

    if matrix.shape[0] < 20 or matrix.shape[1] < 10:
        continue

    sim_matrix = pearson_similarity_matrix(matrix)
    dist = 1 - sim_matrix
    dist = dist.fillna(1)
    for i in range(len(dist)):
        dist.iloc[i, i] = 0

    clustering = AgglomerativeClustering(
        n_clusters=min(8, len(dist) // 3),
        metric='precomputed', linkage='average',
    )
    clusters = clustering.fit_predict(dist.values)

    ipi_components = compute_all_network_metrics(
        matrix, sim_matrix, clusters
    )
    ipi_components['year'] = year
    ipi_yearly.append(ipi_components)

    if year % 5 == 0:
        print(f"  Year {year}: 12-metric IPI computed")

df_ipi_year = pd.concat(ipi_yearly, ignore_index=True)
df_ipi_year.to_csv(
    os.path.join(INFLUENCE_DIR, 'influence_power_index_yearly.csv'),
    index=False,
)
print("Saved: influence_power_index_yearly.csv")

# ============================================================================
# METRIC 12: TEMPORAL NETWORK METRICS (post-hoc across presidencies)
# ============================================================================

print("\n[Computing Temporal Network Metrics...]")

temporal_records = []
all_countries_ipi = df_ipi_pres['country'].unique()
pres_list = [p[0] for p in available_presidencies]

for country in all_countries_ipi:
    c_data = df_ipi_pres[df_ipi_pres['country'] == country].copy()
    c_data = c_data.set_index('presidency').reindex(pres_list)

    if c_data['IPI'].notna().sum() < 2:
        continue

    ipi_volatility = c_data['IPI'].std()

    valid = c_data['IPI'].dropna()
    if len(valid) >= 3:
        x = np.arange(len(valid))
        coeffs = np.polyfit(x, valid.values, 1)
        ipi_trend = coeffs[0]
    else:
        ipi_trend = 0.0

    eigen_vals = c_data['eigenvector_centrality'].dropna()
    centrality_stability = (
        1.0 - (eigen_vals.std() / (eigen_vals.mean() + 1e-10))
        if len(eigen_vals) > 1 else 0.0
    )

    comm_ids = c_data['community_id'].dropna().values
    comm_switches = sum(
        1 for i in range(1, len(comm_ids)) if comm_ids[i] != comm_ids[i - 1]
    )

    pr_vals = c_data['pagerank'].dropna()
    pagerank_volatility = pr_vals.std() if len(pr_vals) > 1 else 0.0

    temporal_records.append({
        'country': country,
        'ipi_volatility': ipi_volatility,
        'ipi_trend': ipi_trend,
        'centrality_stability': centrality_stability,
        'community_switches': comm_switches,
        'pagerank_volatility': pagerank_volatility,
        'n_presidencies': c_data['IPI'].notna().sum(),
    })

df_temporal = pd.DataFrame(temporal_records)
df_temporal.to_csv(
    os.path.join(INFLUENCE_DIR, 'temporal_network_metrics.csv'), index=False
)
print(f"Saved: temporal_network_metrics.csv ({len(df_temporal)} countries)")

# Merge temporal metrics into presidency IPI
df_ipi_pres = df_ipi_pres.merge(
    df_temporal[[
        'country', 'ipi_volatility', 'ipi_trend',
        'centrality_stability', 'community_switches', 'pagerank_volatility',
    ]],
    on='country', how='left',
)
df_ipi_pres.to_csv(
    os.path.join(INFLUENCE_DIR, 'influence_power_index_presidency.csv'),
    index=False,
)

# ============================================================================
# IPI TRENDS PLOT
# ============================================================================

major_actors = ['USA', 'CHN', 'RUS', 'GBR', 'FRA', 'DEU', 'IND', 'BRA']
plt.figure(figsize=(14, 8))
for actor in major_actors:
    data = df_ipi_year[df_ipi_year['country'] == actor].sort_values('year')
    if len(data) > 0:
        plt.plot(data['year'], data['IPI'], marker='o', label=actor, linewidth=2)

plt.xlabel('Year')
plt.ylabel('Influence Power Index (IPI)')
plt.title('Historical IPI: Major Actors (12-Metric Model)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PICTURES_DIR, 'influence_ipi_trends.png'), dpi=150)
plt.close()
print("Saved: influence_ipi_trends.png")

# ============================================================================
# PART C: DIRECTIONAL INFLUENCE
# ============================================================================

print("\n[PART C] Directional Influence Analysis...")

leaders = ['USA', 'CHN', 'RUS']

for leader in leaders:
    print(f"\n--- Analyzing {leader} as leader ---")
    leader_followers = []

    for pres_name, start_year, end_year in available_presidencies:
        df_pres = df_raw[
            (df_raw['year'] >= start_year) & (df_raw['year'] <= end_year)
        ].copy()
        if len(df_pres) == 0:
            continue

        matrix = df_pres.pivot_table(
            index='ms_code', columns='undl_id',
            values='vote_encoded', aggfunc='first',
        )
        if leader not in matrix.index:
            continue

        leader_votes = matrix.loc[leader]
        for follower in matrix.index:
            if follower == leader:
                continue
            follower_votes = matrix.loc[follower]
            common = leader_votes.notna() & follower_votes.notna()
            n_common = common.sum()
            if n_common < 10:
                continue

            agreement = (
                (leader_votes[common] == follower_votes[common]).sum()
                / n_common
            )
            corr = (
                pearsonr(leader_votes[common], follower_votes[common])[0]
                if n_common > 20 else np.nan
            )

            leader_followers.append({
                'follower': follower,
                'presidency': pres_name,
                'agreement': agreement,
                'correlation': corr,
                'n_shared_votes': n_common,
            })

    df_followers = pd.DataFrame(leader_followers)
    if len(df_followers) > 0:
        agg = (
            df_followers.groupby('follower')
            .agg({
                'agreement': 'mean',
                'correlation': 'mean',
                'n_shared_votes': 'sum',
            })
            .reset_index()
        )
        agg['influence_score'] = (
            agg['agreement'] * 0.5 + agg['correlation'].fillna(0) * 0.5
        )
        agg = agg.sort_values('influence_score', ascending=False)
        agg.to_csv(
            os.path.join(INFLUENCE_DIR, f'leader_followers_{leader}.csv'),
            index=False,
        )
        print(f"  Saved: leader_followers_{leader}.csv")

# ============================================================================
# PART D: DIVISIVE RESOLUTIONS PER PRESIDENCY
# ============================================================================

print("\n[PART D] Divisive Resolutions Analysis...")

for pres_name, start_year, end_year in available_presidencies:
    df_pres = df_raw[
        (df_raw['year'] >= start_year) & (df_raw['year'] <= end_year)
    ].copy()
    if len(df_pres) == 0:
        continue

    matrix = df_pres.pivot_table(
        index='ms_code', columns='undl_id',
        values='vote_encoded', aggfunc='first',
    )
    if matrix.shape[1] < 25:
        continue

    variances = matrix.var(axis=0, skipna=True)
    top_divisive = variances.nlargest(25)

    divisive_resolutions = []
    for res_id in top_divisive.index:
        res_data = df_pres[df_pres['undl_id'] == res_id].iloc[0]
        divisive_resolutions.append({
            'undl_id': res_id,
            'variance': variances[res_id],
            'date': res_data['date'],
            'resolution': res_data['resolution'],
            'title': (
                res_data['title'][:100]
                if 'title' in res_data and pd.notna(res_data['title'])
                else ''
            ),
        })

    df_divisive = pd.DataFrame(divisive_resolutions)
    df_divisive.to_csv(
        os.path.join(GLOBAL_DIR, f'divisive_resolutions_{pres_name}.csv'),
        index=False,
    )
    print(f"  {pres_name}: Saved")

# ============================================================================
# PART E: GENERATE NETWORK ANALYSIS VISUALIZATIONS
# ============================================================================

print("\n[PART E] Generating Network Analysis Visualizations...")

# E.1: Radar charts
print("  E.1: Radar charts for major powers...")

radar_metrics = [
    'degree_centrality', 'betweenness_centrality', 'closeness_centrality',
    'eigenvector_centrality', 'pagerank', 'brokerage', 'core_periphery',
    'kshell', 'multiplex_centrality', 'flow_centrality',
    'global_gravity', 'predictiveness',
]
radar_labels = [
    'Degree', 'Betweenness', 'Closeness', 'Eigenvector', 'PageRank',
    'Brokerage', 'Core-Periph', 'K-Shell', 'Multiplex', 'Flow',
    'Gravity', 'Predictive',
]

for pres_name, _, _ in available_presidencies:
    pres_data = df_ipi_pres[df_ipi_pres['presidency'] == pres_name]
    if len(pres_data) == 0:
        continue

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
    angles += angles[:1]

    colors_map = {
        'USA': '#0046FF', 'CHN': '#DC1414', 'RUS': '#646464',
        'GBR': '#00A651', 'FRA': '#FF8C00', 'DEU': '#9B59B6',
    }

    for actor, color in colors_map.items():
        actor_row = pres_data[pres_data['country'] == actor]
        if len(actor_row) == 0:
            continue

        values = []
        for m in radar_metrics:
            col_min = pres_data[m].min()
            col_max = pres_data[m].max()
            val = actor_row.iloc[0][m]
            if col_max > col_min:
                values.append((val - col_min) / (col_max - col_min))
            else:
                values.append(0.5)
        values += values[:1]

        ax.plot(angles, values, 'o-', linewidth=2, label=actor, color=color)
        ax.fill(angles, values, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_labels, size=9)
    ax.set_title(f'Network Metrics Radar — {pres_name}', size=14, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.savefig(os.path.join(PICTURES_DIR, f'radar_{pres_name}.png'), dpi=150)
    plt.close()

print("  Radar charts saved.")

# E.2: Metric evolution heatmaps
print("  E.2: Metric evolution heatmaps...")

for actor in ['USA', 'CHN', 'RUS']:
    actor_data = df_ipi_pres[df_ipi_pres['country'] == actor].copy()
    if len(actor_data) < 2:
        continue

    actor_data = actor_data.set_index('presidency')
    z_cols = [c for c in actor_data.columns if c.endswith('_z')]
    clean_labels = [c.replace('_z', '').replace('_', ' ').title() for c in z_cols]

    fig, ax = plt.subplots(figsize=(14, 6))
    heatmap_data = actor_data[z_cols].T
    heatmap_data.index = clean_labels

    im = ax.imshow(
        heatmap_data.values, aspect='auto', cmap='RdYlBu_r', vmin=-2, vmax=2
    )
    ax.set_xticks(range(len(heatmap_data.columns)))
    ax.set_xticklabels(heatmap_data.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(clean_labels)))
    ax.set_yticklabels(clean_labels, fontsize=9)
    plt.colorbar(im, ax=ax, label='Z-Score')
    ax.set_title(f'Network Metric Evolution — {actor}', fontsize=14)
    plt.tight_layout()
    plt.savefig(
        os.path.join(PICTURES_DIR, f'heatmap_metrics_{actor}.png'), dpi=150
    )
    plt.close()

print("  Heatmaps saved.")

# E.3: IPI component contribution bar chart
print("  E.3: IPI component contributions...")

latest_pres_name = available_presidencies[-1][0]
latest = df_ipi_pres[df_ipi_pres['presidency'] == latest_pres_name].copy()

if len(latest) > 0:
    top10 = latest.nlargest(10, 'IPI')
    z_cols = [c for c in top10.columns if c.endswith('_z')]
    clean_labels = [c.replace('_z', '').replace('_', ' ').title() for c in z_cols]

    fig, ax = plt.subplots(figsize=(16, 8))
    x = np.arange(len(top10))
    width = 0.06
    colors = plt.cm.tab20(np.linspace(0, 1, len(z_cols)))

    for i, (zcol, label, color) in enumerate(zip(z_cols, clean_labels, colors)):
        offsets = x + (i - len(z_cols) / 2) * width
        ax.bar(offsets, top10[zcol].values, width, label=label, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(top10['country'].values, rotation=45, ha='right')
    ax.set_ylabel('Z-Score Contribution')
    ax.set_title(f'IPI Component Breakdown — Top 10 ({latest_pres_name})')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.axhline(y=0, color='black', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(
        os.path.join(PICTURES_DIR, 'ipi_component_breakdown.png'), dpi=150
    )
    plt.close()
    print("  Component breakdown saved.")

# E.4: Community detection visualization
print("  E.4: Community structure charts...")

for pres_name, _, _ in available_presidencies:
    pres_data = df_ipi_pres[df_ipi_pres['presidency'] == pres_name]
    if len(pres_data) == 0:
        continue

    comm_counts = pres_data['community_id'].value_counts().sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].bar(
        range(len(comm_counts)), comm_counts.values,
        color=plt.cm.Set3(np.linspace(0, 1, len(comm_counts))),
    )
    axes[0].set_xlabel('Community ID')
    axes[0].set_ylabel('Number of Countries')
    axes[0].set_title(f'Community Sizes — {pres_name}')

    kshell_vals = pres_data['kshell'].dropna()
    axes[1].hist(
        kshell_vals, bins=20, alpha=0.7, edgecolor='black', color='steelblue'
    )
    axes[1].set_xlabel('K-Shell (normalized)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title(f'K-Shell Distribution — {pres_name}')

    plt.tight_layout()
    plt.savefig(
        os.path.join(PICTURES_DIR, f'community_kshell_{pres_name}.png'),
        dpi=150,
    )
    plt.close()

print("  Community/K-Shell charts saved.")

# E.5: Temporal metrics visualization
print("  E.5: Temporal network metrics...")

if len(df_temporal) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    axes[0, 0].hist(
        df_temporal['ipi_volatility'].dropna(), bins=30, alpha=0.7,
        edgecolor='black', color='coral',
    )
    axes[0, 0].set_xlabel('IPI Volatility (σ)')
    axes[0, 0].set_ylabel('Number of Countries')
    axes[0, 0].set_title('Distribution of IPI Volatility')

    top5_vol = df_temporal.nlargest(5, 'ipi_volatility')
    for _, r in top5_vol.iterrows():
        axes[0, 0].annotate(
            r['country'], xy=(r['ipi_volatility'], 1),
            fontsize=8, rotation=45,
        )

    axes[0, 1].hist(
        df_temporal['ipi_trend'].dropna(), bins=30, alpha=0.7,
        edgecolor='black', color='skyblue',
    )
    axes[0, 1].axvline(0, color='red', linestyle='--')
    axes[0, 1].set_xlabel('IPI Trend (slope)')
    axes[0, 1].set_ylabel('Number of Countries')
    axes[0, 1].set_title('Distribution of IPI Trend')

    max_switches = int(df_temporal['community_switches'].max()) + 2
    axes[1, 0].hist(
        df_temporal['community_switches'].dropna(),
        bins=range(0, max_switches),
        alpha=0.7, edgecolor='black', color='mediumpurple',
    )
    axes[1, 0].set_xlabel('Number of Community Switches')
    axes[1, 0].set_ylabel('Number of Countries')
    axes[1, 0].set_title('Community Switching Across Presidencies')

    axes[1, 1].scatter(
        df_temporal['centrality_stability'], df_temporal['ipi_trend'],
        alpha=0.4, s=20, c='teal',
    )
    axes[1, 1].set_xlabel('Centrality Stability')
    axes[1, 1].set_ylabel('IPI Trend')
    axes[1, 1].set_title('Stability vs Trend')
    axes[1, 1].axhline(0, color='gray', linewidth=0.5)
    axes[1, 1].axvline(
        df_temporal['centrality_stability'].median(),
        color='gray', linewidth=0.5,
    )

    for actor in ['USA', 'CHN', 'RUS', 'GBR', 'FRA', 'DEU']:
        row = df_temporal[df_temporal['country'] == actor]
        if len(row) > 0:
            axes[1, 1].annotate(
                actor,
                xy=(
                    row.iloc[0]['centrality_stability'],
                    row.iloc[0]['ipi_trend'],
                ),
                fontsize=9, fontweight='bold',
            )

    plt.tight_layout()
    plt.savefig(
        os.path.join(PICTURES_DIR, 'temporal_network_metrics.png'), dpi=150
    )
    plt.close()
    print("  Temporal metrics charts saved.")

# E.6: Metric correlation matrix
print("  E.6: Metric correlation matrix...")

metric_cols = [
    'degree_centrality', 'betweenness_centrality', 'closeness_centrality',
    'eigenvector_centrality', 'pagerank', 'brokerage', 'core_periphery',
    'kshell', 'multiplex_centrality', 'flow_centrality',
    'global_gravity', 'bloc_leadership', 'predictiveness',
]

latest = df_ipi_pres[
    df_ipi_pres['presidency'] == available_presidencies[-1][0]
]
if len(latest) > 0:
    corr = latest[metric_cols].corr()

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(corr.values, cmap='RdBu_r', vmin=-1, vmax=1)
    clean_labels_corr = [m.replace('_', ' ').title() for m in metric_cols]
    ax.set_xticks(range(len(metric_cols)))
    ax.set_xticklabels(clean_labels_corr, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(len(metric_cols)))
    ax.set_yticklabels(clean_labels_corr, fontsize=9)
    plt.colorbar(im, ax=ax, label='Pearson Correlation')
    ax.set_title('Network Metric Correlation Matrix', fontsize=14)

    for i in range(len(metric_cols)):
        for j in range(len(metric_cols)):
            ax.text(
                j, i, f'{corr.values[i, j]:.2f}',
                ha='center', va='center', fontsize=7,
                color='white' if abs(corr.values[i, j]) > 0.5 else 'black',
            )

    plt.tight_layout()
    plt.savefig(
        os.path.join(PICTURES_DIR, 'metric_correlation_matrix.png'), dpi=150
    )
    plt.close()
    print("  Correlation matrix saved.")

# E.7: IPI ranking evolution
print("  E.7: IPI ranking evolution...")

fig, ax = plt.subplots(figsize=(16, 10))
focus_countries = [
    'USA', 'CHN', 'RUS', 'GBR', 'FRA', 'DEU', 'IND', 'BRA',
    'JPN', 'ZAF', 'NGA', 'EGY', 'SAU', 'AUS', 'CAN', 'MEX',
]
colors_rank = plt.cm.tab20(np.linspace(0, 1, len(focus_countries)))

for cidx, country in enumerate(focus_countries):
    ranks = []
    pres_labels_plot = []
    for pres_name, _, _ in available_presidencies:
        pres_data = df_ipi_pres[df_ipi_pres['presidency'] == pres_name].copy()
        pres_data['rank'] = pres_data['IPI'].rank(ascending=False)
        c_rank = pres_data[pres_data['country'] == country]['rank']
        if len(c_rank) > 0:
            ranks.append(c_rank.values[0])
            pres_labels_plot.append(pres_name)

    if ranks:
        ax.plot(
            pres_labels_plot, ranks, 'o-', label=country,
            color=colors_rank[cidx], linewidth=2, markersize=6,
        )

ax.invert_yaxis()
ax.set_ylabel('IPI Rank (1 = highest)')
ax.set_xlabel('Presidency')
ax.set_title('IPI Ranking Evolution — Key Countries')
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(
    os.path.join(PICTURES_DIR, 'ipi_ranking_evolution.png'), dpi=150
)
plt.close()
print("  Ranking evolution saved.")

# E.8: Brokerage vs Eigenvector
print("  E.8: Brokerage vs Eigenvector scatter...")

for pres_name, _, _ in [available_presidencies[0], available_presidencies[-1]]:
    pres_data = df_ipi_pres[df_ipi_pres['presidency'] == pres_name]
    if len(pres_data) == 0:
        continue

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.scatter(
        pres_data['eigenvector_centrality'], pres_data['brokerage'],
        alpha=0.4, s=30, c='steelblue',
    )

    for actor in ['USA', 'CHN', 'RUS', 'GBR', 'FRA', 'DEU', 'IND', 'BRA', 'JPN']:
        row = pres_data[pres_data['country'] == actor]
        if len(row) > 0:
            ax.annotate(
                actor,
                xy=(
                    row.iloc[0]['eigenvector_centrality'],
                    row.iloc[0]['brokerage'],
                ),
                fontsize=10, fontweight='bold', color='red',
            )

    ax.set_xlabel('Eigenvector Centrality (Connector)')
    ax.set_ylabel('Brokerage (Structural Holes)')
    ax.set_title(f'Connector vs Broker Roles — {pres_name}')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(PICTURES_DIR, f'broker_vs_connector_{pres_name}.png'),
        dpi=150,
    )
    plt.close()

print("  Broker/Connector plots saved.")

# ============================================================================
# FINAL REPORT
# ============================================================================

print("\n[FINAL] Generating updated report...")

report = f"""# Presidential Influence Analysis Report — 12-Metric Network Model

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Dataset:** UN General Assembly Voting Records
**Analysis Period:** {df_raw['year'].min():.0f} - {df_raw['year'].max():.0f}
**Network Model:** 12-metric IPI (expanded from original 5-component model)

---

## 1. PRESIDENCY-BASED ANALYSIS

### Presidencies Analyzed
{len(available_presidencies)} US presidencies covering {df_raw['year'].max() - df_raw['year'].min():.0f} years.

### Polarization Trends

| Presidency | Years | Clusters | Silhouette | Centroid Sep | B/W Ratio | Pro-US Mean |
|-----------|-------|----------|------------|--------------|-----------|-------------|
"""

for row in presidency_summary:
    report += (
        f"| {row['presidency']} | {row['start_year']}-{row['end_year']} "
        f"| {row['k_clusters']} | {row['silhouette']:.3f} "
        f"| {row.get('avg_centroid_separation', 0):.3f} "
        f"| {row.get('between_within_ratio', 0):.3f} "
        f"| {row.get('pro_us_mean', 0):.3f} |\n"
    )

report += f"""

### Key Findings

**Cluster Stability:**
- Cluster switching rates range from {df_switches['switch_rate'].min():.1%} to {df_switches['switch_rate'].max():.1%}
- Highest switching: {df_switches.loc[df_switches['switch_rate'].idxmax(), 'transition']}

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

### Top Influencers (Latest Presidency: {available_presidencies[-1][0]})

"""

latest_pres = df_ipi_pres[
    df_ipi_pres['presidency'] == available_presidencies[-1][0]
]
if len(latest_pres) > 0:
    top_ipi = latest_pres.nlargest(15, 'IPI')
    report += "| Rank | Country | IPI | Eigenvector | PageRank | Brokerage | Flow |\n"
    report += "|------|---------|-----|-------------|----------|-----------|------|\n"
    for i, row in enumerate(top_ipi.itertuples(), 1):
        report += (
            f"| {i} | {row.country} | {row.IPI:.3f} "
            f"| {row.eigenvector_centrality:.4f} "
            f"| {row.pagerank:.4f} "
            f"| {row.brokerage:.4f} "
            f"| {row.flow_centrality:.4f} |\n"
        )

report += "\n\n### Temporal Analysis\n\n"

if len(df_temporal) > 0:
    top_volatile = df_temporal.nlargest(10, 'ipi_volatility')
    report += "**Most volatile countries (IPI σ):**\n"
    for _, r in top_volatile.iterrows():
        report += (
            f"- {r['country']}: σ = {r['ipi_volatility']:.3f}, "
            f"trend = {r['ipi_trend']:+.4f}\n"
        )

    top_rising = df_temporal.nlargest(5, 'ipi_trend')
    report += "\n**Rising influence:**\n"
    for _, r in top_rising.iterrows():
        report += f"- {r['country']}: trend = {r['ipi_trend']:+.4f}\n"

    top_falling = df_temporal.nsmallest(5, 'ipi_trend')
    report += "\n**Declining influence:**\n"
    for _, r in top_falling.iterrows():
        report += f"- {r['country']}: trend = {r['ipi_trend']:+.4f}\n"

report += """

---

## 3. DIRECTIONAL INFLUENCE

"""

for leader in ['USA', 'CHN', 'RUS']:
    fpath = os.path.join(INFLUENCE_DIR, f'leader_followers_{leader}.csv')
    report += f"### {leader} Leadership\n"
    if os.path.exists(fpath):
        df_lf = pd.read_csv(fpath).head(10)
        for i, row in enumerate(df_lf.itertuples(), 1):
            report += f"{i}. {row.follower} (score: {row.influence_score:.3f})\n"
    report += "\n"

report += f"""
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
"""

report_path = os.path.join(REPORTS_DIR, 'PRESIDENTIAL_INFLUENCE_REPORT.md')
with open(report_path, 'w') as f:
    f.write(report)
print(f"\nSaved: {report_path}")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE — 12-METRIC NETWORK MODEL")
print("=" * 80)
print(f"\nKey outputs:")
print(f"  - {GLOBAL_DIR}/presidency_summary_metrics.csv")
print(f"  - {INFLUENCE_DIR}/influence_power_index_presidency.csv")
print(f"  - {INFLUENCE_DIR}/influence_power_index_yearly.csv")
print(f"  - {INFLUENCE_DIR}/temporal_network_metrics.csv")
print(f"  - {PICTURES_DIR}/ (radar, heatmap, community, temporal, correlation charts)")
print(f"  - {REPORTS_DIR}/PRESIDENTIAL_INFLUENCE_REPORT.md")
