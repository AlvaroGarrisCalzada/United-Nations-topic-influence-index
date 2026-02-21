"""
Interactive World Map: UN Voting Alignment with USA, China, Russia
By Presidency Period

Colors:
  - USA  → Blue  (rgb scale)
  - China → Red   (rgb scale)
  - Russia → Grey (rgb scale)

Intensity is proportional to alignment/agreement score.
Countries are colored by whichever power they most align with.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import json
import os

BASE_DIR = '/Users/alvarogarriscalzada/Desktop/Quant Analysis/UN'
os.chdir(BASE_DIR)

# ── Presidency definitions (ordered) ─────────────────────────────────────────
presidencies = [
    ('Reagan',   '1981-1988'),
    ('Bush_Sr',  '1989-1992'),
    ('Clinton',  '1993-2000'),
    ('Bush_Jr',  '2001-2008'),
    ('Obama',    '2009-2016'),
    ('Trump_I',  '2017-2020'),
    ('Biden',    '2021-2024'),
    ('Trump_II', '2025-present'),
]

# ── Also load IPI per presidency for the influence score ─────────────────────
ipi_path = os.path.join(BASE_DIR, 'data', 'influence', 'influence_power_index_presidency.csv')
if not os.path.exists(ipi_path):
    ipi_path = os.path.join(BASE_DIR, 'influence_power_index_presidency.csv')
df_ipi = pd.read_csv(ipi_path)

# ── Load & merge all presidency cluster files ────────────────────────────────
frames = []
for pres_name, pres_label in presidencies:
    fpath = os.path.join(BASE_DIR, 'data', 'global_analysis', f'presidency_clusters_{pres_name}.csv')
    if not os.path.exists(fpath):
        fpath = f'presidency_clusters_{pres_name}.csv'
    if os.path.exists(fpath):
        tmp = pd.read_csv(fpath)
        tmp['presidency'] = pres_name
        tmp['presidency_label'] = f'{pres_name.replace("_", " ")} ({pres_label})'
        frames.append(tmp)

df = pd.concat(frames, ignore_index=True)

# Merge IPI scores + network metrics
ipi_cols = ['country', 'presidency', 'IPI']
for extra in ['pagerank', 'eigenvector_centrality', 'brokerage', 'flow_centrality', 'community_id']:
    if extra in df_ipi.columns:
        ipi_cols.append(extra)
df = df.merge(
    df_ipi[ipi_cols],
    on=['country', 'presidency'],
    how='left'
)

print(f"Loaded {len(df)} country-presidency records across {df['presidency'].nunique()} presidencies")
print(f"Columns: {list(df.columns)}")

# ── ISO-3 → Country name mapping via pycountry ──────────────────────────────
import pycountry

def iso3_to_name(code):
    """Convert ISO-3166-1 alpha-3 to country name."""
    # Handle special/historical codes
    special = {
        'CSK': 'Czechoslovakia', 'DDR': 'East Germany', 'YUG': 'Yugoslavia',
        'SCG': 'Serbia and Montenegro', 'SUN': 'Soviet Union', 'XKX': 'Kosovo',
        'FSM': 'Micronesia', 'PRK': "North Korea", 'KOR': 'South Korea',
        'LAO': 'Laos', 'PSE': 'Palestine', 'TWN': 'Taiwan',
        'TLS': 'Timor-Leste', 'COD': 'DR Congo', 'MKD': 'North Macedonia',
    }
    if code in special:
        return special[code]
    try:
        return pycountry.countries.get(alpha_3=code).name
    except:
        return code

df['country_name'] = df['country'].apply(iso3_to_name)


# ── Compute dominant power & color for each row ─────────────────────────────
def compute_color_and_scores(row):
    """
    For each country-presidency, determine which power the country aligns 
    most with and compute an RGB color with intensity.
    
    Strategy:
    - pro_us, pro_china, pro_russia are correlation-style scores
    - We take the maximum absolute alignment to determine the dominant power
    - Intensity = how strongly aligned (0 = neutral, 1 = max)
    
    Color mapping:
      USA   → Blue   (0, 70, 255)
      China → Red    (220, 20, 20)  
      Russia → Grey  (100, 100, 100)
    """
    us = row['pro_us']
    cn = row['pro_china']
    ru = row['pro_russia']
    
    # Build scores dict (higher = more aligned with that power)
    scores = {'USA': us, 'China': cn, 'Russia': ru}
    
    # Determine dominant power by highest score
    dominant = max(scores, key=lambda k: scores[k])
    dominant_score = scores[dominant]
    
    # Compute intensity (scale 0-1) based on the dominant score
    # Scores typically range from about -0.6 to +0.6
    # Map to 0.15 (minimum visibility) to 1.0
    intensity = np.clip(abs(dominant_score), 0, 0.8) / 0.8
    intensity = 0.15 + 0.85 * intensity
    
    # Base colors
    if dominant == 'USA':
        r, g, b = int(230 * (1 - intensity)), int(230 * (1 - intensity)), int(50 + 205 * intensity)
        hex_color = f'rgb({r},{g},{b})'
        label = 'USA-aligned'
    elif dominant == 'China':
        r, g, b = int(50 + 200 * intensity), int(230 * (1 - intensity)), int(230 * (1 - intensity))
        hex_color = f'rgb({r},{g},{b})'
        label = 'China-aligned'
    else:  # Russia
        base = int(200 * (1 - intensity * 0.7))
        r, g, b = base, base, base
        hex_color = f'rgb({r},{g},{b})'
        label = 'Russia-aligned'
    
    return pd.Series({
        'dominant_power': dominant,
        'dominant_score': dominant_score,
        'intensity': intensity,
        'color': hex_color,
        'alignment_label': label,
        'score_us': us,
        'score_cn': cn,
        'score_ru': ru,
    })

print("Computing alignment colors...")
color_df = df.apply(compute_color_and_scores, axis=1)
df = pd.concat([df, color_df], axis=1)

# ── Prepare hover text ───────────────────────────────────────────────────────
hover_parts = (
    '<b>' + df['country_name'] + '</b> (' + df['country'] + ')<br>' +
    '─────────────────<br>' +
    '<b>Dominant: ' + df['dominant_power'] + '</b><br>' +
    'Score US: ' + df['score_us'].round(3).astype(str) + '<br>' +
    'Score China: ' + df['score_cn'].round(3).astype(str) + '<br>' +
    'Score Russia: ' + df['score_ru'].round(3).astype(str) + '<br>' +
    'IPI: ' + df['IPI'].round(3).astype(str)
)
if 'pagerank' in df.columns:
    hover_parts = hover_parts + '<br>PageRank: ' + df['pagerank'].round(4).astype(str)
if 'eigenvector_centrality' in df.columns:
    hover_parts = hover_parts + '<br>Eigenvector: ' + df['eigenvector_centrality'].round(4).astype(str)
if 'brokerage' in df.columns:
    hover_parts = hover_parts + '<br>Brokerage: ' + df['brokerage'].round(4).astype(str)
df['hover_text'] = hover_parts

# ── Build Plotly figure with animation frames ────────────────────────────────
print("Building interactive map...")

# Get ordered list of presidency labels
pres_order = [f'{p[0].replace("_", " ")} ({p[1]})' for p in presidencies]

# Create figure
fig = go.Figure()

# We'll use animation frames
frames = []
slider_steps = []

for idx, (pres_name, pres_label) in enumerate(presidencies):
    full_label = f'{pres_name.replace("_", " ")} ({pres_label})'
    sub = df[df['presidency'] == pres_name].copy()
    
    if len(sub) == 0:
        continue
    
    frame_data = go.Choropleth(
        locations=sub['country'],
        z=sub['intensity'],
        text=sub['hover_text'],
        hoverinfo='text',
        colorscale=[[0, 'rgb(240,240,240)'], [1, 'rgb(240,240,240)']],  # dummy
        showscale=False,
        marker_line_color='rgba(180,180,180,0.5)',
        marker_line_width=0.5,
        # We'll override colors via colorscale trick below
    )
    
    frames.append(go.Frame(data=[frame_data], name=full_label))
    
    slider_steps.append({
        'args': [[full_label], {'frame': {'duration': 800, 'redraw': True}, 'mode': 'immediate'}],
        'label': pres_name.replace('_', ' '),
        'method': 'animate',
    })

# Since Plotly choropleth doesn't natively support per-country custom colors 
# in animation frames easily, we'll use a different approach:
# Create one trace per power per frame using Scattergeo

fig = go.Figure()
frames = []
slider_steps = []

# Color definitions for each power
power_colors = {
    'USA':    {'scale': [[0, 'rgba(200,210,255,0.6)'], [0.5, 'rgba(80,120,255,0.85)'], [1, 'rgba(0,40,200,1.0)']], 
               'label': '🇺🇸 USA-aligned'},
    'China':  {'scale': [[0, 'rgba(255,200,200,0.6)'], [0.5, 'rgba(255,80,80,0.85)'], [1, 'rgba(200,0,0,1.0)']], 
               'label': '🇨🇳 China-aligned'},
    'Russia': {'scale': [[0, 'rgba(220,220,220,0.6)'], [0.5, 'rgba(140,140,140,0.85)'], [1, 'rgba(60,60,60,1.0)']], 
               'label': '🇷🇺 Russia-aligned'},
}

for idx, (pres_name, pres_label) in enumerate(presidencies):
    full_label = f'{pres_name.replace("_", " ")} ({pres_label})'
    sub = df[df['presidency'] == pres_name].copy()
    
    if len(sub) == 0:
        continue
    
    frame_traces = []
    
    for power in ['USA', 'China', 'Russia']:
        mask = sub['dominant_power'] == power
        power_sub = sub[mask]
        
        if len(power_sub) == 0:
            # Empty placeholder trace
            frame_traces.append(go.Choropleth(
                locations=['XXX'],
                z=[0],
                text=[''],
                hoverinfo='text',
                showscale=False,
                colorscale=power_colors[power]['scale'],
                zmin=0, zmax=1,
                marker_line_color='rgba(180,180,180,0.3)',
                marker_line_width=0.3,
            ))
            continue
        
        frame_traces.append(go.Choropleth(
            locations=power_sub['country'].tolist(),
            z=power_sub['intensity'].tolist(),
            text=power_sub['hover_text'].tolist(),
            hoverinfo='text',
            showscale=False,
            colorscale=power_colors[power]['scale'],
            zmin=0, zmax=1,
            marker_line_color='rgba(180,180,180,0.3)',
            marker_line_width=0.3,
        ))
    
    frames.append(go.Frame(data=frame_traces, name=full_label))
    slider_steps.append({
        'args': [[full_label], {'frame': {'duration': 600, 'redraw': True}, 'mode': 'immediate'}],
        'label': pres_name.replace('_', ' '),
        'method': 'animate',
    })

# Set initial data (first presidency)
first_pres = presidencies[0][0]
first_label = f'{first_pres.replace("_", " ")} ({presidencies[0][1]})'
first_sub = df[df['presidency'] == first_pres]

initial_traces = []
for power in ['USA', 'China', 'Russia']:
    mask = first_sub['dominant_power'] == power
    power_sub = first_sub[mask]
    
    initial_traces.append(go.Choropleth(
        locations=power_sub['country'].tolist(),
        z=power_sub['intensity'].tolist(),
        text=power_sub['hover_text'].tolist(),
        hoverinfo='text',
        showscale=False,
        colorscale=power_colors[power]['scale'],
        zmin=0, zmax=1,
        marker_line_color='rgba(180,180,180,0.3)',
        marker_line_width=0.3,
        name=power_colors[power]['label'],
    ))

for trace in initial_traces:
    fig.add_trace(trace)

fig.frames = frames

# ── Compute summary stats per presidency for annotations ─────────────────────
summary_annotations = {}
for pres_name, pres_label in presidencies:
    sub = df[df['presidency'] == pres_name]
    if len(sub) == 0:
        continue
    full_label = f'{pres_name.replace("_", " ")} ({pres_label})'
    counts = sub['dominant_power'].value_counts()
    total = len(sub)
    summary_annotations[full_label] = {
        'USA': counts.get('USA', 0),
        'China': counts.get('China', 0),
        'Russia': counts.get('Russia', 0),
        'total': total,
    }

# Create annotation text for initial frame
init_stats = summary_annotations.get(first_label, {})
init_annot = (
    f"<b>{first_label}</b><br>"
    f"🔵 USA-aligned: {init_stats.get('USA', 0)} countries<br>"
    f"🔴 China-aligned: {init_stats.get('China', 0)} countries<br>"
    f"⚫ Russia-aligned: {init_stats.get('Russia', 0)} countries"
)

# ── Layout ───────────────────────────────────────────────────────────────────
fig.update_layout(
    title=dict(
        text='<b>UN General Assembly Voting Alignment</b><br>'
             '<span style="font-size:14px;color:#666">Country alignment with USA 🔵, China 🔴, Russia ⚫ by US Presidency</span>',
        x=0.5,
        xanchor='center',
        font=dict(size=22),
    ),
    geo=dict(
        showframe=False,
        showcoastlines=True,
        coastlinecolor='rgba(100,100,100,0.3)',
        projection_type='natural earth',
        landcolor='rgb(245,245,245)',
        showland=True,
        showcountries=True,
        countrycolor='rgba(200,200,200,0.3)',
        showocean=True,
        oceancolor='rgb(220,235,250)',
        showlakes=True,
        lakecolor='rgb(220,235,250)',
        bgcolor='rgba(0,0,0,0)',
        lonaxis=dict(range=[-180, 180]),
        lataxis=dict(range=[-60, 85]),
    ),
    paper_bgcolor='white',
    plot_bgcolor='white',
    height=750,
    width=1400,
    margin=dict(l=20, r=20, t=100, b=120),
    
    # Legend as custom annotations
    annotations=[
        dict(
            text=(
                '<b style="font-size:16px">Legend</b><br>'
                '<span style="color:rgb(0,40,200);font-size:14px">■</span> USA-aligned<br>'
                '<span style="color:rgb(200,0,0);font-size:14px">■</span> China-aligned<br>'
                '<span style="color:rgb(80,80,80);font-size:14px">■</span> Russia-aligned<br>'
                '<span style="font-size:11px;color:#999">Color intensity = alignment strength</span>'
            ),
            showarrow=False,
            xref='paper', yref='paper',
            x=0.01, y=0.25,
            align='left',
            bgcolor='rgba(255,255,255,0.9)',
            bordercolor='rgba(200,200,200,0.5)',
            borderwidth=1,
            font=dict(size=12),
        ),
    ],
    
    # Slider for presidencies
    sliders=[{
        'active': 0,
        'currentvalue': {
            'prefix': 'Presidency: ',
            'visible': True,
            'xanchor': 'center',
            'font': {'size': 16, 'color': '#333'},
        },
        'pad': {'b': 10, 't': 40},
        'len': 0.9,
        'x': 0.05,
        'xanchor': 'left',
        'y': 0,
        'yanchor': 'top',
        'steps': slider_steps,
        'transition': {'duration': 400},
        'bgcolor': '#e0e0e0',
        'activebgcolor': '#4a90d9',
        'bordercolor': '#ccc',
        'font': {'size': 11},
    }],
    
    # Play/Pause buttons
    updatemenus=[{
        'buttons': [
            {
                'args': [None, {
                    'frame': {'duration': 1200, 'redraw': True},
                    'fromcurrent': True,
                    'transition': {'duration': 500}
                }],
                'label': '▶ Play',
                'method': 'animate',
            },
            {
                'args': [[None], {
                    'frame': {'duration': 0, 'redraw': True},
                    'mode': 'immediate',
                    'transition': {'duration': 0}
                }],
                'label': '⏸ Pause',
                'method': 'animate',
            },
        ],
        'direction': 'left',
        'pad': {'r': 10, 't': 60},
        'showactive': False,
        'type': 'buttons',
        'x': 0.05,
        'xanchor': 'left',
        'y': 0.06,
        'yanchor': 'top',
        'bgcolor': 'rgba(255,255,255,0.9)',
        'bordercolor': '#aaa',
        'font': {'size': 13, 'color': '#333'},
    }],
    
    showlegend=False,
)

# ── Also build a second map: Influence Score (IPI) ───────────────────────────
# Build a second figure for IPI with the same color scheme

fig2 = go.Figure()
frames2 = []
slider_steps2 = []

for idx, (pres_name, pres_label) in enumerate(presidencies):
    full_label = f'{pres_name.replace("_", " ")} ({pres_label})'
    sub = df[df['presidency'] == pres_name].copy()
    
    if len(sub) == 0:
        continue
    
    # Normalize IPI for intensity (0-1 range)
    ipi_vals = sub['IPI'].fillna(0)
    ipi_min, ipi_max = ipi_vals.min(), ipi_vals.max()
    if ipi_max > ipi_min:
        sub['ipi_norm'] = (ipi_vals - ipi_min) / (ipi_max - ipi_min)
    else:
        sub['ipi_norm'] = 0.5
    
    # Hover text for IPI
    sub['hover_ipi'] = (
        '<b>' + sub['country_name'] + '</b> (' + sub['country'] + ')<br>' +
        '─────────────────<br>' +
        '<b>Dominant: ' + sub['dominant_power'] + '</b><br>' +
        'IPI (Influence): ' + sub['IPI'].round(3).astype(str) + '<br>' +
        'Score US: ' + sub['score_us'].round(3).astype(str) + '<br>' +
        'Score China: ' + sub['score_cn'].round(3).astype(str) + '<br>' +
        'Score Russia: ' + sub['score_ru'].round(3).astype(str)
    )
    
    frame_traces2 = []
    for power in ['USA', 'China', 'Russia']:
        mask = sub['dominant_power'] == power
        power_sub = sub[mask]
        
        if len(power_sub) == 0:
            frame_traces2.append(go.Choropleth(
                locations=['XXX'], z=[0], text=[''],
                hoverinfo='text', showscale=False,
                colorscale=power_colors[power]['scale'],
                zmin=0, zmax=1,
                marker_line_color='rgba(180,180,180,0.3)',
                marker_line_width=0.3,
            ))
            continue
        
        frame_traces2.append(go.Choropleth(
            locations=power_sub['country'].tolist(),
            z=power_sub['ipi_norm'].tolist(),
            text=power_sub['hover_ipi'].tolist(),
            hoverinfo='text',
            showscale=False,
            colorscale=power_colors[power]['scale'],
            zmin=0, zmax=1,
            marker_line_color='rgba(180,180,180,0.3)',
            marker_line_width=0.3,
        ))
    
    frames2.append(go.Frame(data=frame_traces2, name=full_label))
    slider_steps2.append({
        'args': [[full_label], {'frame': {'duration': 600, 'redraw': True}, 'mode': 'immediate'}],
        'label': pres_name.replace('_', ' '),
        'method': 'animate',
    })

# Initial traces for fig2
first_sub2 = df[df['presidency'] == first_pres].copy()
ipi_vals = first_sub2['IPI'].fillna(0)
ipi_min, ipi_max = ipi_vals.min(), ipi_vals.max()
if ipi_max > ipi_min:
    first_sub2['ipi_norm'] = (ipi_vals - ipi_min) / (ipi_max - ipi_min)
else:
    first_sub2['ipi_norm'] = 0.5

first_sub2['hover_ipi'] = (
    '<b>' + first_sub2['country_name'] + '</b> (' + first_sub2['country'] + ')<br>' +
    '─────────────────<br>' +
    '<b>Dominant: ' + first_sub2['dominant_power'] + '</b><br>' +
    'IPI (Influence): ' + first_sub2['IPI'].round(3).astype(str) + '<br>' +
    'Score US: ' + first_sub2['score_us'].round(3).astype(str) + '<br>' +
    'Score China: ' + first_sub2['score_cn'].round(3).astype(str) + '<br>' +
    'Score Russia: ' + first_sub2['score_ru'].round(3).astype(str)
)

for power in ['USA', 'China', 'Russia']:
    mask = first_sub2['dominant_power'] == power
    power_sub = first_sub2[mask]
    fig2.add_trace(go.Choropleth(
        locations=power_sub['country'].tolist(),
        z=power_sub['ipi_norm'].tolist(),
        text=power_sub['hover_ipi'].tolist(),
        hoverinfo='text',
        showscale=False,
        colorscale=power_colors[power]['scale'],
        zmin=0, zmax=1,
        marker_line_color='rgba(180,180,180,0.3)',
        marker_line_width=0.3,
        name=power_colors[power]['label'],
    ))

fig2.frames = frames2

fig2.update_layout(
    title=dict(
        text='<b>UN Influence Power Index (IPI) by Alignment</b><br>'
             '<span style="font-size:14px;color:#666">Country influence colored by dominant alignment — USA 🔵, China 🔴, Russia ⚫</span>',
        x=0.5, xanchor='center', font=dict(size=22),
    ),
    geo=dict(
        showframe=False, showcoastlines=True,
        coastlinecolor='rgba(100,100,100,0.3)',
        projection_type='natural earth',
        landcolor='rgb(245,245,245)', showland=True,
        showcountries=True, countrycolor='rgba(200,200,200,0.3)',
        showocean=True, oceancolor='rgb(220,235,250)',
        showlakes=True, lakecolor='rgb(220,235,250)',
        bgcolor='rgba(0,0,0,0)',
        lonaxis=dict(range=[-180, 180]),
        lataxis=dict(range=[-60, 85]),
    ),
    paper_bgcolor='white', plot_bgcolor='white',
    height=750, width=1400,
    margin=dict(l=20, r=20, t=100, b=120),
    annotations=[
        dict(
            text=(
                '<b style="font-size:16px">Legend</b><br>'
                '<span style="color:rgb(0,40,200);font-size:14px">■</span> USA-aligned<br>'
                '<span style="color:rgb(200,0,0);font-size:14px">■</span> China-aligned<br>'
                '<span style="color:rgb(80,80,80);font-size:14px">■</span> Russia-aligned<br>'
                '<span style="font-size:11px;color:#999">Color intensity = Influence Power Index</span>'
            ),
            showarrow=False, xref='paper', yref='paper',
            x=0.01, y=0.25, align='left',
            bgcolor='rgba(255,255,255,0.9)',
            bordercolor='rgba(200,200,200,0.5)',
            borderwidth=1, font=dict(size=12),
        ),
    ],
    sliders=[{
        'active': 0,
        'currentvalue': {'prefix': 'Presidency: ', 'visible': True, 'xanchor': 'center', 'font': {'size': 16, 'color': '#333'}},
        'pad': {'b': 10, 't': 40}, 'len': 0.9, 'x': 0.05, 'xanchor': 'left',
        'y': 0, 'yanchor': 'top', 'steps': slider_steps2,
        'transition': {'duration': 400},
        'bgcolor': '#e0e0e0', 'activebgcolor': '#4a90d9',
        'bordercolor': '#ccc', 'font': {'size': 11},
    }],
    updatemenus=[{
        'buttons': [
            {'args': [None, {'frame': {'duration': 1200, 'redraw': True}, 'fromcurrent': True, 'transition': {'duration': 500}}],
             'label': '▶ Play', 'method': 'animate'},
            {'args': [[None], {'frame': {'duration': 0, 'redraw': True}, 'mode': 'immediate', 'transition': {'duration': 0}}],
             'label': '⏸ Pause', 'method': 'animate'},
        ],
        'direction': 'left', 'pad': {'r': 10, 't': 60}, 'showactive': False,
        'type': 'buttons', 'x': 0.05, 'xanchor': 'left', 'y': 0.06, 'yanchor': 'top',
        'bgcolor': 'rgba(255,255,255,0.9)', 'bordercolor': '#aaa',
        'font': {'size': 13, 'color': '#333'},
    }],
    showlegend=False,
)

# ── Build combined HTML with tab navigation ──────────────────────────────────
print("Generating combined HTML file...")

alignment_html = fig.to_html(full_html=False, include_plotlyjs=False, div_id='alignment-map')
influence_html = fig2.to_html(full_html=False, include_plotlyjs=False, div_id='influence-map')

# Compute stats table
stats_rows = ""
for pres_name, pres_label in presidencies:
    sub = df[df['presidency'] == pres_name]
    if len(sub) == 0:
        continue
    counts = sub['dominant_power'].value_counts()
    avg_us = sub['score_us'].mean()
    avg_cn = sub['score_cn'].mean()
    avg_ru = sub['score_ru'].mean()
    stats_rows += f"""
    <tr>
        <td style="font-weight:600">{pres_name.replace('_', ' ')}</td>
        <td>{pres_label}</td>
        <td style="color:#0040c8;font-weight:600">{counts.get('USA', 0)}</td>
        <td style="color:#c80000;font-weight:600">{counts.get('China', 0)}</td>
        <td style="color:#555;font-weight:600">{counts.get('Russia', 0)}</td>
        <td>{len(sub)}</td>
        <td>{avg_us:.3f}</td>
        <td>{avg_cn:.3f}</td>
        <td>{avg_ru:.3f}</td>
    </tr>"""

combined_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>UN Voting Alignment Interactive Map</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; background: #f5f7fa; color: #333; }}
        
        .header {{
            background: linear-gradient(135deg, #1a237e 0%, #283593 50%, #3949ab 100%);
            color: white; padding: 30px 40px; text-align: center;
            box-shadow: 0 4px 20px rgba(0,0,0,0.15);
        }}
        .header h1 {{ font-size: 28px; margin-bottom: 8px; letter-spacing: 0.5px; }}
        .header p {{ font-size: 15px; opacity: 0.85; max-width: 700px; margin: 0 auto; }}
        
        .tabs {{
            display: flex; justify-content: center; gap: 5px;
            padding: 20px 20px 0; background: #f5f7fa;
        }}
        .tab-btn {{
            padding: 12px 30px; border: 2px solid #ddd; border-bottom: none;
            background: #fff; cursor: pointer; font-size: 14px; font-weight: 600;
            border-radius: 10px 10px 0 0; color: #666; transition: all 0.3s;
        }}
        .tab-btn:hover {{ background: #f0f4ff; color: #1a237e; }}
        .tab-btn.active {{ background: white; color: #1a237e; border-color: #1a237e; border-bottom-color: white; }}
        
        .tab-content {{ display: none; background: white; padding: 10px; margin: 0 20px;
            border-radius: 0 0 10px 10px; box-shadow: 0 4px 15px rgba(0,0,0,0.08); }}
        .tab-content.active {{ display: block; }}
        
        .stats-container {{
            max-width: 1400px; margin: 20px auto; padding: 0 20px;
        }}
        .stats-table {{
            width: 100%; border-collapse: collapse; background: white;
            border-radius: 10px; overflow: hidden;
            box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        }}
        .stats-table th {{
            background: linear-gradient(135deg, #1a237e, #3949ab);
            color: white; padding: 14px 16px; font-size: 13px;
            text-transform: uppercase; letter-spacing: 0.5px;
        }}
        .stats-table td {{ padding: 12px 16px; border-bottom: 1px solid #eee; font-size: 13px; text-align: center; }}
        .stats-table tr:hover {{ background: #f8f9ff; }}
        
        .color-legend {{
            display: flex; justify-content: center; gap: 40px;
            padding: 15px; margin: 0 20px 20px; background: white;
            border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.06);
        }}
        .legend-item {{ display: flex; align-items: center; gap: 8px; font-size: 14px; font-weight: 500; }}
        .legend-box {{ width: 40px; height: 20px; border-radius: 4px; }}
        
        .footer {{ text-align: center; padding: 20px; color: #999; font-size: 12px; }}
        
        .intensity-bar {{
            width: 120px; height: 14px; border-radius: 7px; position: relative;
        }}
        .intensity-label {{
            display: flex; justify-content: space-between; font-size: 10px; color: #999; margin-top: 2px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🌐 UN General Assembly Voting Alignment Map</h1>
        <p>Interactive visualization of country alignment with USA, China, and Russia across US presidential administrations (1981–2025)</p>
    </div>
    
    <div class="color-legend">
        <div class="legend-item">
            <div class="legend-box" style="background: linear-gradient(90deg, rgba(200,210,255,0.8), rgb(0,40,200));"></div>
            <div>
                <div>🇺🇸 USA-aligned</div>
                <div class="intensity-label"><span>Weak</span><span>Strong</span></div>
            </div>
        </div>
        <div class="legend-item">
            <div class="legend-box" style="background: linear-gradient(90deg, rgba(255,200,200,0.8), rgb(200,0,0));"></div>
            <div>
                <div>🇨🇳 China-aligned</div>
                <div class="intensity-label"><span>Weak</span><span>Strong</span></div>
            </div>
        </div>
        <div class="legend-item">
            <div class="legend-box" style="background: linear-gradient(90deg, rgba(220,220,220,0.8), rgb(60,60,60));"></div>
            <div>
                <div>🇷🇺 Russia-aligned</div>
                <div class="intensity-label"><span>Weak</span><span>Strong</span></div>
            </div>
        </div>
    </div>
    
    <div class="tabs">
        <button class="tab-btn active" onclick="switchTab('alignment')">📊 Voting Agreement</button>
        <button class="tab-btn" onclick="switchTab('influence')">🏛️ Influence Power Index</button>
        <button class="tab-btn" onclick="switchTab('stats')">📋 Statistics</button>
    </div>
    
    <div class="tab-content active" id="tab-alignment">
        {alignment_html}
    </div>
    
    <div class="tab-content" id="tab-influence">
        {influence_html}
    </div>
    
    <div class="tab-content" id="tab-stats">
        <div class="stats-container">
            <table class="stats-table">
                <thead>
                    <tr>
                        <th>Presidency</th>
                        <th>Period</th>
                        <th>🔵 USA</th>
                        <th>🔴 China</th>
                        <th>⚫ Russia</th>
                        <th>Total</th>
                        <th>Avg US Score</th>
                        <th>Avg China Score</th>
                        <th>Avg Russia Score</th>
                    </tr>
                </thead>
                <tbody>
                    {stats_rows}
                </tbody>
            </table>
        </div>
    </div>
    
    <div class="footer">
        <p>Data: UN General Assembly Voting Records | Analysis: Presidential Influence on UN Voting Patterns</p>
        <p>Generated: February 2026 | Hover over countries for details | Use slider or Play button to animate through presidencies</p>
    </div>
    
    <script>
        function switchTab(tab) {{
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            
            event.target.classList.add('active');
            document.getElementById('tab-' + tab).classList.add('active');
            
            // Trigger Plotly resize for proper rendering
            setTimeout(() => {{
                window.dispatchEvent(new Event('resize'));
                if (tab === 'alignment') Plotly.Plots.resize(document.getElementById('alignment-map'));
                if (tab === 'influence') Plotly.Plots.resize(document.getElementById('influence-map'));
            }}, 100);
        }}
    </script>
</body>
</html>"""

output_path = os.path.join(BASE_DIR, 'un_alignment_interactive_map.html')
with open(output_path, 'w', encoding='utf-8') as f:
    f.write(combined_html)

print(f"\n{'='*70}")
print(f"✅ Interactive map saved to: {output_path}")
print(f"{'='*70}")

# Print summary
print("\n📊 ALIGNMENT SUMMARY BY PRESIDENCY:")
print(f"{'Presidency':<15} {'USA':>6} {'China':>8} {'Russia':>8} {'Total':>7}")
print("-" * 50)
for pres_name, pres_label in presidencies:
    sub = df[df['presidency'] == pres_name]
    if len(sub) == 0:
        continue
    counts = sub['dominant_power'].value_counts()
    print(f"{pres_name:<15} {counts.get('USA', 0):>6} {counts.get('China', 0):>8} {counts.get('Russia', 0):>8} {len(sub):>7}")
