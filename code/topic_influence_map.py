"""
UN General Assembly Voting: Topic-Based Influence & Alignment Analysis
Interactive map showing how country alignment with USA/China/Russia
shifts depending on the TOPIC of the resolution.

Color mapping:
  USA   → Blue
  China → Red
  Russia → Grey
  Intensity = strength of alignment on that topic
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pycountry
import os, re, warnings
warnings.filterwarnings('ignore')

BASE_DIR = '/Users/alvarogarriscalzada/Desktop/Quant Analysis/UN'
os.chdir(BASE_DIR)

# ══════════════════════════════════════════════════════════════════════════════
# TOPIC TAXONOMY — group raw subjects into thematic categories
# ══════════════════════════════════════════════════════════════════════════════
TOPIC_RULES = {
    'Nuclear & Disarmament': [
        'DISARMAMENT', 'NUCLEAR', 'ARMS RACE', 'ARMS TRANSFER', 'CONVENTIONAL ARMS',
        'LANDMINES', 'WEAPONS', 'NON-NUCLEAR', 'FISSILE', 'CLUSTER MUNITIONS',
        'MISSILES', 'BIOLOGICAL WEAPONS', 'CHEMICAL WEAPONS', 'SMALL ARMS',
        'MULTILATERALISM--DISARMAMENT',
    ],
    'Palestine & Middle East': [
        'PALESTINE', 'UNRWA', 'TERRITORIES OCCUPIED BY ISRAEL', 'MIDDLE EAST',
        'GOLAN', 'JERUSALEM', 'ISRAELI',
    ],
    'Human Rights': [
        'HUMAN RIGHTS', 'SELF-DETERMINATION', 'RIGHT TO DEVELOPMENT',
        'RACIAL DISCRIMINATION', 'RELIGIOUS INTOLERANCE', 'TORTURE',
        'RACISM', 'DEATH PENALTY', 'FREEDOM OF',
        'MERCENARIES', 'DISAPPEARANCE', 'EXTRAJUDICIAL',
    ],
    'Decolonization & Sovereignty': [
        'DECOLONIZATION', 'NON-SELF-GOVERNING', 'COLONIALISM',
        'NAMIBIA', 'APARTHEID', 'SOUTH AFRICA--APARTHEID',
        'SOVEREIGNTY', 'TERRITORIAL INTEGRITY',
    ],
    'International Law & UN Reform': [
        'UN. INTERNATIONAL COURT', 'INTERNATIONAL LAW', 'SANCTIONS',
        'UN--CHARTER', 'UN--REFORM', 'MULTILATERALISM',
        'UN. SECURITY COUNCIL', 'UN--BUDGET', 'UN CONFERENCES',
        'LAW OF THE SEA', 'ANTARCTICA', 'OUTER SPACE',
    ],
    'Economic Development': [
        'INTERNATIONAL TRADE', 'SUSTAINABLE DEVELOPMENT', 'ECONOMIC ASSISTANCE',
        'DEVELOPMENT--FINANCING', 'FOREIGN DEBT', 'GLOBALIZATION',
        'FOOD SECURITY', 'TECHNOLOGY TRANSFER', 'POVERTY',
        'SOCIAL DEVELOPMENT', 'LEAST DEVELOPED COUNTRIES',
    ],
    'Environment & Climate': [
        'CLIMATE', 'ENVIRONMENT', 'BIODIVERSITY', 'DESERTIFICATION',
        'NATURAL DISASTERS', 'OZONE', 'OCEANS', 'SUSTAINABLE USE',
    ],
    'Health & Humanitarian': [
        'HEALTH', 'HIV', 'AIDS', 'HUMANITARIAN', 'REFUGEES',
        'DRUG CONTROL', 'PANDEMIC', 'EBOLA', 'MALARIA',
    ],
    'Terrorism & Security': [
        'TERRORISM', 'COUNTER-TERRORISM', 'SECURITY--INFORMATION',
        'INFORMATION--INTERNATIONAL SECURITY', 'CYBER', 'PEACE-BUILDING',
        'PEACEKEEPING', 'CONFLICT PREVENTION',
    ],
    'Specific Country Situations': [
        'CUBA--UNITED STATES', 'IRAN', 'SYRIA', 'MYANMAR', 'NORTH KOREA',
        'AFGHANISTAN', 'UKRAINE', 'CRIMEA', 'IRAQ', 'LIBYA', 'YEMEN',
        'SUDAN', 'ERITREA', 'GEORGIA', 'CAMBODIA', 'TIMOR', 'SOMALIA',
        'DEMOCRATIC PEOPLE', 'BELARUS', 'VENEZUELA',
    ],
}

def classify_subject(subject_str):
    """Classify a raw subject string into topic categories."""
    if pd.isna(subject_str):
        return ['Other']
    topics = set()
    subject_upper = subject_str.upper()
    for topic, keywords in TOPIC_RULES.items():
        for kw in keywords:
            if kw in subject_upper:
                topics.add(topic)
                break
    return list(topics) if topics else ['Other']

# ══════════════════════════════════════════════════════════════════════════════
# LOAD & PREPARE DATA
# ══════════════════════════════════════════════════════════════════════════════
print("Loading voting data...")
df_raw = pd.read_csv('data/raw/2026_02_06_ga_voting.csv',
                      usecols=['undl_id','ms_code','ms_vote','date','subjects'])
df_raw['date'] = pd.to_datetime(df_raw['date'], errors='coerce')
df_raw['year'] = df_raw['date'].dt.year

vote_map = {'Y': 1, 'N': -1, 'A': 0, 'X': np.nan}
df_raw['vote_encoded'] = df_raw['ms_vote'].map(vote_map)
print(f"Loaded {len(df_raw)} vote records")

# Build resolution → topics mapping
print("Classifying resolutions by topic...")
res_info = df_raw[['undl_id','subjects']].drop_duplicates('undl_id')
res_info['topics'] = res_info['subjects'].apply(classify_subject)
res_topics = res_info.explode('topics')
topic_counts = res_topics['topics'].value_counts()
print(f"\nTopic distribution ({len(topic_counts)} topics):")
for t, c in topic_counts.items():
    print(f"  {c:>5} resolutions — {t}")

# Merge topics into votes
df_votes = df_raw.merge(res_topics[['undl_id','topics']], on='undl_id', how='inner')

# Presidencies
presidencies = [
    ('Reagan',   1981, 1988, '1981-1988'),
    ('Bush_Sr',  1989, 1992, '1989-1992'),
    ('Clinton',  1993, 2000, '1993-2000'),
    ('Bush_Jr',  2001, 2008, '2001-2008'),
    ('Obama',    2009, 2016, '2009-2016'),
    ('Trump_I',  2017, 2020, '2017-2020'),
    ('Biden',    2021, 2024, '2021-2024'),
    ('Trump_II', 2025, 2030, '2025-present'),
]

# Big-3 reference countries
BIG3 = {'USA': 'USA', 'CHN': 'CHN', 'RUS': 'RUS'}

# Country name helper
def iso3_to_name(code):
    special = {
        'CSK':'Czechoslovakia','DDR':'East Germany','YUG':'Yugoslavia',
        'SCG':'Serbia & Montenegro','FSM':'Micronesia','PRK':'North Korea',
        'KOR':'South Korea','LAO':'Laos','PSE':'Palestine','TWN':'Taiwan',
        'TLS':'Timor-Leste','COD':'DR Congo','MKD':'North Macedonia',
        'GER':'Germany (pre-unif.)','SUN':'Soviet Union',
    }
    if code in special: return special[code]
    try: return pycountry.countries.get(alpha_3=code).name
    except: return code

# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE ALIGNMENT BY TOPIC × PRESIDENCY
# ══════════════════════════════════════════════════════════════════════════════
print("\nComputing per-topic alignment scores...\n")

topics_list = [t for t in topic_counts.index if t != 'Other']
all_records = []

for pres_name, start_yr, end_yr, label in presidencies:
    df_pres = df_votes[(df_votes['year'] >= start_yr) & (df_votes['year'] <= end_yr)]
    if len(df_pres) == 0:
        continue
    
    for topic in topics_list:
        df_topic = df_pres[df_pres['topics'] == topic]
        if df_topic['undl_id'].nunique() < 5:
            continue
        
        # Build vote matrix
        matrix = df_topic.pivot_table(index='ms_code', columns='undl_id',
                                       values='vote_encoded', aggfunc='first')
        countries = matrix.index.tolist()
        
        # Get big-3 vote vectors
        big3_in = {k: v for k, v in BIG3.items() if v in countries}
        if 'USA' not in big3_in:
            continue
        
        usa_votes = matrix.loc['USA'] if 'USA' in countries else None
        chn_votes = matrix.loc['CHN'] if 'CHN' in countries else None
        # Use RUS, fall back to SUN for early periods
        if 'RUS' in countries:
            rus_votes = matrix.loc['RUS']
        elif 'SUN' in countries:
            rus_votes = matrix.loc['SUN']
        else:
            rus_votes = None
        
        for country in countries:
            if country in ('USA','CHN','RUS','SUN'):
                continue
            
            c_votes = matrix.loc[country]
            
            # Agreement with USA
            if usa_votes is not None:
                valid = c_votes.notna() & usa_votes.notna()
                n_shared = valid.sum()
                if n_shared >= 5:
                    agree_us = (c_votes[valid] == usa_votes[valid]).mean()
                else:
                    agree_us = np.nan
            else:
                agree_us = np.nan
            
            # Agreement with China
            if chn_votes is not None:
                valid = c_votes.notna() & chn_votes.notna()
                n_shared = valid.sum()
                if n_shared >= 5:
                    agree_cn = (c_votes[valid] == chn_votes[valid]).mean()
                else:
                    agree_cn = np.nan
            else:
                agree_cn = np.nan
            
            # Agreement with Russia
            if rus_votes is not None:
                valid = c_votes.notna() & rus_votes.notna()
                n_shared = valid.sum()
                if n_shared >= 5:
                    agree_ru = (c_votes[valid] == rus_votes[valid]).mean()
                else:
                    agree_ru = np.nan
            else:
                agree_ru = np.nan
            
            all_records.append({
                'country': country,
                'country_name': iso3_to_name(country),
                'presidency': pres_name,
                'presidency_label': f'{pres_name.replace("_"," ")} ({label})',
                'topic': topic,
                'agree_us': agree_us,
                'agree_cn': agree_cn,
                'agree_ru': agree_ru,
                'n_resolutions': matrix.shape[1],
            })
    
    print(f"  {pres_name}: processed {len(topics_list)} topics")

df_all = pd.DataFrame(all_records)
df_all = df_all.dropna(subset=['agree_us'])
print(f"\nTotal records: {len(df_all)}")

# Determine dominant alignment
def get_dominant(row):
    scores = {'USA': row['agree_us'], 'China': row['agree_cn'], 'Russia': row['agree_ru']}
    scores = {k: v for k, v in scores.items() if not np.isnan(v)}
    if not scores:
        return 'USA', 0.5
    dom = max(scores, key=scores.get)
    return dom, scores[dom]

df_all[['dominant','dominant_score']] = df_all.apply(
    lambda r: pd.Series(get_dominant(r)), axis=1
)

# Compute intensity (0-1)
df_all['intensity'] = df_all['dominant_score'].clip(0.3, 1.0)
df_all['intensity_norm'] = (df_all['intensity'] - 0.3) / 0.7

# Save CSV
df_all.to_csv('data/global_analysis/topic_alignment_by_presidency.csv', index=False)
print("Saved topic_alignment_by_presidency.csv")

# ══════════════════════════════════════════════════════════════════════════════
# TOPIC SUMMARY STATS
# ══════════════════════════════════════════════════════════════════════════════
topic_summary = []
for topic in topics_list:
    for pres_name, _, _, label in presidencies:
        sub = df_all[(df_all['topic'] == topic) & (df_all['presidency'] == pres_name)]
        if len(sub) == 0:
            continue
        counts = sub['dominant'].value_counts()
        topic_summary.append({
            'topic': topic,
            'presidency': pres_name,
            'label': label,
            'n_countries': len(sub),
            'n_resolutions': sub['n_resolutions'].iloc[0],
            'avg_agree_us': sub['agree_us'].mean(),
            'avg_agree_cn': sub['agree_cn'].mean(),
            'avg_agree_ru': sub['agree_ru'].mean(),
            'n_us_aligned': counts.get('USA', 0),
            'n_cn_aligned': counts.get('China', 0),
            'n_ru_aligned': counts.get('Russia', 0),
        })

df_topic_summary = pd.DataFrame(topic_summary)
df_topic_summary.to_csv('data/global_analysis/topic_summary_by_presidency.csv', index=False)

# ══════════════════════════════════════════════════════════════════════════════
# BUILD INTERACTIVE VISUALIZATION
# ══════════════════════════════════════════════════════════════════════════════
print("\nBuilding interactive maps...")

power_colors = {
    'USA':    {'scale': [[0,'rgba(200,210,255,0.6)'],[0.5,'rgba(80,120,255,0.85)'],[1,'rgba(0,40,200,1.0)']],
               'emoji': '🔵'},
    'China':  {'scale': [[0,'rgba(255,200,200,0.6)'],[0.5,'rgba(255,80,80,0.85)'],[1,'rgba(200,0,0,1.0)']],
               'emoji': '🔴'},
    'Russia': {'scale': [[0,'rgba(220,220,220,0.6)'],[0.5,'rgba(140,140,140,0.85)'],[1,'rgba(60,60,60,1.0)']],
               'emoji': '⚫'},
}

# ── One map figure per topic, each with presidency slider ────────────────────
topic_figures = {}

for topic in topics_list:
    df_topic = df_all[df_all['topic'] == topic]
    if len(df_topic) == 0:
        continue
    
    fig = go.Figure()
    frames = []
    slider_steps = []
    
    first_frame_set = False
    
    for idx, (pres_name, start_yr, end_yr, label) in enumerate(presidencies):
        full_label = f'{pres_name.replace("_"," ")} ({label})'
        sub = df_topic[df_topic['presidency'] == pres_name].copy()
        
        if len(sub) == 0:
            continue
        
        sub['hover'] = (
            '<b>' + sub['country_name'] + '</b> (' + sub['country'] + ')<br>'
            '─────────────────<br>'
            '<b>Topic: ' + topic + '</b><br>'
            'Dominant: <b>' + sub['dominant'] + '</b><br>'
            '🔵 USA agreement: ' + (sub['agree_us']*100).round(1).astype(str) + '%<br>'
            '🔴 China agreement: ' + (sub['agree_cn']*100).round(1).astype(str) + '%<br>'
            '⚫ Russia agreement: ' + (sub['agree_ru']*100).round(1).astype(str) + '%<br>'
            'Resolutions: ' + sub['n_resolutions'].astype(str)
        )
        
        frame_traces = []
        for power in ['USA', 'China', 'Russia']:
            mask = sub['dominant'] == power
            psub = sub[mask]
            if len(psub) == 0:
                frame_traces.append(go.Choropleth(
                    locations=['XXX'], z=[0], text=[''], hoverinfo='text',
                    showscale=False, colorscale=power_colors[power]['scale'],
                    zmin=0, zmax=1,
                    marker_line_color='rgba(180,180,180,0.3)', marker_line_width=0.3,
                ))
            else:
                frame_traces.append(go.Choropleth(
                    locations=psub['country'].tolist(),
                    z=psub['intensity_norm'].tolist(),
                    text=psub['hover'].tolist(),
                    hoverinfo='text',
                    showscale=False,
                    colorscale=power_colors[power]['scale'],
                    zmin=0, zmax=1,
                    marker_line_color='rgba(180,180,180,0.3)',
                    marker_line_width=0.3,
                ))
        
        frames.append(go.Frame(data=frame_traces, name=full_label))
        slider_steps.append({
            'args': [[full_label], {'frame': {'duration': 800, 'redraw': True}, 'mode': 'immediate'}],
            'label': pres_name.replace('_', ' '),
            'method': 'animate',
        })
        
        if not first_frame_set:
            for trace in frame_traces:
                fig.add_trace(trace)
            first_frame_set = True
    
    fig.frames = frames
    fig.update_layout(
        geo=dict(
            showframe=False, showcoastlines=True,
            coastlinecolor='rgba(100,100,100,0.3)',
            projection_type='natural earth',
            landcolor='rgb(245,245,245)', showland=True,
            showcountries=True, countrycolor='rgba(200,200,200,0.3)',
            showocean=True, oceancolor='rgb(220,235,250)',
            showlakes=True, lakecolor='rgb(220,235,250)',
            lonaxis=dict(range=[-180, 180]), lataxis=dict(range=[-60, 85]),
        ),
        height=600, width=1350,
        margin=dict(l=10, r=10, t=40, b=100),
        paper_bgcolor='white', plot_bgcolor='white',
        showlegend=False,
        sliders=[{
            'active': 0,
            'currentvalue': {'prefix': 'Presidency: ', 'visible': True, 'xanchor': 'center',
                             'font': {'size': 14, 'color': '#333'}},
            'pad': {'b': 10, 't': 30}, 'len': 0.9, 'x': 0.05, 'xanchor': 'left',
            'y': 0, 'yanchor': 'top', 'steps': slider_steps,
            'transition': {'duration': 400}, 'bgcolor': '#e0e0e0',
            'activebgcolor': '#4a90d9', 'bordercolor': '#ccc', 'font': {'size': 10},
        }],
        updatemenus=[{
            'buttons': [
                {'args': [None, {'frame': {'duration': 1200, 'redraw': True}, 'fromcurrent': True,
                                  'transition': {'duration': 500}}],
                 'label': '▶', 'method': 'animate'},
                {'args': [[None], {'frame': {'duration': 0, 'redraw': True}, 'mode': 'immediate',
                                    'transition': {'duration': 0}}],
                 'label': '⏸', 'method': 'animate'},
            ],
            'direction': 'left', 'pad': {'r': 10, 't': 50}, 'showactive': False,
            'type': 'buttons', 'x': 0.05, 'xanchor': 'left', 'y': 0.05, 'yanchor': 'top',
            'bgcolor': 'rgba(255,255,255,0.9)', 'bordercolor': '#aaa',
            'font': {'size': 12, 'color': '#333'},
        }],
    )
    
    topic_figures[topic] = fig.to_html(full_html=False, include_plotlyjs=False,
                                        div_id=f'map-{topic.replace(" ","_").replace("&","and")}')

# ── Heatmap: Topic × Presidency showing % USA-aligned countries ──────────────
print("Building heatmap...")

heat_data = df_topic_summary.pivot_table(
    index='topic', columns='presidency', values='avg_agree_us', aggfunc='mean'
)
pres_order = [p[0] for p in presidencies if p[0] in heat_data.columns]
heat_data = heat_data[pres_order]

# Build text labels handling NaN
heat_text = []
for row in heat_data.values:
    text_row = []
    for v in row:
        if np.isnan(v):
            text_row.append('N/A')
        else:
            text_row.append(f'{v*100:.1f}%')
    heat_text.append(text_row)

# Replace NaN with None for Plotly (shows as blank cells)
heat_z = heat_data.values.copy()

fig_heat = go.Figure()
fig_heat.add_trace(go.Heatmap(
    z=heat_z.tolist(),
    x=[p.replace('_',' ') for p in heat_data.columns],
    y=heat_data.index.tolist(),
    colorscale=[[0,'rgb(180,0,0)'],[0.15,'rgb(220,60,60)'],[0.3,'rgb(255,180,180)'],
                [0.5,'rgb(255,255,255)'],[0.7,'rgb(180,200,255)'],
                [0.85,'rgb(60,100,220)'],[1,'rgb(0,30,180)']],
    zmin=0.0, zmax=0.8,
    text=heat_text,
    texttemplate='%{text}',
    textfont=dict(size=11, color='black'),
    colorbar=dict(title='Avg USA<br>Agreement', tickformat='.0%', len=0.8,
                  tickvals=[0, 0.2, 0.4, 0.6, 0.8],
                  ticktext=['0%','20%','40%','60%','80%']),
    hovertemplate='<b>%{y}</b><br>Presidency: %{x}<br>USA Agreement: %{text}<extra></extra>',
    xgap=2, ygap=2,
))

fig_heat.update_layout(
    title=dict(text='<b>USA Agreement by Topic & Presidency</b><br>'
                    '<span style="font-size:13px;color:#666">Blue = high USA agreement, Red = low (pro-China/Russia)</span>',
               x=0.5, xanchor='center', font=dict(size=18)),
    height=550, width=1200,
    margin=dict(l=250, r=60, t=90, b=60),
    paper_bgcolor='white', plot_bgcolor='white',
    yaxis=dict(tickfont=dict(size=12), autorange='reversed'),
    xaxis=dict(tickfont=dict(size=12), side='bottom'),
)

heat_html = fig_heat.to_html(full_html=False, include_plotlyjs=False, div_id='heatmap')

# ── Stacked bar: number of countries aligned per power per topic ─────────────
fig_stack = go.Figure()
frames_stack = []
slider_steps_stack = []

for idx, (pres_name, _, _, label) in enumerate(presidencies):
    full_label = f'{pres_name.replace("_"," ")} ({label})'
    sub = df_topic_summary[df_topic_summary['presidency'] == pres_name].copy()
    if len(sub) == 0:
        continue
    sub = sub.sort_values('n_us_aligned', ascending=False)
    
    frame_data = [
        go.Bar(name='🔵 USA', x=sub['topic'].tolist(), y=sub['n_us_aligned'].tolist(),
               marker_color='rgba(0,40,200,0.8)'),
        go.Bar(name='🔴 China', x=sub['topic'].tolist(), y=sub['n_cn_aligned'].tolist(),
               marker_color='rgba(200,0,0,0.8)'),
        go.Bar(name='⚫ Russia', x=sub['topic'].tolist(), y=sub['n_ru_aligned'].tolist(),
               marker_color='rgba(100,100,100,0.8)'),
    ]
    
    frames_stack.append(go.Frame(data=frame_data, name=full_label))
    slider_steps_stack.append({
        'args': [[full_label], {'frame': {'duration': 600, 'redraw': True}, 'mode': 'immediate'}],
        'label': pres_name.replace('_', ' '),
        'method': 'animate',
    })

# Initial
first_sub_s = df_topic_summary[df_topic_summary['presidency'] == presidencies[0][0]].sort_values('n_us_aligned', ascending=False)
if len(first_sub_s) > 0:
    fig_stack.add_trace(go.Bar(name='🔵 USA', x=first_sub_s['topic'].tolist(),
                                y=first_sub_s['n_us_aligned'].tolist(), marker_color='rgba(0,40,200,0.8)'))
    fig_stack.add_trace(go.Bar(name='🔴 China', x=first_sub_s['topic'].tolist(),
                                y=first_sub_s['n_cn_aligned'].tolist(), marker_color='rgba(200,0,0,0.8)'))
    fig_stack.add_trace(go.Bar(name='⚫ Russia', x=first_sub_s['topic'].tolist(),
                                y=first_sub_s['n_ru_aligned'].tolist(), marker_color='rgba(100,100,100,0.8)'))

fig_stack.frames = frames_stack
fig_stack.update_layout(
    barmode='stack',
    title=dict(text='<b>Countries Aligned by Power & Topic</b>', x=0.5, xanchor='center', font=dict(size=18)),
    height=500, width=1200, margin=dict(l=60, r=40, t=80, b=150),
    paper_bgcolor='white', plot_bgcolor='white',
    xaxis=dict(tickangle=-35, tickfont=dict(size=11)),
    yaxis=dict(title='Number of Countries'),
    legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5),
    sliders=[{
        'active': 0,
        'currentvalue': {'prefix': 'Presidency: ', 'visible': True, 'xanchor': 'center', 'font': {'size': 14}},
        'pad': {'b': 10, 't': 40}, 'len': 0.9, 'x': 0.05, 'xanchor': 'left',
        'y': -0.05, 'yanchor': 'top', 'steps': slider_steps_stack,
        'transition': {'duration': 400}, 'bgcolor': '#e0e0e0',
        'activebgcolor': '#4a90d9', 'bordercolor': '#ccc', 'font': {'size': 10},
    }],
    updatemenus=[{
        'buttons': [
            {'args': [None, {'frame': {'duration': 1200, 'redraw': True}, 'fromcurrent': True, 'transition': {'duration': 500}}],
             'label': '▶', 'method': 'animate'},
            {'args': [[None], {'frame': {'duration': 0, 'redraw': True}, 'mode': 'immediate', 'transition': {'duration': 0}}],
             'label': '⏸', 'method': 'animate'},
        ],
        'direction': 'left', 'pad': {'r': 10, 't': 50}, 'showactive': False,
        'type': 'buttons', 'x': 0.05, 'xanchor': 'left', 'y': 1.12, 'yanchor': 'top',
        'bgcolor': 'rgba(255,255,255,0.9)', 'bordercolor': '#aaa', 'font': {'size': 12},
    }],
)

stack_html = fig_stack.to_html(full_html=False, include_plotlyjs=False, div_id='stack-chart')

# ══════════════════════════════════════════════════════════════════════════════
# ASSEMBLE FINAL HTML
# ══════════════════════════════════════════════════════════════════════════════
print("Assembling HTML...")

# Build topic tab buttons + content
topic_tabs_html = ""
topic_content_html = ""
for i, topic in enumerate(topics_list):
    if topic not in topic_figures:
        continue
    safe_id = topic.replace(' ','_').replace('&','and')
    active = ' active' if i == 0 else ''
    topic_tabs_html += f'<button class="topic-btn{active}" onclick="switchTopic(\'{safe_id}\')">{topic}</button>\n'
    topic_content_html += f'<div class="topic-map{active}" id="topic-{safe_id}">{topic_figures[topic]}</div>\n'

combined_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>UN Voting: Topic-Based Influence Analysis</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; background: #f5f6fa; color: #333; }}
        
        .header {{
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
            color: white; padding: 35px 40px; text-align: center;
            box-shadow: 0 4px 20px rgba(0,0,0,0.2);
        }}
        .header h1 {{ font-size: 28px; margin-bottom: 10px; }}
        .header p {{ font-size: 14px; opacity: 0.8; max-width: 850px; margin: 0 auto; line-height: 1.6; }}
        
        .main-tabs {{
            display: flex; justify-content: center; gap: 5px;
            padding: 20px 20px 0; background: #f5f6fa; flex-wrap: wrap;
        }}
        .main-tab {{
            padding: 12px 28px; border: 2px solid #ccc; border-bottom: none;
            background: #fff; cursor: pointer; font-size: 14px; font-weight: 600;
            border-radius: 10px 10px 0 0; color: #666; transition: all 0.3s;
        }}
        .main-tab:hover {{ background: #eef; color: #1a1a2e; }}
        .main-tab.active {{ background: white; color: #0f3460; border-color: #0f3460; border-bottom-color: white; }}
        
        .main-content {{ display: none; background: white; padding: 15px; margin: 0 20px;
            border-radius: 0 0 10px 10px; box-shadow: 0 4px 15px rgba(0,0,0,0.08); }}
        .main-content.active {{ display: block; }}
        
        .topic-selector {{
            display: flex; flex-wrap: wrap; gap: 8px; padding: 15px;
            background: #f8f9fd; border-radius: 8px; margin-bottom: 10px;
            justify-content: center;
        }}
        .topic-btn {{
            padding: 8px 18px; border: 2px solid #ddd; border-radius: 20px;
            background: white; cursor: pointer; font-size: 12px; font-weight: 600;
            color: #666; transition: all 0.3s;
        }}
        .topic-btn:hover {{ border-color: #0f3460; color: #0f3460; }}
        .topic-btn.active {{ background: #0f3460; color: white; border-color: #0f3460; }}
        
        .topic-map {{ display: none; }}
        .topic-map.active {{ display: block; }}
        
        .legend-bar {{
            display: flex; justify-content: center; gap: 30px;
            padding: 15px; margin: 0 20px 15px; background: white;
            border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        }}
        .legend-item {{ display: flex; align-items: center; gap: 8px; font-size: 13px; font-weight: 500; }}
        .legend-box {{ width: 35px; height: 16px; border-radius: 4px; }}
        
        .insight-box {{
            background: linear-gradient(135deg, #f7f8fc, #eef1fb);
            border-left: 4px solid #0f3460; padding: 16px 22px; margin: 15px 0;
            border-radius: 0 8px 8px 0; font-size: 13px; line-height: 1.7;
        }}
        .insight-box b {{ color: #0f3460; }}
        
        .footer {{ text-align: center; padding: 25px; color: #999; font-size: 12px; }}
    </style>
</head>
<body>
    <div class="header">
        <div style="font-size:36px; margin-bottom:10px">🏛️</div>
        <h1>UN General Assembly: Topic-Based Influence Analysis</h1>
        <p>How does country alignment with the USA 🔵, China 🔴, and Russia ⚫ change depending on what the vote is about?
        Explore how influence and power shift across different topics — from nuclear disarmament to human rights to Palestine — 
        and how these patterns evolved across US presidential administrations.</p>
    </div>
    
    <div class="legend-bar">
        <div class="legend-item">
            <div class="legend-box" style="background: linear-gradient(90deg, rgba(200,210,255,0.8), rgb(0,40,200));"></div>
            <span>🔵 USA-aligned (intensity = agreement strength)</span>
        </div>
        <div class="legend-item">
            <div class="legend-box" style="background: linear-gradient(90deg, rgba(255,200,200,0.8), rgb(200,0,0));"></div>
            <span>🔴 China-aligned</span>
        </div>
        <div class="legend-item">
            <div class="legend-box" style="background: linear-gradient(90deg, rgba(220,220,220,0.8), rgb(60,60,60));"></div>
            <span>⚫ Russia-aligned</span>
        </div>
    </div>
    
    <div class="main-tabs">
        <button class="main-tab active" onclick="switchMain('maps')">🗺️ Topic Maps</button>
        <button class="main-tab" onclick="switchMain('heatmap')">🌡️ Heatmap</button>
        <button class="main-tab" onclick="switchMain('stacked')">📊 Country Counts</button>
    </div>
    
    <div class="main-content active" id="main-maps">
        <div class="topic-selector">
            {topic_tabs_html}
        </div>
        {topic_content_html}
        <div class="insight-box">
            <b>💡 How to read:</b> Select a topic above, then use the presidency slider on the map. 
            Each country is colored by which power (USA/China/Russia) it votes most similarly with 
            <i>on that specific topic</i>. The color intensity shows the strength of agreement.
            Compare topics to see how the same country can be USA-aligned on one issue but China-aligned on another.
        </div>
    </div>
    
    <div class="main-content" id="main-heatmap">
        {heat_html}
        <div class="insight-box">
            <b>📊 Reading the heatmap:</b> Each cell shows the average agreement rate with the USA for all countries 
            on that topic during that presidency. <b style="color:rgb(0,40,200)">Blue</b> = high USA agreement, 
            <b style="color:rgb(200,0,0)">Red</b> = low (countries vote against the USA). Notice how topics like 
            <i>Palestine & Middle East</i> are consistently red, while <i>Terrorism & Security</i> tends bluer.
        </div>
    </div>
    
    <div class="main-content" id="main-stacked">
        {stack_html}
        <div class="insight-box">
            <b>📊 Reading the bars:</b> Each bar shows how many countries are most aligned with each power 
            on that topic. Use the slider to see how these distributions shift across presidencies.
        </div>
    </div>
    
    <div class="footer">
        <p>Data: UN General Assembly Voting Records | Topics classified from resolution subject metadata</p>
        <p>Agreement = % of shared votes where a country voted the same as USA/China/Russia on that topic</p>
        <p>Generated: February 2026 | Hover for details | Use slider to animate through presidencies</p>
    </div>
    
    <script>
        function switchMain(tab) {{
            document.querySelectorAll('.main-tab').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.main-content').forEach(c => c.classList.remove('active'));
            event.target.classList.add('active');
            document.getElementById('main-' + tab).classList.add('active');
            setTimeout(() => {{
                window.dispatchEvent(new Event('resize'));
                document.querySelectorAll('[id^="map-"],[id="heatmap"],[id="stack-chart"]').forEach(el => {{
                    try {{ Plotly.Plots.resize(el); }} catch(e) {{}}
                }});
            }}, 150);
        }}
        
        function switchTopic(topicId) {{
            document.querySelectorAll('.topic-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.topic-map').forEach(m => m.classList.remove('active'));
            event.target.classList.add('active');
            var el = document.getElementById('topic-' + topicId);
            if (el) {{
                el.classList.add('active');
                setTimeout(() => {{
                    window.dispatchEvent(new Event('resize'));
                    el.querySelectorAll('[id^="map-"]').forEach(m => {{
                        try {{ Plotly.Plots.resize(m); }} catch(e) {{}}
                    }});
                }}, 150);
            }}
        }}
    </script>
</body>
</html>"""

output_path = os.path.join(BASE_DIR, 'interactive_maps', 'topic_influence_map.html')
with open(output_path, 'w', encoding='utf-8') as f:
    f.write(combined_html)

print(f"\n{'='*70}")
print(f"✅ Interactive topic influence map saved to:")
print(f"   {output_path}")
print(f"{'='*70}")

# Print summary
print("\n📊 TOPIC ALIGNMENT SUMMARY (all presidencies avg):")
print(f"\n{'Topic':<30} {'USA Agree':>10} {'CHN Agree':>10} {'RUS Agree':>10} {'USA#':>6} {'CHN#':>6} {'RUS#':>6}")
print("-" * 85)
for topic in topics_list:
    sub = df_topic_summary[df_topic_summary['topic'] == topic]
    if len(sub) == 0:
        continue
    print(f"{topic:<30} {sub['avg_agree_us'].mean():>10.1%} {sub['avg_agree_cn'].mean():>10.1%} "
          f"{sub['avg_agree_ru'].mean():>10.1%} {sub['n_us_aligned'].mean():>6.0f} "
          f"{sub['n_cn_aligned'].mean():>6.0f} {sub['n_ru_aligned'].mean():>6.0f}")
