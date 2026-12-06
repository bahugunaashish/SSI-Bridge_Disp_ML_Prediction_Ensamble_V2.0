"""A case-level, provenance-preserving bridge knowledge graph.

Builds an illustrative semantic graph from existing held-out predictions,
sampled Shapley values and, optionally, an input HDF5 case. No model results
or engineering component identities are inferred when records are missing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def _normalise(frame, is_shap=False):
    frame = frame.copy()
    if is_shap and 'simulation_id' not in frame.columns and 'simulation' in frame.columns:
        frame = frame.rename(columns={'simulation': 'simulation_id'})
    required = {'simulation_id', 'model', 'fold'}
    if is_shap:
        required |= {'output', 'feature', 'shapley_value'}
    else:
        required |= {'split', 'actual_Ux_mm', 'predicted_Ux_mm', 'actual_Uy_mm', 'predicted_Uy_mm'}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
    frame['simulation_id'] = frame['simulation_id'].astype(str)
    frame['fold'] = 'fold_' + frame['fold'].astype(str).str.replace(r'^fold_', '', regex=True)
    if not is_shap:
        frame['split'] = frame['split'].astype(str).str.lower().str.strip()
    return frame


def build_knowledge_graph(predictions, shapley, simulation_id, direction,
                          selected_models=None, selected_folds=None, top_k=3):
    """Create semantic nodes and typed edges for one held-out case.

    Prediction and Shapley identifiers retain simulation, model, fold and
    response. Relative SHAP is normalized over *all* features in each
    explanation, before the top-k features are selected for display.
    """
    if direction not in ('Ux', 'Uy'):
        raise ValueError('Response direction must be Ux or Uy.')
    if top_k < 0:
        raise ValueError('The number of features cannot be negative.')
    pred = _normalise(predictions)
    pred = pred.loc[(pred['simulation_id'] == str(simulation_id)) & pred['split'].eq('test')].copy()
    if selected_models is not None:
        pred = pred.loc[pred['model'].isin(selected_models)]
    if selected_folds is not None:
        pred = pred.loc[pred['fold'].isin(selected_folds)]
    if pred.duplicated(['simulation_id', 'model', 'fold', 'split']).any():
        raise ValueError('Duplicate model/fold/simulation/split prediction records.')
    for col in (f'actual_{direction}_mm', f'predicted_{direction}_mm'):
        pred[col] = pd.to_numeric(pred[col], errors='coerce')
    pred = pred.loc[np.isfinite(pred[f'predicted_{direction}_mm'])].sort_values(['model', 'fold'])
    if pred.empty:
        raise ValueError('No finite held-out predictions match the selected case and filters.')

    explanation = None
    if shapley is not None and not shapley.empty and top_k:
        explanation = _normalise(shapley, is_shap=True)
        explanation = explanation.loc[(explanation['simulation_id'] == str(simulation_id)) &
                                      explanation['output'].astype(str).eq(direction)].copy()
        selected_keys = pred[['simulation_id', 'model', 'fold']].drop_duplicates()
        explanation = explanation.merge(selected_keys, on=['simulation_id', 'model', 'fold'],
                                        how='inner', validate='many_to_one')
        if explanation.duplicated(['simulation_id', 'model', 'fold', 'output', 'feature']).any():
            raise ValueError('Duplicate Shapley feature records for one case/model/fold/output.')
        explanation['shapley_value'] = pd.to_numeric(explanation['shapley_value'], errors='coerce')
        group = ['simulation_id', 'model', 'fold', 'output']
        explanation['_finite'] = np.isfinite(explanation['shapley_value']) & explanation['feature'].notna()
        complete = explanation.groupby(group)['_finite'].transform('all')
        sums = explanation.groupby(group)['shapley_value'].transform(lambda x: x.abs().sum(min_count=1))
        explanation['relative_shap_percent'] = np.where(complete & (sums > 0), 100 * explanation['shapley_value'] / sums, np.nan)

    nodes, edges = [], []
    node_ids = set()
    def node(node_id, kind, label, **props):
        if node_id not in node_ids:
            nodes.append({'id': node_id, 'type': kind, 'label': label, 'properties': props})
            node_ids.add(node_id)
    def edge(source, target, relation):
        edges.append({'source': source, 'target': target, 'type': relation})

    sid = str(simulation_id)
    sim_key = json.dumps(['simulation', sid], ensure_ascii=False)
    node(sim_key, 'Simulation', f'Simulation {sid}', simulation_id=sid)
    for _, record in pred.iterrows():
        model, fold = str(record['model']), str(record['fold'])
        model_key = json.dumps(['model', model], ensure_ascii=False)
        prediction_key = json.dumps(['prediction', sid, model, fold, direction, 'test'], ensure_ascii=False)
        value = float(record[f'predicted_{direction}_mm'])
        node(model_key, 'Model', model, model=model)
        node(prediction_key, 'Prediction', f'{model} · {fold}\n{direction} = {value:.3g} mm',
             simulation_id=sid, model=model, fold=fold, output=direction, split='test',
             predicted_mm=value, source='comparison_metrics_V2.csv')
        edge(sim_key, prediction_key, 'HAS_PREDICTION')
        edge(model_key, prediction_key, 'GENERATES')
        actual = record[f'actual_{direction}_mm']
        if np.isfinite(actual):
            actual = float(actual)
            response_key = json.dumps(['simulation_response', sid, direction, actual], ensure_ascii=False)
            node(response_key, 'SimulationResponse', f'OpenSees {direction}\n{actual:.3g} mm',
                 simulation_id=sid, output=direction, simulation_mm=actual,
                 source='comparison_metrics_V2.csv')
            if not any(e['source'] == sim_key and e['target'] == response_key for e in edges):
                edge(sim_key, response_key, 'HAS_SIMULATION_RESPONSE')
            edge(prediction_key, response_key, 'COMPARED_WITH')
        if explanation is None or not top_k:
            continue
        sub = explanation.loc[explanation['model'].eq(model) & explanation['fold'].eq(fold)].copy()
        sub = sub.loc[np.isfinite(sub['relative_shap_percent'])].copy()
        sub['magnitude'] = sub['relative_shap_percent'].abs()
        sub = sub.sort_values(['magnitude', 'feature'], ascending=[False, True]).head(top_k)
        for _, rec in sub.iterrows():
            feature = str(rec['feature'])
            attribution_key = json.dumps(['attribution', sid, model, fold, direction, feature], ensure_ascii=False)
            feature_key = json.dumps(['feature', feature], ensure_ascii=False)
            percentage = float(rec['relative_shap_percent'])
            raw = float(rec['shapley_value'])
            props = dict(simulation_id=sid, model=model, fold=fold, output=direction,
                         feature=feature, shapley_value_m=raw, relative_shap_percent=percentage,
                         source='shapley_sample_values.csv')
            for field in ('input_feature_mean', 'input_feature_std', 'input_feature_min', 'input_feature_max', 'permutations'):
                if field in rec and pd.notna(rec[field]):
                    val = pd.to_numeric(rec[field], errors='coerce')
                    if np.isfinite(val): props[field] = float(val)
            node(attribution_key, 'Attribution', f'{feature}\n{percentage:+.3g}%', **props)
            node(feature_key, 'Feature', feature, feature=feature)
            edge(prediction_key, attribution_key, 'HAS_SHAPLEY_ATTRIBUTION')
            edge(attribution_key, feature_key, 'FOR_INPUT_FEATURE')
    return nodes, edges


def add_hdf5_inputs(nodes, edges, hdf5_file, simulation_id):
    """Add metadata only from an HDF5 group with the exact simulation ID."""
    import h5py
    if hasattr(hdf5_file, 'seek'):
        hdf5_file.seek(0)
    with h5py.File(hdf5_file, 'r') as h5:
        sid = str(simulation_id)
        if sid not in h5:
            raise ValueError('The input HDF5 has no case with the exact selected simulation ID.')
        case = h5[sid]
        if 'inputs' not in case or 'global_features' not in case['inputs']:
            raise ValueError('The selected HDF5 case has no inputs/global_features dataset.')
        raw = case.attrs.get('metadata_json', '{}')
        if isinstance(raw, bytes): raw = raw.decode('utf-8')
        metadata = json.loads(raw)
        values = case['inputs']['global_features'][:]
        names = metadata.get('global_feature_names', [])
        if len(names) != len(values):
            raise ValueError('The HDF5 case lacks aligned global feature names; input labels cannot be inferred.')
        source_key = json.dumps(['simulation', sid], ensure_ascii=False)
        known = {n['id'] for n in nodes}
        for name, value in zip(names, values):
            if not np.isfinite(value): continue
            key = json.dumps(['input', sid, str(name)], ensure_ascii=False)
            if key not in known:
                nodes.append({'id': key, 'type': 'Input', 'label': f'{name}\n{float(value):.3g}',
                              'properties': {'name': str(name), 'value': float(value),
                                             'source': 'input HDF5'}})
                edges.append({'source': source_key, 'target': key, 'type': 'HAS_INPUT_VALUE'})
                known.add(key)
                feature_key = json.dumps(['feature', str(name)], ensure_ascii=False)
                if feature_key in known:
                    edges.append({'source': key, 'target': feature_key, 'type': 'REPRESENTS_FEATURE'})
        earthquake = metadata.get('earthquake')
        if earthquake is not None and str(earthquake).strip():
            key = json.dumps(['earthquake', str(earthquake)], ensure_ascii=False)
            nodes.append({'id': key, 'type': 'Earthquake', 'label': f'Earthquake {earthquake}',
                          'properties': {'earthquake': str(earthquake), 'source': 'input HDF5'}})
            edges.append({'source': source_key, 'target': key, 'type': 'USES_EARTHQUAKE'})
    return nodes, edges


def finite_element_topology_figure(hdf5_file, simulation_id, start=0, limit=100):
    """Show a labeled subset of the recorded finite-element graph, not inferred components."""
    import h5py
    if hasattr(hdf5_file, 'seek'): hdf5_file.seek(0)
    with h5py.File(hdf5_file, 'r') as h5:
        if str(simulation_id) not in h5:
            raise ValueError('The HDF5 has no case with the exact selected simulation ID.')
        group = h5[str(simulation_id)]
        if 'inputs' not in group or 'geometry' not in group:
            raise ValueError('The HDF5 case does not contain inputs and geometry groups.')
        inputs, geometry = group['inputs'], group['geometry']
        required = ('node_features', 'edge_index')
        if any(key not in inputs for key in required) or 'node_ids' not in geometry:
            raise ValueError('The HDF5 case is missing node features, node IDs or edge connectivity.')
        raw_metadata = group.attrs.get('metadata_json', '{}')
        if isinstance(raw_metadata, bytes): raw_metadata = raw_metadata.decode('utf-8')
        metadata = json.loads(raw_metadata)
        names = metadata.get('node_feature_names', [])
        features = np.asarray(inputs['node_features'][:])
        ids = np.asarray(geometry['node_ids'][:]).reshape(-1)
        indices = np.asarray(inputs['edge_index'][:])
    if features.ndim != 2 or features.shape[1] < 3 or len(features) != len(ids):
        raise ValueError('Node features must contain x/y/z coordinates aligned with node IDs.')
    if len(names) != features.shape[1] or any(names.count(name) != 1 for name in ('x_m','y_m','z_m')):
        raise ValueError('The HDF5 case must identify x_m, y_m and z_m in node_feature_names.')
    coordinates = features[:, [names.index('x_m'), names.index('y_m'), names.index('z_m')]]
    if indices.ndim != 2 or indices.shape[0] != 2:
        raise ValueError('Edge connectivity must have shape 2 × number of edges.')
    if not np.issubdtype(indices.dtype, np.integer) or np.any(indices < 0) or np.any(indices >= len(ids)):
        raise ValueError('Edge connectivity contains invalid node indices.')
    if len(set(map(str, ids))) != len(ids):
        raise ValueError('Node IDs in the selected case are not unique.')
    if start < 0 or start >= len(ids) or limit <= 0:
        raise ValueError(f'Start index must be between 0 and {max(len(ids)-1, 0)}.')
    end = min(len(ids), start + limit)
    xyz = np.asarray(coordinates[start:end], dtype=float)
    if not np.isfinite(xyz).all():
        raise ValueError('The selected node coordinates contain non-finite values.')
    mask = (indices[0] >= start) & (indices[0] < end) & (indices[1] >= start) & (indices[1] < end)
    selected = indices[:, mask]
    x, y, z = [], [], []
    for left, right in selected.T:
        a, b = coordinates[left], coordinates[right]
        x.extend([float(a[0]), float(b[0]), None]); y.extend([float(a[1]), float(b[1]), None]); z.extend([float(a[2]), float(b[2]), None])
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode='lines', name='Recorded graph edges',
                               line=dict(color='#a4afb9', width=2), hoverinfo='skip'))
    fig.add_trace(go.Scatter3d(x=xyz[:,0], y=xyz[:,1], z=xyz[:,2], mode='markers',
        name='OpenSees nodes', marker=dict(color='#286d9d', size=3),
        customdata=np.asarray([str(i) for i in ids[start:end]]),
        hovertemplate='Node %{customdata}<br>x=%{x:.3f}<br>y=%{y:.3f}<br>z=%{z:.3f}<extra></extra>'))
    fig.update_layout(title='Recorded finite-element connectivity', template='plotly_white', height=700,
        scene=dict(xaxis_title='X (m)', yaxis_title='Y (m)', zaxis_title='Z (m)'), margin=dict(l=0,r=0,t=60,b=0))
    return fig, {'nodes_shown': end-start, 'nodes_total': len(ids),
                 'edges_shown': int(mask.sum()), 'edges_total': int(indices.shape[1])}


def knowledge_graph_figure(nodes, edges, display_name=str):
    """Display semantic nodes in named lanes and provide hoverable relations."""
    order = ['Input', 'Earthquake', 'Simulation', 'SimulationResponse', 'Model',
             'Prediction', 'Attribution', 'Feature']
    palette = {'Simulation':'#2c5f92', 'SimulationResponse':'#3c966d', 'Model':'#70569b',
               'Prediction':'#d68132', 'Attribution':'#bf5265', 'Feature':'#5b94a1',
               'Input':'#ad9154', 'Earthquake':'#907a55'}
    groups = {kind: [n for n in nodes if n['type'] == kind] for kind in order}
    positions = {}
    for lane, kind in enumerate(order):
        group = groups[kind]
        for index, item in enumerate(group):
            positions[item['id']] = (lane * 2.25, -(index - (len(group)-1)/2))
    fig = go.Figure()
    line_x, line_y, hover_x, hover_y, hover_labels, arrows = [], [], [], [], [], []
    for rel in edges:
        if rel['source'] not in positions or rel['target'] not in positions: continue
        x0,y0 = positions[rel['source']]; x1,y1 = positions[rel['target']]
        line_x.extend([x0, x1, None]); line_y.extend([y0, y1, None])
        hover_x.append((x0+x1)/2); hover_y.append((y0+y1)/2)
        hover_labels.append(rel['type'].replace('_', ' '))
        arrows.append(dict(x=x1, y=y1, ax=x0, ay=y0, xref='x', yref='y',
                           axref='x', ayref='y', text='', showarrow=True,
                           arrowhead=3, arrowsize=0.8, arrowwidth=1, arrowcolor='#aab4bf'))
    if line_x:
        fig.add_trace(go.Scatter(x=line_x, y=line_y, mode='lines',
            line=dict(color='#aab4bf', width=1), hoverinfo='skip', showlegend=False))
        fig.add_trace(go.Scatter(x=hover_x, y=hover_y, mode='markers',
            marker=dict(size=9, color='rgba(0,0,0,0)'), customdata=hover_labels,
            hovertemplate='%{customdata}<extra></extra>', showlegend=False))
    for kind in order:
        group = groups[kind]
        if not group: continue
        info = [json.dumps(n['properties'], ensure_ascii=False, default=str) for n in group]
        labels = []
        for n in group:
            label = n['label']
            if kind in ('Model', 'Prediction'):
                model = n['properties']['model']
                label = label.replace(model, display_name(model), 1)
            labels.append(label)
        fig.add_trace(go.Scatter(x=[positions[n['id']][0] for n in group],
            y=[positions[n['id']][1] for n in group], mode='markers+text',
            text=labels, textposition='middle right',
            name=kind, marker=dict(size=13, color=palette[kind], line=dict(color='white', width=1)),
            customdata=info, hovertemplate='%{text}<br>%{customdata}<extra>%{fullData.name}</extra>'))
    fig.update_layout(template='plotly_white', title='Simulation knowledge graph',
        height=max(600, min(2400, max(len(g) for g in groups.values())*48+180)),
        margin=dict(l=25,r=180,t=80,b=40), hovermode='closest',
        legend=dict(x=1.02,y=1), xaxis=dict(visible=False, range=[-1,18]),
        yaxis=dict(visible=False), annotations=arrows)
    return fig


@st.cache_data(show_spinner=False, max_entries=4)
def _read_cached_csv(path, modification_time):
    return pd.read_csv(path, dtype={'simulation_id': str, 'simulation': str, 'fold': str})


def render_knowledge_graph(root, display_name, render_plot, load_input_database=None):
    """Streamlit tab consuming the same archive used by the journal plots."""
    st.subheader('Bridge knowledge graph')
    st.caption('Explore links among a held-out simulation, its OpenSees response, model predictions, and available sampled Shapley explanations. Hover over nodes and links for details; this graph does not imply causation.')
    try:
        root = Path(root)
        prediction_path = root / 'comparison_metrics_V2.csv'
        predictions = _normalise(_read_cached_csv(str(prediction_path), prediction_path.stat().st_mtime_ns))
        predictions = predictions.loc[predictions['split'].eq('test')].copy()
        if predictions.empty:
            st.info('The prediction archive contains no held-out test records.')
            return
        shap_path = root / 'shapley' / 'shapley_sample_values.csv'
        shapley = None
        if shap_path.is_file():
            try:
                shapley = _normalise(_read_cached_csv(str(shap_path), shap_path.stat().st_mtime_ns), is_shap=True)
            except (ValueError, OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
                st.warning(f'The Shapley sample file could not be read; prediction records remain available: {exc}')
        choices = sorted(predictions['simulation_id'].unique())
        simulation = st.selectbox('Simulation', choices, key='kg_simulation')
        direction = st.radio('Response direction', ['Ux', 'Uy'], horizontal=True, key='kg_direction')
        case = predictions.loc[predictions['simulation_id'].eq(simulation)]
        models = sorted(case['model'].dropna().unique())
        chosen_models = st.multiselect('ML models', models, default=models[:1],
                                      format_func=display_name, key='kg_models')
        folds = sorted(case['fold'].dropna().unique())
        chosen_folds = st.multiselect('Folds', folds, default=folds, key='kg_folds')
        top_k = st.slider('Maximum Shapley features per model and fold', 0, 10, 3, key='kg_top_k')
        if not chosen_models or not chosen_folds:
            st.info('Select at least one model and fold.')
            return
        try:
            nodes, edges = build_knowledge_graph(predictions, shapley, simulation, direction,
                                                 chosen_models, chosen_folds, top_k)
        except ValueError as exc:
            if not str(exc).startswith('Duplicate Shapley feature records'):
                raise
            st.warning(f'Shapley explanations are unavailable for this selection: {exc}')
            shapley = None
            nodes, edges = build_knowledge_graph(predictions, None, simulation, direction,
                                                 chosen_models, chosen_folds, top_k)
        if sum(n['type'] == 'SimulationResponse' for n in nodes) > 1:
            st.warning('The saved simulation displacement differs across selected prediction records. Each distinct recorded value is shown separately; the graph does not average them.')
        if shapley is None:
            st.info('No saved Shapley sample file is available; the graph shows prediction and simulation records only.')
        elif top_k:
            explained = {(n['properties']['model'], n['properties']['fold']) for n in nodes if n['type'] == 'Attribution'}
            missing = [(n['properties']['model'], n['properties']['fold']) for n in nodes
                       if n['type'] == 'Prediction' and (n['properties']['model'], n['properties']['fold']) not in explained]
            if missing:
                st.info('No valid saved Shapley explanation for: ' + ', '.join(f'{display_name(m)} / {f}' for m,f in missing) + '.')
        st.caption('OpenSees and prediction values are shown as saved, without the metric-specific 0.1 mm transformation. Shapley percentages are signed and normalized over the recorded features in each case/model/fold/response explanation; non-finite groups are omitted.')
        uploaded = None
        with st.expander('Optional: add actual case inputs from an HDF5 file'):
            st.caption('Choose an input HDF5 file containing the exact selected simulation ID. Only labeled global inputs and an available earthquake ID are added; no physical component types are guessed.')
            sources = ['No input database', 'Upload HDF5']
            if load_input_database is not None:
                sources.insert(1, 'Google Drive database')
            input_source = st.radio('Input data source', sources, horizontal=True, key='kg_input_source')
            if input_source == 'Upload HDF5':
                uploaded = st.file_uploader('Input HDF5', type=['h5','hdf5'], key='kg_hdf5')
            elif input_source == 'Google Drive database':
                if st.button('Connect input database', key='kg_drive_connect'):
                    try:
                        st.session_state['kg_drive_database'] = str(load_input_database())
                    except Exception as exc:
                        st.error(f'Input database could not be loaded: {type(exc).__name__}: {exc}')
                uploaded = st.session_state.get('kg_drive_database')
            if uploaded is not None:
                try:
                    nodes, edges = add_hdf5_inputs(nodes, edges, uploaded, simulation)
                except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
                    st.warning(f'Input metadata not added: {exc}')
        fig = knowledge_graph_figure(nodes, edges, display_name)
        if len(nodes) > 100:
            st.info('Many nodes are displayed. Select fewer models or fewer Shapley features to make labels easier to read.')
        render_plot(fig, use_container_width=True, key='kg_figure')
        if uploaded is not None:
            with st.expander('Optional: inspect recorded finite-element connectivity'):
                st.caption('This is the recorded finite-element graph, separate from the semantic knowledge graph above. Generic graph edges do not identify bearings, pile groups, or other components unless metadata explicitly supplies those labels.')
                show_topology = st.checkbox('Show finite-element topology', key='kg_topology_show')
                if show_topology:
                    limit = st.slider('Maximum displayed nodes', 25, 200, 100, key='kg_topology_limit')
                    start = st.number_input('Starting node index', min_value=0, value=0, step=1, key='kg_topology_start')
                    try:
                        topology, stats = finite_element_topology_figure(uploaded, simulation, start=int(start), limit=limit)
                        st.caption(f"Showing {stats['nodes_shown']:,} of {stats['nodes_total']:,} nodes and {stats['edges_shown']:,} of {stats['edges_total']:,} directed recorded edges. Edges connecting to nodes outside this subset are omitted.")
                        render_plot(topology, use_container_width=True, key='kg_topology')
                    except (ValueError, KeyError, OSError) as exc:
                        st.warning(f'Topology unavailable: {exc}')
        with st.expander('Explore graph records'):
            st.dataframe(pd.DataFrame(nodes), hide_index=True)
            st.dataframe(pd.DataFrame(edges), hide_index=True)
        payload = json.dumps({'simulation_id': simulation, 'output': direction,
                              'nodes': nodes, 'edges': edges}, ensure_ascii=False, indent=2)
        st.download_button('Download knowledge graph JSON', payload.encode(),
                           f'knowledge_graph_{simulation}_{direction}.json', 'application/json', key='kg_download')
    except (ValueError, KeyError, OSError, pd.errors.ParserError) as exc:
        st.warning(f'Knowledge graph unavailable: {exc}')
