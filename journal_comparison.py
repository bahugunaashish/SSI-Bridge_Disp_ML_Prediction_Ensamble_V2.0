"""Compact journal figures for the existing V2 prediction archive."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def _heatmap(table, title, colorscale='YlOrRd', centered=False, x_title='Fold', plot_title=''):
    values = table.to_numpy(dtype=float)
    kwargs = dict(z=values, x=list(table.columns), y=list(table.index), colorscale=colorscale,
                  colorbar=dict(title=title), hovertemplate='%{y}<br>%{x}<br>Value: %{z:.2f}<extra></extra>')
    if centered:
        bound = np.nanmax(np.abs(values)) if np.isfinite(values).any() else 1
        kwargs.update(zmin=-max(bound, 1e-9), zmax=max(bound, 1e-9), zmid=0)
    fig = go.Figure(go.Heatmap(**kwargs))
    for i, name in enumerate(table.index):
        for j, col in enumerate(table.columns):
            v = values[i, j]
            fig.add_annotation(x=col, y=name, text=f'{v:.2f}' if np.isfinite(v) else '—',
                               showarrow=False, font=dict(size=10))
    fig.update_layout(template='plotly_white', height=max(460, 35*len(table)+160),
                      margin=dict(l=160, r=80, t=70, b=120), title=plot_title, xaxis_title=x_title)
    fig.update_yaxes(autorange='reversed', title='Model')
    return fig


def _bins(values, n):
    v = pd.to_numeric(values, errors='coerce')
    if v.dropna().nunique() < 2:
        raise ValueError('At least two distinct finite feature values are needed.')
    edges = np.linspace(v.min(), v.max(), n + 1)
    def label_value(value):
        if 0 < abs(value) < 0.001:
            return f'{value:.3e}'
        return f'{value:.3f}'.rstrip('0').rstrip('.')
    labels = [f'{label_value(left)}–{label_value(right)}' for left, right in zip(edges[:-1], edges[1:])]
    if len(set(labels)) != len(labels):
        labels = [f'{label} (range {i+1})' for i, label in enumerate(labels)]
    return pd.cut(v, bins=edges, labels=labels, include_lowest=True, duplicates='drop')


def _plot_table(df, value, index='model', column='bin', agg='mean'):
    return df.pivot_table(index=index, columns=column, values=value, aggfunc=agg, observed=True).rename(columns=str)


def _feature_label(feature):
    """Preserve the saved feature identity; add units only where identifiable."""
    name = str(feature)
    lower = name.lower()
    pretty = name.replace('_', ' ')
    if 'pga' in lower:
        if 'm_per_s2' in lower:
            return pretty + ' (m/s²)'
        if lower.endswith('_g') or lower == 'pga':
            return pretty + ' (g)'
    if 'arias' in lower and ('intensity' in lower or 'energy' in lower):
        return pretty + ' (m/s)'
    return pretty


def render_journal_comparison(root, display_name, render_plot, zero_small_displacements):
    st.subheader('Journal figures — model comparisons')
    st.caption('Metrics are calculated from the selected saved predictions; blank cells mean data are unavailable. Error = predicted − reference.')
    direction = st.radio('Response direction', ['Ux', 'Uy'], horizontal=True, key='journal_direction')
    n_bins = st.slider('Number of equal-width feature ranges', 2, 10, 5, key='journal_bins')
    st.caption('Simulation and predicted displacement magnitudes below 0.1 mm are set to zero before metric calculation.')
    try:
        pred = pd.read_csv(root / 'overfitting_predictions_V2.csv')
        held = pd.read_csv(root / 'comparison_metrics_V2.csv')
        for f in (pred, held):
            f['simulation_id'] = f['simulation_id'].astype(str)
            f['fold'] = f['fold'].astype(str).str.replace(r'^fold_', '', regex=True).radd('fold_')
            f['split'] = f['split'].astype(str).str.lower().str.strip()
        # Held-out archive contains all available models; avoid counting duplicate base predictions.
        held = held[held['split'].eq('test')]
        data = pd.concat([pred[~pred['split'].eq('test')], held], ignore_index=True)
        a, p = f'actual_{direction}_mm', f'predicted_{direction}_mm'
        data[a] = pd.to_numeric(data[a], errors='coerce'); data[p] = pd.to_numeric(data[p], errors='coerce')
        for col in (a, p):
            data[col] = zero_small_displacements(data[col])
        data['abs_error'] = (data[p] - data[a]).abs()
        if data.duplicated(['simulation_id','model','fold','split']).any():
            raise ValueError('Duplicate model/fold/split/simulation predictions; cannot summarize reliably.')
    except Exception as exc:
        st.error(f'Could not load prediction data: {exc}')
        return
    st.markdown('### 1. Error by model, fold and data split')
    st.caption('MAE in mm. Fold-level summaries; train and validation cases may recur across folds. Held-out rows come from the range ensemble archive.')
    split = st.selectbox('Dataset', ['test', 'validation', 'train'], key='journal_split')
    part = data[data['split'].eq(split)]
    if part.empty:
        st.info('No predictions are available for this split.')
    else:
        table = part.pivot_table(index='model', columns='fold', values='abs_error', aggfunc='mean').rename(index=display_name)
        render_plot(_heatmap(table, 'MAE (mm)', x_title='Fold', plot_title=f'{split.title()} MAE — peak |{direction}|'), use_container_width=True, key='journal_fold_heatmap')
        st.download_button('Download fold MAE CSV', table.to_csv().encode(), 'journal_fold_mae.csv', 'text/csv', key='journal_fold_download')
    st.markdown('### 2–3. Feature-range error and Shapley contributions')
    st.caption('Uses saved Shapley sample feature summaries, not necessarily all simulations. The error plot is restricted to matching held-out model/fold/case records.')
    try:
        s = pd.read_csv(root / 'shapley' / 'shapley_sample_values.csv').rename(columns={'simulation':'simulation_id'})
        s['simulation_id'] = s['simulation_id'].astype(str)
        s['fold'] = s['fold'].astype(str).str.replace(r'^fold_', '', regex=True).radd('fold_')
        for c in ['shapley_value','input_feature_mean']:
            s[c] = pd.to_numeric(s[c], errors='coerce')
        keys = ['simulation_id','model','fold','output']
        denominator = s.groupby(keys)['shapley_value'].transform(lambda x: x.abs().sum(min_count=1))
        s['relative_shap'] = np.where(denominator > 0, 100 * s['shapley_value'] / denominator, np.nan)
        s = s[s['output'].astype(str).eq(direction)]
        if s.empty: raise ValueError('No Shapley samples for the selected response.')
        features = sorted(s['feature'].dropna().astype(str).unique())
    except Exception as exc:
        st.warning(f'Feature and Shapley plots unavailable: {exc}')
        return
    for plot_type, default_term in [('error','arias'),('shapley','pga')]:
        try:
            st.markdown('### ' + ('2. Prediction error versus feature range' if plot_type == 'error' else '3. Shapley contribution versus feature range'))
            matching = [i for i, name in enumerate(features) if default_term in name.lower()]
            feature = st.selectbox('Input feature', features, index=matching[0] if matching else 0, key=f'journal_feature_{plot_type}')
            rows = s[s['feature'].eq(feature)].copy()
            if rows.duplicated(keys).any(): raise ValueError('Duplicate Shapley records for the selected feature.')
            if plot_type == 'error':
                rows = rows.merge(data[data['split'].eq('test')][['simulation_id','model','fold','abs_error']], on=['simulation_id','model','fold'], how='inner', validate='one_to_one')
                metric, label, agg = 'abs_error', 'MAE (mm)', 'mean'
            else:
                metric, label, agg = 'relative_shap', 'Median relative contribution (%)', 'median'
                st.caption('Signed percentage of total absolute feature contribution for each explanation; not percentage of displacement. These values describe model behavior relative to its baseline.')
            rows = rows[np.isfinite(rows['input_feature_mean']) & np.isfinite(rows[metric])].copy()
            if rows.empty: raise ValueError('No matching finite data for this feature.')
            rows['bin'] = _bins(rows['input_feature_mean'], n_bins)
            table = _plot_table(rows, metric, agg=agg).rename(index=display_name)
            counts = _plot_table(rows.assign(count=1), 'count', agg='sum').rename(index=display_name)
            st.caption(f'{len(rows):,} model/fold/case records; {rows.simulation_id.nunique():,} unique simulations. Feature values use the saved input_feature_mean; confirm its units in the source data.')
            render_plot(_heatmap(table, label, 'RdBu_r' if plot_type == 'shapley' else 'YlOrRd', plot_type == 'shapley', x_title=_feature_label(feature) + ' — mean value range', plot_title=f'{label} — peak |{direction}|'), use_container_width=True, key=f'journal_{plot_type}_heatmap')
            with st.expander('Show case counts by model and range'):
                st.dataframe(counts.fillna(0).astype(int))
            st.download_button('Download values and counts CSV', rows.to_csv(index=False).encode(), f'journal_{plot_type}_records.csv', 'text/csv', key=f'journal_{plot_type}_download')
        except Exception as exc:
            st.warning(f'This figure could not be produced: {exc}')
