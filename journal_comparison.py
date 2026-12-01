"""Compact journal figures for the existing V2 prediction archive."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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



def _ridgeline(data, value_column, display_name, x_title, title):
    """Plot per-model distributions with independently normalized KDE heights."""
    from scipy.stats import gaussian_kde
    rows = []
    for model, group in data.groupby('model', sort=True):
        values = pd.to_numeric(group[value_column], errors='coerce').to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values):
            rows.append((str(model), values))
    if not rows:
        raise ValueError('No finite values available for the selected distribution.')
    all_values = np.concatenate([v for _, v in rows])
    lo, hi = float(all_values.min()), float(all_values.max())
    margin = max((hi - lo) * 0.12, abs(lo) * 0.05, 0.05)
    grid = np.linspace(lo - margin, hi + margin, 250)
    fig = go.Figure()
    ticks, names = [], []
    for index, (model, values) in enumerate(rows):
        baseline = len(rows) - 1 - index
        ticks.append(baseline)
        names.append(f'{display_name(model)} (n={len(values)})')
        median = float(np.median(values))
        if len(values) >= 3 and np.unique(values).size >= 2:
            try:
                density = gaussian_kde(values)(grid)
                height = density / density.max() * 0.75
                fig.add_trace(go.Scatter(x=np.r_[grid, grid[::-1]],
                    y=np.r_[baseline + height, np.full(len(grid), baseline)],
                    mode='lines', fill='toself', line=dict(color='#286887', width=1),
                    fillcolor='rgba(91,155,192,0.5)', name=display_name(model),
                    hoverinfo='skip', showlegend=False))
            except (ValueError, np.linalg.LinAlgError):
                pass
        fig.add_trace(go.Scatter(x=values, y=np.full(len(values), baseline), mode='markers',
            marker=dict(color='#1d526f', size=5, opacity=0.55), name=display_name(model),
            hovertemplate='%{x:.3g}<extra>%{fullData.name}</extra>', showlegend=False))
        fig.add_trace(go.Scatter(x=[median, median], y=[baseline, baseline + 0.55], mode='lines',
            line=dict(color='#b13f36', width=2), name=f'{display_name(model)} median',
            hovertemplate='Median %{x:.3g}<extra>%{fullData.name}</extra>', showlegend=False))
    if lo < 0 < hi:
        fig.add_vline(x=0, line_dash='dash', line_color='gray')
    fig.update_layout(template='plotly_white', height=max(500, 52 * len(rows) + 130),
        title=title, xaxis_title=x_title, yaxis_title='Model (number of observations)',
        margin=dict(l=180, r=50, t=80, b=85))
    fig.update_yaxes(tickmode='array', tickvals=ticks, ticktext=names, showgrid=False,
        range=[-0.4, len(rows) - 0.05])
    return fig



PLOT_STYLES = ['Heatmap', 'Bubble plot', 'Grouped dot plot', 'Diverging bar chart',
               'Lollipop chart', 'Model profile lines', 'Small-multiple lines',
               'Slope chart', 'Ridgeline', 'Box-and-dot plot', 'Violin plot', 'Beeswarm plot']
DISTRIBUTION_STYLES = {'Ridgeline', 'Box-and-dot plot', 'Violin plot', 'Beeswarm plot'}


def _alternative_plot(style, table, observations, metric, display_name, x_label, value_label, title):
    """Plot grouped summaries or actual observations; preserve missing groups."""
    matrix = table.copy()
    if matrix.empty:
        raise ValueError('No data for the selected models and ranges.')
    fig = go.Figure()
    if style == 'Bubble plot':
        arr = matrix.to_numpy(dtype=float)
        bound = max(float(np.nanmax(np.abs(arr))), 1e-9)
        for model in matrix.index:
            vals = matrix.loc[model].to_numpy(dtype=float)
            sizes = 8 + 25 * np.sqrt(np.abs(vals) / bound)
            fig.add_trace(go.Scatter(x=list(matrix.columns), y=[model] * len(vals), mode='markers',
                marker=dict(size=sizes, color=vals, colorscale='RdBu_r', cmin=-bound, cmax=bound,
                            showscale=model == matrix.index[0], colorbar=dict(title=value_label)),
                name=str(model), showlegend=False,
                customdata=vals, hovertemplate='%{y}<br>%{x}<br>%{customdata:.3g}<extra></extra>'))
        fig.update_yaxes(autorange='reversed', title='Model')
        fig.update_xaxes(title=x_label)
        fig.add_annotation(text='Circle area increases with magnitude; color shows signed value',
                           x=0, y=1.08, xref='paper', yref='paper', showarrow=False, xanchor='left')
    elif style == 'Grouped dot plot':
        for model in matrix.index:
            fig.add_trace(go.Scatter(x=matrix.loc[model].to_numpy(), y=list(matrix.columns),
                mode='markers', name=str(model), marker=dict(size=8)))
        fig.update_xaxes(title=value_label, zeroline=True)
        fig.update_yaxes(title=x_label, autorange='reversed')
    elif style in ('Diverging bar chart', 'Lollipop chart'):
        for col in matrix.columns:
            values = matrix[col].to_numpy(dtype=float)
            if style == 'Diverging bar chart':
                fig.add_trace(go.Bar(x=values, y=list(matrix.index), orientation='h', name=str(col)))
            else:
                x, y = [], []
                for model, value in zip(matrix.index, values):
                    if np.isfinite(value):
                        x.extend([0, value, None]); y.extend([model, model, None])
                fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name=str(col), showlegend=False))
                fig.add_trace(go.Scatter(x=values, y=list(matrix.index), mode='markers', name=str(col)))
        fig.update_layout(barmode='group')
        fig.update_xaxes(title=value_label, zeroline=True)
        fig.update_yaxes(title='Model', autorange='reversed')
    elif style == 'Model profile lines':
        for model in matrix.index:
            fig.add_trace(go.Scatter(x=list(matrix.columns), y=matrix.loc[model].to_numpy(),
                                     mode='lines+markers', connectgaps=False, name=str(model)))
        fig.update_xaxes(title=x_label, type='category')
        fig.update_yaxes(title=value_label, zeroline=True)
    elif style in ('Small-multiple lines', 'Slope chart'):
        columns = list(matrix.columns)
        if style == 'Slope chart':
            if len(columns) < 2:
                raise ValueError('Select at least two ranges or folds for a slope chart.')
            columns = [columns[0], columns[-1]]
        n = len(matrix)
        fig = make_subplots(rows=(n+2)//3, cols=3, subplot_titles=[str(m) for m in matrix.index])
        for i, model in enumerate(matrix.index):
            fig.add_trace(go.Scatter(x=columns, y=matrix.loc[model, columns].to_numpy(),
                mode='lines+markers', connectgaps=False, name=str(model), showlegend=False),
                row=i//3+1, col=i%3+1)
        fig.update_xaxes(type='category', tickangle=-30)
        fig.update_yaxes(title_text=value_label, zeroline=True)
    elif style in DISTRIBUTION_STYLES:
        if style == 'Ridgeline':
            return _ridgeline(observations, metric, display_name, value_label, title)
        for model, group in observations.groupby('model', sort=True):
            values = pd.to_numeric(group[metric], errors='coerce').to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            name = f'{display_name(model)} (n={len(values)})'
            if style == 'Box-and-dot plot':
                fig.add_trace(go.Box(x=values, name=name, orientation='h', boxpoints='all', jitter=0.35,
                                     pointpos=0, marker=dict(size=5, opacity=0.45)))
            elif style == 'Violin plot':
                if len(values) >= 3 and np.unique(values).size >= 2:
                    fig.add_trace(go.Violin(x=values, name=name, orientation='h', box_visible=True,
                                            meanline_visible=True, points='all', jitter=0.3))
                else:
                    fig.add_trace(go.Scatter(x=values, y=[name]*len(values), mode='markers', name=name))
            else:
                # Strip with deterministic vertical jitter: no synthetic observations.
                rng = np.random.default_rng(123 + len(fig.data))
                y = np.full(len(values), len(fig.data), dtype=float) + rng.uniform(-.22, .22, len(values))
                fig.add_trace(go.Scatter(x=values, y=y, mode='markers', name=name,
                                         marker=dict(size=6, opacity=.55)))
        if style == 'Beeswarm plot':
            fig.update_yaxes(tickmode='array', tickvals=list(range(len(fig.data))),
                             ticktext=[trace.name for trace in fig.data])
        fig.update_xaxes(title=value_label, zeroline=True)
        fig.update_yaxes(title='Model (number of observations)')
    else:
        raise ValueError(f'Unsupported plot style: {style}')
    fig.update_layout(template='plotly_white', title=title,
        height=max(520, (len(matrix)+2)//3 * 245 if style in ('Small-multiple lines', 'Slope chart') else len(matrix)*38+160),
        margin=dict(l=155, r=60, t=85, b=130))
    return fig


def _style_selector(scope):
    return st.selectbox('Figure style', PLOT_STYLES, key=f'journal_style_{scope}')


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
    chosen_splits = st.multiselect('Datasets to display', ['train', 'validation', 'test'],
                                   default=['train', 'validation', 'test'],
                                   format_func=lambda split: {'train': 'Training', 'validation': 'Validation', 'test': 'Testing'}[split],
                                   key='journal_datasets')
    part = data.loc[data['split'].isin(chosen_splits)].copy()
    if not chosen_splits:
        st.info('Select at least one dataset.')
    elif part.empty:
        st.info('No predictions are available for the selected datasets.')
    else:
        available = set(part['split'].unique())
        missing = [s for s in chosen_splits if s not in available]
        if missing:
            st.warning('No predictions available for: ' + ', '.join(missing))
        # Keep datasets independent in all styles; group summaries before labeling.
        fold_mae = part.groupby(['model', 'split', 'fold'], as_index=False)['abs_error'].mean()
        fold_mae['model_split'] = fold_mae.apply(
            lambda row: f"{display_name(row['model'])} / {row['split'].title()}", axis=1)
        table = fold_mae.pivot(index='model_split', columns='fold', values='abs_error')
        observations = fold_mae.copy()
        observations['model'] = observations['model_split']
        title = f'Fold MAE by dataset — peak |{direction}|'
        style = _style_selector('fold')
        if style == 'Heatmap':
            fig = _heatmap(table, 'MAE (mm)', x_title='Fold', plot_title=title)
        else:
            st.caption('Each labeled series represents one model and one dataset. For distribution plots each observation is one fold MAE; no datasets are pooled. Training and validation simulations may recur across folds. Curves are independently scaled; sparse or identical values are shown as points.')
            fig = _alternative_plot(style, table, observations, 'abs_error', str, 'Fold', 'Fold MAE (mm)', title)
        render_plot(fig, use_container_width=True, key='journal_fold_selected_plot')
        st.download_button('Download fold MAE CSV', fold_mae.to_csv(index=False).encode(), 'journal_fold_mae.csv', 'text/csv', key='journal_fold_download')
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
            style = _style_selector(plot_type)
            if style == 'Heatmap':
                fig = _heatmap(table, label, 'RdBu_r' if plot_type == 'shapley' else 'YlOrRd', plot_type == 'shapley', x_title=_feature_label(feature) + ' — mean value range', plot_title=f'{label} — peak |{direction}|')
            else:
                chosen_rows = rows
                if style in DISTRIBUTION_STYLES:
                    available_ranges = [str(x) for x in rows['bin'].cat.categories if (rows['bin'].astype(str) == str(x)).any()]
                    selected_range = st.selectbox('Feature range for distribution', ['All ranges'] + available_ranges, key=f'journal_{plot_type}_range')
                    chosen_rows = rows if selected_range == 'All ranges' else rows.loc[rows['bin'].astype(str).eq(selected_range)]
                    st.caption('One observation per model/fold/case. Red ridgeline = median; ridge heights are independently normalized. Sparse or identical data are displayed as points. Cases may recur across folds.')
                    value_label = 'Absolute prediction error (mm)' if plot_type == 'error' else 'Relative Shapley contribution (%)'
                else:
                    value_label = label
                    if style in ('Model profile lines', 'Small-multiple lines'):
                        st.caption('Lines connect displayed range summaries as visual guides; they do not establish values between ranges.')
                    if style == 'Slope chart':
                        st.caption('Slope charts compare the first and last displayed ranges only.')
                fig = _alternative_plot(style, table, chosen_rows, metric, display_name, _feature_label(feature) + ' — mean value range', value_label, f'{_feature_label(feature)} — peak |{direction}|')
            render_plot(fig, use_container_width=True, key=f'journal_{plot_type}_selected_plot')
            with st.expander('Show case counts by model and range'):
                st.dataframe(counts.fillna(0).astype(int))
            st.download_button('Download values and counts CSV', rows.to_csv(index=False).encode(), f'journal_{plot_type}_records.csv', 'text/csv', key=f'journal_{plot_type}_download')
        except Exception as exc:
            st.warning(f'This figure could not be produced: {exc}')
