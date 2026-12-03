"""Compact journal figures for the existing V2 prediction archive."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


def _journal_axis_frame(fig):
    """Match the framed axes and outward ticks used elsewhere in the app."""
    frame = dict(showline=True, mirror=True, linecolor='#222222', linewidth=1.2,
                 ticks='outside', ticklen=5, tickcolor='#222222', automargin=True)
    fig.update_xaxes(**frame)
    fig.update_yaxes(**frame)
    return fig


def _top_shapley_features(all_features, shown_cases, keys, limit=30, mode='absolute'):
    """Rank all features for the case cohort shown in the individual plot.

    Average signed and absolute percentages within each model, then average
    those model means equally. Missing model/feature combinations stay missing.
    """
    cases = shown_cases[keys].drop_duplicates()
    data = all_features.merge(cases, on=keys, how='inner', validate='many_to_one')
    if data.duplicated(keys + ['feature']).any():
        raise ValueError('Duplicate Shapley records for a model, fold, case and feature.')
    data = data.dropna(subset=['feature', 'model']).copy()
    data['relative_shap'] = pd.to_numeric(data['relative_shap'], errors='coerce')
    data = data.loc[np.isfinite(data['relative_shap'])].copy()
    if data.empty:
        raise ValueError('No finite Shapley contributions for the displayed cases.')
    data['absolute_relative_shap'] = data['relative_shap'].abs()
    by_model = (data.groupby(['feature', 'model'], as_index=False, sort=True)
                .agg(mean_absolute_relative_shap=('absolute_relative_shap', 'mean'),
                     mean_signed_relative_shap=('relative_shap', 'mean'),
                     observations=('absolute_relative_shap', 'size')))
    ranking = (by_model.groupby('feature', as_index=False, sort=True)
               .agg(mean_absolute_relative_shap=('mean_absolute_relative_shap', 'mean'),
                    mean_signed_relative_shap=('mean_signed_relative_shap', 'mean'),
                    models=('model', 'nunique'), observations=('observations', 'sum')))
    if mode not in ('signed', 'absolute'):
        raise ValueError('Unsupported Shapley contribution mode.')
    score = 'mean_signed_relative_shap' if mode == 'signed' else 'mean_absolute_relative_shap'
    ranking = (ranking.assign(_rank_magnitude=ranking[score].abs())
               .sort_values(['_rank_magnitude', 'feature'], ascending=[False, True], kind='stable')
               .drop(columns='_rank_magnitude'))
    if limit is not None:
        ranking = ranking.head(limit)
    return ranking, by_model[by_model['feature'].isin(ranking['feature'])].copy()


def _select_shapley_features(ranked_features):
    """Default to the top 15 and retain valid user selections across reruns."""
    selection_key = 'journal_top_shap_selected_features'
    if selection_key not in st.session_state:
        st.session_state[selection_key] = ranked_features[:15]
    else:
        available_features = set(ranked_features)
        st.session_state[selection_key] = [
            feature for feature in st.session_state[selection_key]
            if feature in available_features]
    if st.button('Reset selection to top 15', key='journal_top_shap_reset'):
        st.session_state[selection_key] = ranked_features[:15]
    return st.multiselect(
        'Input features to show', sorted(ranked_features), key=selection_key,
        help='Starts with the top 15; add or remove any feature with available data.')


def _shapley_model_coverage(expected_models, source, selected_feature_rows, shown_cases, keys, display_name):
    """Explain why a prediction model does or does not appear in this plot."""
    def counts(frame):
        if frame.empty:
            return pd.Series(dtype='int64')
        return frame[keys].drop_duplicates().groupby('model', sort=True).size()
    source_counts = counts(source)
    finite_counts = counts(source.loc[np.isfinite(pd.to_numeric(source['relative_shap'], errors='coerce'))])
    feature_counts = counts(selected_feature_rows)
    shown_counts = counts(shown_cases)
    models = sorted(set(expected_models) | set(source['model'].dropna()))
    records = []
    for model in models:
        n_source = int(source_counts.get(model, 0))
        n_finite = int(finite_counts.get(model, 0))
        n_feature = int(feature_counts.get(model, 0))
        n_shown = int(shown_counts.get(model, 0))
        if not n_source:
            status = 'No saved Shapley records for this response'
        elif not n_finite:
            status = 'No finite relative contributions for this response'
        elif not n_feature:
            status = 'No valid data for the selected feature'
        elif not n_shown:
            status = 'No cases in the displayed feature range'
        else:
            status = 'Shown'
        records.append({'Model': display_name(model), 'Status': status,
                        'Saved cases': n_source, 'Valid feature cases': n_feature,
                        'Displayed cases': n_shown})
    return pd.DataFrame(records, columns=['Model', 'Status', 'Saved cases',
                                          'Valid feature cases', 'Displayed cases'])


def _top_shapley_plot(ranking, by_model, display_name, direction, show_models=True,
                      style='Bar chart', stem_width=40, feature_order=None, model_order=None,
                      extra_spacing=0, bar_thickness=72, mode='absolute'):
    """Display the top features and, optionally, their per-model averages."""
    features = ranking['feature'].astype(str).tolist()
    if mode not in ('signed', 'absolute'):
        raise ValueError('Unsupported Shapley contribution mode.')
    score = 'mean_signed_relative_shap' if mode == 'signed' else 'mean_absolute_relative_shap'
    score_label = 'Mean signed relative Shapley contribution (%)' if mode == 'signed' else 'Mean absolute relative Shapley contribution (%)'
    hover_label = 'Mean signed contribution' if mode == 'signed' else 'Mean absolute contribution'
    # Numeric positions leave space between bars even when their width exceeds
    # one category unit. Increase the canvas proportionally to preserve scale.
    bar_row_height = max(82.5, bar_thickness + 10) + extra_spacing
    bar_positions = {feature: i * bar_row_height / 55 for i, feature in enumerate(features)}
    feature_colors = ['#4e79a7', '#f28e2b', '#59a14f', '#e15759', '#b07aa1',
                      '#76b7b2', '#edc948', '#ff9da7', '#9c755f', '#86bc86',
                      '#8c9ed1', '#d37295', '#b6992d', '#499894', '#a0cbe8',
                      '#9e5e3b', '#b276b2', '#4c9d57', '#f1a55f', '#7089b3',
                      '#cd6456', '#68a99b', '#dcabc4', '#827b32', '#bd7957',
                      '#8a83b9', '#daa932', '#51999e', '#b37477', '#92a45b']
    all_features = feature_order if feature_order is not None else features
    color_map = {str(feature): (feature_colors[i] if i < len(feature_colors)
                 else f'hsl({(i * 137.508) % 360:.2f},55%,55%)')
                 for i, feature in enumerate(all_features)}
    fig = go.Figure()
    if style == 'Lollipop chart':
        for index, row in enumerate(ranking.itertuples(index=False)):
            value, feature = getattr(row, score), str(row.feature)
            color = color_map[feature]
            fig.add_trace(go.Scatter(x=[0, value], y=[feature, feature],
                mode='lines', line=dict(color=color, width=stem_width),
                showlegend=False, hoverinfo='skip'))
            fig.add_trace(go.Scatter(x=[value], y=[feature], mode='markers',
                name='Average across models', marker=dict(color=color, size=11,
                                                         line=dict(color='#222222', width=1)),
                customdata=[[row.models, row.observations]],
                showlegend=False,
                hovertemplate='%{y}<br>' + hover_label + ': %{x:.3f}%'
                              '<br>Models: %{customdata[0]}<br>Observations: %{customdata[1]}<extra></extra>'))
    else:
        fig.add_trace(go.Bar(
            x=ranking[score],
            y=[bar_positions[feature] for feature in features], orientation='h',
            name='Average across models',
            marker_color=[color_map[feature] for feature in features],
            width=bar_thickness / 55,
            customdata=ranking[['models', 'observations', 'feature']].to_numpy(),
            hovertemplate='%{customdata[2]}<br>' + hover_label + ': %{x:.3f}%'
                          '<br>Models: %{customdata[0]}<br>Observations: %{customdata[1]}<extra></extra>'))
    if show_models:
        symbols = ['circle', 'square', 'diamond', 'triangle-up', 'triangle-down',
                   'triangle-left', 'triangle-right', 'star', 'pentagon',
                   'hexagon', 'hexagon2', 'octagon', 'diamond-wide',
                   'diamond-tall', 'star-diamond']
        model_indices = {model: i for i, model in enumerate(
            model_order if model_order is not None else sorted(by_model['model'].unique()))}
        for index, (model, part) in enumerate(by_model.groupby('model', sort=True)):
            index = model_indices[model]
            fig.add_trace(go.Scatter(
                x=part[score],
                y=part['feature'].astype(str).map(bar_positions) if style == 'Bar chart'
                  else part['feature'].astype(str),
                mode='markers', name=display_name(model),
                marker=dict(color='#000000' if index % 2 == 0 else '#ffffff', size=9,
                            symbol=symbols[index % len(symbols)],
                            line=dict(color='#000000', width=1.2)),
                customdata=part[['observations', 'feature']].to_numpy(),
                hovertemplate='%{customdata[1]}<br>' + hover_label + ': %{x:.3f}%'
                              '<br>Observations: %{customdata[0]}<extra>%{fullData.name}</extra>'))
    fig.update_layout(template='plotly_white',
        title=f'Selected {len(features)} features — peak |{direction}|',
        xaxis_title=score_label,
        yaxis_title='Input feature',
        height=max(440, int((bar_row_height if style == 'Bar chart'
                             else 55 + extra_spacing) * len(features) + 150)),
        margin=dict(l=180, r=80, t=75, b=80), barmode='overlay',
        legend=dict(x=0.99, y=0.99, xanchor='right', yanchor='top',
                    bgcolor='rgba(255,255,255,0.88)', bordercolor='#444444', borderwidth=1))
    if style == 'Bar chart':
        fig.update_yaxes(tickmode='array', tickvals=list(bar_positions.values()),
                         ticktext=features, autorange='reversed')
    else:
        fig.update_yaxes(categoryorder='array', categoryarray=features, autorange='reversed')
    if mode == 'signed':
        fig.add_vline(x=0, line_color='#333333', line_width=1, layer='below')
    return fig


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
            sizes = np.where(np.isfinite(vals), 8 + 25 * np.sqrt(np.abs(vals) / bound), 0)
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



METRIC_CHOICES = {'MAE (mm)': 5, 'RMSE (mm)': 2, 'R²': 0,
                  'MAPE (%)': 1, 'sMAPE (%)': 6, 'Error SD (mm)': 3}


def _metric_summary(data, group_columns, actual_col, predicted_col, metric_fn):
    """Use the app's existing metric definitions for every group."""
    result = []
    for keys, group in data.groupby(group_columns, observed=True, sort=True, dropna=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        actual = pd.to_numeric(group[actual_col], errors='coerce').to_numpy(dtype=float)
        predicted = pd.to_numeric(group[predicted_col], errors='coerce').to_numpy(dtype=float)
        valid = np.isfinite(actual) & np.isfinite(predicted)
        metrics = metric_fn(actual[valid], predicted[valid])
        result.append({**dict(zip(group_columns, keys)),
                       **{name: metrics[index] for name, index in METRIC_CHOICES.items()},
                       'N': int(valid.sum()), 'MAPE valid cases': int(metrics[4])})
    return pd.DataFrame(result, columns=[*group_columns, *METRIC_CHOICES, 'N', 'MAPE valid cases'])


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



def _relative_distribution_records(held, direction):
    """Prepare held-out peak-displacement pairs using a 0.1 mm ratio floor."""
    actual = f'actual_{direction}_mm'
    predicted = f'predicted_{direction}_mm'
    required = ['simulation_id', 'model', 'fold', actual, predicted]
    missing = [c for c in required if c not in held.columns]
    if missing:
        raise ValueError(f'Missing prediction columns: {missing}')
    data = held[required].copy()
    for name in (actual, predicted):
        data[name] = pd.to_numeric(data[name], errors='coerce')
    good = np.isfinite(data[actual]) & np.isfinite(data[predicted]) & (data[actual] >= 0) & (data[predicted] >= 0)
    invalid_count = int((~good).sum())
    data = data.loc[good].copy()
    data['simulation_floored_mm'] = data[actual].clip(lower=0.1)
    data['prediction_floored_mm'] = data[predicted].clip(lower=0.1)
    data['simulation_floored'] = data[actual] < 0.1
    data['prediction_floored'] = data[predicted] < 0.1
    data['prediction_ratio'] = data['prediction_floored_mm'] / data['simulation_floored_mm']
    data['signed_relative_error_pct'] = 100 * (data['prediction_ratio'] - 1)
    return data, invalid_count


def _relative_distribution_plot(data, measure, style, display_name, title):
    axis_label = 'Prediction / simulation' if measure == 'prediction_ratio' else 'Signed relative error (%)'
    reference = 1.0 if measure == 'prediction_ratio' else 0.0
    fig = go.Figure()
    groups = list(data.groupby('model', sort=True))
    for model, group in groups:
        values = group[measure].to_numpy(dtype=float)
        label = display_name(model)
        if style == 'Box plot':
            fig.add_trace(go.Box(x=values, name=label, orientation='h', boxpoints='outliers',
                                 marker=dict(size=5), boxmean=True))
        elif style == 'Violin plot':
            if len(values) >= 3 and np.unique(values).size >= 2:
                fig.add_trace(go.Violin(x=values, name=label, orientation='h', box_visible=True,
                                        meanline_visible=True, points=False))
            else:
                fig.add_trace(go.Scatter(x=values, y=[label]*len(values), mode='markers', name=label))
        else:
            fig.add_trace(go.Histogram(x=values, name=label, opacity=0.5, histnorm='percent'))
    fig.add_vline(x=reference, line_dash='dash', line_color='#333333')
    fig.update_layout(template='plotly_white', title=title, xaxis_title=axis_label,
                      yaxis_title='ML model' if style != 'Histogram' else 'Percent within model (%)',
                      height=max(550, 40*len(groups)+160), barmode='overlay',
                      margin=dict(l=150, r=40, t=80, b=80))
    if style != 'Histogram': fig.update_yaxes(autorange='reversed')
    return fig



def _relative_median_plot(data, measure, display_name, title):
    """Show the case-level median of each model's floored held-out values."""
    stats = data.groupby('model', sort=True)[measure].agg(['median', 'count']).reset_index()
    labels = stats['model'].map(display_name).tolist()
    values = stats['median'].to_numpy(dtype=float)
    counts = stats['count'].to_numpy(dtype=int)
    reference = 1.0 if measure == 'prediction_ratio' else 0.0
    axis_label = 'Median prediction / simulation ratio' if measure == 'prediction_ratio' else 'Median signed relative error (%)'
    fig = go.Figure(go.Scatter(x=values, y=labels, mode='markers+text',
        marker=dict(color='#1f6c9e', size=10), text=[f'{v:.3f}' for v in values],
        textposition='middle right', customdata=counts,
        hovertemplate='%{y}<br>Median: %{x:.3f}<br>Cases: %{customdata}<extra></extra>',
        name='Median'))
    fig.add_vline(x=reference, line_dash='dash', line_color='#333333')
    fig.update_layout(template='plotly_white', title=title, xaxis_title=axis_label,
        yaxis_title='ML model', height=max(500, 40*len(stats)+150),
        margin=dict(l=160, r=80, t=80, b=80), showlegend=False)
    fig.update_yaxes(autorange='reversed')
    fig.update_xaxes(automargin=True)
    return fig


def render_journal_comparison(root, display_name, render_plot, zero_small_displacements, metric_values):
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
    st.markdown('### 1. Performance by model, fold and data split')
    st.caption('Fold-level summaries; train and validation cases may recur across folds. Held-out rows come from the range ensemble archive.')
    fold_metric = st.selectbox('Performance metric — fold comparison', list(METRIC_CHOICES), key='journal_fold_metric')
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
        fold_mae = _metric_summary(part, ['model', 'split', 'fold'], a, p, metric_values)
        fold_mae['model_split'] = fold_mae.apply(
            lambda row: f"{display_name(row['model'])} / {row['split'].title()}", axis=1)
        table = fold_mae.pivot(index='model_split', columns='fold', values=fold_metric)
        if not np.isfinite(table.to_numpy(dtype=float)).any():
            st.warning(f'{fold_metric} is undefined for the selected data; select another metric or dataset.')
            table = pd.DataFrame()
        observations = fold_mae.copy()
        observations['model'] = observations['model_split']
        title = f'Fold {fold_metric} by dataset — peak |{direction}|'
        style = _style_selector('fold')
        if table.empty:
            st.info('No finite metric values to plot.')
        elif style == 'Heatmap':
            fig = _heatmap(table, fold_metric, x_title='Fold', plot_title=title)
        else:
            st.caption('Each labeled series represents one model and one dataset. For distribution plots each observation is one fold metric; no datasets are pooled. Training and validation simulations may recur across folds. Curves are independently scaled; sparse or identical values are shown as points.')
            fig = _alternative_plot(style, table, observations, fold_metric, str, 'Fold', f'Fold {fold_metric}', title)
        if not table.empty:
            render_plot(_journal_axis_frame(fig), use_container_width=True, key='journal_fold_selected_plot')
        st.download_button('Download fold metrics CSV', fold_mae.to_csv(index=False).encode(), 'journal_fold_metrics.csv', 'text/csv', key='journal_fold_download')
    st.markdown('### Signed relative error or prediction-ratio distributions')
    st.caption('Held-out predictions only. Each simulated and predicted peak displacement below 0.1 mm is replaced by 0.1 mm for this figure only. Two values below the floor therefore have ratio 1 and relative error 0%. Other app metrics retain their existing threshold.')
    try:
        relative_data, excluded = _relative_distribution_records(held, direction)
        if relative_data.empty:
            st.info('No finite, nonnegative held-out displacement pairs are available.')
        else:
            names = sorted(relative_data['model'].unique())
            selected = st.multiselect('Models for error distributions', names, default=names,
                                      format_func=display_name, key='journal_ratio_models')
            metric_choice = st.radio('Distribution measure', ['Signed relative error (%)', 'Prediction / simulation ratio'],
                                     horizontal=True, key='journal_ratio_metric')
            style = st.selectbox('Distribution plot style', ['Box plot', 'Violin plot', 'Histogram'], key='journal_ratio_style')
            selected_data = relative_data[relative_data['model'].isin(selected)].copy()
            if selected_data.empty:
                st.info('Select at least one model.')
            else:
                measure = 'prediction_ratio' if metric_choice.startswith('Prediction') else 'signed_relative_error_pct'
                st.caption(f"{len(selected_data):,} model/fold/case pairs; {int(selected_data['simulation_floored'].sum()):,} simulation values and {int(selected_data['prediction_floored'].sum()):,} predicted values floored. Excluded invalid or negative pairs across all models: {excluded:,}.")
                grouping = st.radio('How to split the cases',
                    ['Absolute error magnitude: |error| ≤ 10% or > 10%',
                     'Signed error: error ≤ +10% or > +10%'],
                    help='Magnitude groups include both overprediction and underprediction; signed groups use the positive 10% boundary.',
                    key='journal_relative_split_rule')
                magnitude = grouping.startswith('Absolute')
                st.caption('Groups are determined from floored signed relative error, even when the prediction ratio is displayed. Values exactly at the boundary are included in the lower group. Each median describes only the cases in that group.')
                if magnitude:
                    higher = selected_data['signed_relative_error_pct'].abs() > 10.0 + 1e-10
                    labels = ('|error| ≤ 10%', '|error| > 10%')
                else:
                    higher = selected_data['signed_relative_error_pct'] > 10.0 + 1e-10
                    labels = ('error ≤ +10%', 'error > +10%')
                selected_data['error_group'] = np.where(higher, labels[1], labels[0])
                totals = selected_data.groupby('model', sort=True).size().rename('total')
                group_counts = selected_data.groupby(['model', 'error_group']).size().unstack(fill_value=0).reindex(index=totals.index, columns=list(labels), fill_value=0)
                count_table = group_counts.copy()
                count_table.insert(0, 'total', totals)
                count_table.index = count_table.index.map(display_name)
                st.markdown('#### Cases in each group by model')
                st.dataframe(count_table.reset_index(), hide_index=True)
                summaries = []
                for index, label in enumerate(labels):
                    subset = selected_data.loc[selected_data['error_group'].eq(label)].copy()
                    st.markdown(f'#### {label}')
                    if subset.empty:
                        st.info('No selected cases fall in this group.')
                        continue
                    st.caption(f'{len(subset):,} case-level model/fold observations in this group. Models with no cases in the group do not appear in the plots; see the count table above.')
                    fig = _relative_distribution_plot(subset, measure, style, display_name,
                        f'{metric_choice} — {label} — peak |{direction}|')
                    render_plot(_journal_axis_frame(fig), use_container_width=True, key=f'journal_relative_distribution_{index}')
                    median_fig = _relative_median_plot(subset, measure, display_name,
                        f'Median {metric_choice} — {label} — peak |{direction}|')
                    render_plot(_journal_axis_frame(median_fig), use_container_width=True, key=f'journal_relative_median_{index}')
                    group_stats = subset.groupby('model')[measure].agg(['count', 'mean', 'median', 'std', 'min', 'max']).reset_index()
                    group_stats.insert(1, 'error_group', label)
                    summaries.append(group_stats)
                if summaries:
                    stats = pd.concat(summaries, ignore_index=True)
                    stats['model'] = stats['model'].map(display_name)
                    st.dataframe(stats, hide_index=True)
                    st.download_button('Download group statistics CSV', stats.to_csv(index=False).encode(),
                                       'journal_relative_error_group_statistics.csv', 'text/csv', key='journal_relative_stats')
                st.download_button('Download case-level ratio data with groups CSV', selected_data.to_csv(index=False).encode(),
                                   'journal_relative_error_records.csv', 'text/csv', key='journal_relative_records')
    except Exception as exc:
        st.warning(f'Could not produce the error distribution: {exc}')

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
                rows = rows.merge(data[data['split'].eq('test')][['simulation_id','model','fold', a, p]], on=['simulation_id','model','fold'], how='inner', validate='one_to_one')
                metric = st.selectbox('Performance metric — feature ranges', list(METRIC_CHOICES), key='journal_feature_metric')
                label, agg = metric, None
            else:
                metric, label, agg = 'relative_shap', 'Median relative contribution (%)', 'median'
                st.caption('Signed percentage of total absolute feature contribution for each explanation; not percentage of displacement. These values describe model behavior relative to its baseline.')
            valid = np.isfinite(rows['input_feature_mean'])
            if plot_type == 'error':
                valid &= np.isfinite(rows[a]) & np.isfinite(rows[p])
            else:
                valid &= np.isfinite(rows[metric])
            rows = rows[valid].copy()
            if rows.empty: raise ValueError('No matching finite data for this feature.')
            rows['bin'] = _bins(rows['input_feature_mean'], n_bins)
            if plot_type == 'error':
                range_metrics = _metric_summary(rows, ['model', 'bin'], a, p, metric_values)
                table = range_metrics.pivot(index='model', columns='bin', values=metric).rename(index=display_name, columns=str)
                if not np.isfinite(table.to_numpy(dtype=float)).any():
                    raise ValueError(f'{metric} is undefined for all populated ranges; choose another metric or use wider ranges.')
                st.caption('Each cell calculates the selected metric from all matching held-out observations in that range; undefined values are blank. R² requires variation in simulation values, MAPE excludes zero simulation values, and error SD requires at least two cases.')
            else:
                table = _plot_table(rows, metric, agg=agg).rename(index=display_name)
            counts = _plot_table(rows.assign(count=1), 'count', agg='sum').rename(index=display_name)
            st.caption(f'{len(rows):,} model/fold/case records; {rows.simulation_id.nunique():,} unique simulations. Feature values use the saved input_feature_mean; confirm its units in the source data.')
            style = _style_selector(plot_type)
            shown_cases = rows
            if style == 'Heatmap':
                fig = _heatmap(table, label, 'RdBu_r' if plot_type == 'shapley' else 'YlOrRd', plot_type == 'shapley', x_title=_feature_label(feature) + ' — mean value range', plot_title=f'{label} — peak |{direction}|')
            else:
                chosen_rows = rows
                if style in DISTRIBUTION_STYLES:
                    available_ranges = [str(x) for x in rows['bin'].cat.categories if (rows['bin'].astype(str) == str(x)).any()]
                    selected_range = st.selectbox('Feature range for distribution', ['All ranges'] + available_ranges, key=f'journal_{plot_type}_range')
                    chosen_rows = rows if selected_range == 'All ranges' else rows.loc[rows['bin'].astype(str).eq(selected_range)]
                    shown_cases = chosen_rows
                    if plot_type == 'error':
                        chosen_rows = _metric_summary(chosen_rows, ['model', 'fold'], a, p, metric_values)
                        st.caption('Each observation is the selected metric calculated separately for one model and fold within the selected range; undefined fold metrics are omitted. Ridge heights are independently normalized.')
                        value_label = f'Fold {metric}'
                    else:
                        st.caption('One observation per model/fold/case. Red ridgeline = median; ridge heights are independently normalized. Sparse or identical data are displayed as points.')
                        value_label = 'Relative Shapley contribution (%)'
                else:
                    value_label = label
                    if style in ('Model profile lines', 'Small-multiple lines'):
                        st.caption('Lines connect displayed range summaries as visual guides; they do not establish values between ranges.')
                    if style == 'Slope chart':
                        st.caption('Slope charts compare the first and last displayed ranges only.')
                        shown_cases = rows.loc[rows['bin'].astype(str).isin(
                            [str(table.columns[0]), str(table.columns[-1])])]
                fig = _alternative_plot(style, table, chosen_rows, metric, display_name, _feature_label(feature) + ' — mean value range', value_label, f'{_feature_label(feature)} — peak |{direction}|')
            render_plot(_journal_axis_frame(fig), use_container_width=True, key=f'journal_{plot_type}_selected_plot')
            if plot_type == 'shapley':
                coverage = _shapley_model_coverage(held['model'].dropna().unique(), s,
                                                    rows, shown_cases, keys, display_name)
                missing = coverage.loc[~coverage['Status'].eq('Shown'), 'Model'].tolist()
                if missing:
                    st.warning(f'{len(missing)} prediction model(s) are not shown: ' + ', '.join(missing)
                               + '. See model coverage below for the reason.')
                with st.expander('Shapley model coverage'):
                    st.caption('Counts are unique model/fold/simulation/response cases. Saved cases are for the selected response; displayed cases also respect the selected feature and range.')
                    st.dataframe(coverage, hide_index=True)
                st.markdown('#### Contributing input features')
                try:
                    contribution_mode = st.selectbox(
                        'Contribution summary', ['Signed mean', 'Mean absolute'],
                        key='journal_top_shap_contribution_mode')
                    mode = 'signed' if contribution_mode == 'Signed mean' else 'absolute'
                    if mode == 'signed':
                        st.caption('Signed means show the average direction of contribution relative to each model baseline. Positive and negative contributions across cases or models can cancel; a near-zero mean does not necessarily indicate low influence. Features are ranked by the magnitude of the signed overall mean.')
                    else:
                        st.caption('Mean absolute contribution shows average magnitude without cancellation. Features are ranked by overall mean magnitude.')
                    st.caption('The summary uses the same model/fold/simulation cases as the figure above, giving each available model equal weight. Bars or lollipop endpoints show the overall average; markers show model averages. Values are percentages of total absolute Shapley contribution, not percentages of displacement.')
                    ranking, model_scores = _top_shapley_features(s, shown_cases, keys, limit=None, mode=mode)
                    ranked_features = ranking['feature'].astype(str).tolist()
                    selected_features = _select_shapley_features(ranked_features)
                    st.caption('Only features with finite values for the displayed cases are available. Selected features are plotted in contribution rank order.')
                    st.caption('Changing the summary preserves your feature selection; use Reset selection to top 15 to select the highest-ranked features for the current summary.')
                    top_style = st.selectbox('Top-feature plot style', ['Bar chart', 'Lollipop chart'],
                                             key='journal_top_shap_style')
                    extra_spacing = st.slider('Additional space between variables (pixels)', 0, 100, 0,
                                              key='journal_top_shap_extra_spacing',
                                              help='Increases vertical spacing without changing the selected variables.')
                    bar_thickness = (st.slider('Bar thickness (pixels)', 1, 120, 72,
                                               key='journal_top_shap_bar_thickness')
                                     if top_style == 'Bar chart' else 72)
                    stem_width = (st.slider('Lollipop stem thickness (pixels)', 1, 50, 40,
                                            key='journal_top_shap_stem_width')
                                  if top_style == 'Lollipop chart' else 40)
                    show_models = st.checkbox('Show individual model averages', value=True,
                                              key='journal_top_shap_show_models')
                    if selected_features:
                        selected_ranking = ranking[ranking['feature'].isin(selected_features)]
                        selected_scores = model_scores[model_scores['feature'].isin(selected_features)]
                        top_fig = _top_shapley_plot(
                            selected_ranking, selected_scores, display_name, direction,
                            show_models, top_style, stem_width, feature_order=sorted(ranked_features),
                            model_order=sorted(model_scores['model'].unique()),
                            extra_spacing=extra_spacing, bar_thickness=bar_thickness, mode=mode)
                        render_plot(_journal_axis_frame(top_fig), use_container_width=True, key='journal_top_shapley_features')
                        st.download_button('Download selected feature model scores CSV',
                            selected_scores.to_csv(index=False).encode(), 'journal_top_shapley_model_scores.csv',
                            'text/csv', key='journal_top_shap_download')
                    else:
                        st.info('Select at least one input feature to display the plot.')
                except ValueError as exc:
                    st.info(f'Top feature summary unavailable: {exc}')
            with st.expander('Show case counts by model and range'):
                st.dataframe(counts.fillna(0).astype(int))
            if plot_type == 'error':
                st.download_button('Download range metrics and counts CSV', range_metrics.to_csv(index=False).encode(), 'journal_feature_range_metrics.csv', 'text/csv', key='journal_error_metrics_download')
            st.download_button('Download underlying records CSV', rows.to_csv(index=False).encode(), f'journal_{plot_type}_records.csv', 'text/csv', key=f'journal_{plot_type}_download')
        except Exception as exc:
            st.warning(f'This figure could not be produced: {exc}')
