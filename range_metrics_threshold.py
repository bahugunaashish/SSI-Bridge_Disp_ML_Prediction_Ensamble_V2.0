"""Recompute held-out displacement-range metrics after zero adjustment."""
import numpy as np
import pandas as pd

ZERO_THRESHOLD_MM = 0.1


def calculate_range_metrics(raw):
    required = {'fold', 'output', 'actual_m'}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f'Range predictions are missing columns: {sorted(missing)}')
    columns = [c for c in raw if c.endswith('_predicted_m')]
    if not columns:
        raise ValueError('No prediction columns found in range predictions.')
    result = []
    for (fold, output), group in raw.groupby(['fold', 'output'], sort=True):
        actual = pd.to_numeric(group['actual_m'], errors='coerce').to_numpy(dtype=float) * 1000
        actual[np.abs(actual) < ZERO_THRESHOLD_MM] = 0.0
        bands = {'all': np.isfinite(actual), 'zero after threshold': np.isfinite(actual) & (actual == 0)}
        for exponent in range(-12, 1):
            lower, upper = 10.0 ** exponent, 10.0 ** (exponent + 1)
            bands[f'10^{exponent} to <10^{exponent+1} m'] = (actual >= lower * 1000) & (actual < upper * 1000)
        for col in columns:
            predicted = pd.to_numeric(group[col], errors='coerce').to_numpy(dtype=float) * 1000
            predicted[np.abs(predicted) < ZERO_THRESHOLD_MM] = 0.0
            valid = np.isfinite(actual) & np.isfinite(predicted)
            model = col[:-len('_predicted_m')]
            if model == 'ensemble':
                model = 'range_aware_ensemble'
            for label, band in bands.items():
                selected = valid & band
                if not selected.any():
                    continue
                a, p = actual[selected], predicted[selected]
                error = p - a
                nonzero = a != 0
                positive = (a > 0) & (p > 0)
                dlog = np.log10(p[positive]) - np.log10(a[positive])
                ape = np.abs(error[nonzero] / a[nonzero]) * 100
                result.append({'fold': fold, 'output': output, 'model': model,
                    'range': label, 'n': len(a), 'n_ape': int(nonzero.sum()), 'n_log': int(positive.sum()),
                    'mae_m': float(np.mean(np.abs(error))) / 1000,
                    'rmse_m': float(np.sqrt(np.mean(error ** 2))) / 1000,
                    'mean_ape_percent': float(np.mean(ape)) if len(ape) else np.nan,
                    'median_ape_percent': float(np.median(ape)) if len(ape) else np.nan,
                    'mae_log10': float(np.mean(np.abs(dlog))) if len(dlog) else np.nan,
                    'rmse_log10': float(np.sqrt(np.mean(dlog ** 2))) if len(dlog) else np.nan})
    return pd.DataFrame(result)
