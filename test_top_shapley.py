"""Regression tests for the journal feature-importance cohort and ranking."""
import unittest
import numpy as np
import pandas as pd

from journal_comparison import _top_shapley_features, _top_shapley_plot, _shapley_model_coverage


KEYS = ['simulation_id', 'model', 'fold', 'output']


class TopShapleyTests(unittest.TestCase):
    def test_model_coverage_distinguishes_missing_and_filtered_values(self):
        source = pd.DataFrame([
            ['1', 'A', 'fold_1', 'Ux', 'PGA', 3.0],
            ['1', 'B', 'fold_1', 'Ux', 'height', 2.0],
            ['1', 'C', 'fold_1', 'Ux', 'PGA', 4.0],
            ['1', 'E', 'fold_1', 'Ux', 'PGA', np.nan],
        ], columns=KEYS + ['feature', 'relative_shap'])
        selected = source.loc[source.feature.eq('PGA') & source.relative_shap.notna()]
        shown = selected.loc[selected.model.eq('A')]
        coverage = _shapley_model_coverage(['A', 'B', 'C', 'D', 'E'], source,
                                           selected, shown, KEYS, str).set_index('Model')
        self.assertEqual(coverage.loc['A', 'Status'], 'Shown')
        self.assertEqual(coverage.loc['B', 'Status'], 'No valid data for the selected feature')
        self.assertEqual(coverage.loc['C', 'Status'], 'No cases in the displayed feature range')
        self.assertEqual(coverage.loc['D', 'Status'], 'No saved Shapley records for this response')
        self.assertEqual(coverage.loc['E', 'Status'], 'No finite relative contributions for this response')
        self.assertEqual(coverage.loc['A', 'Displayed cases'], 1)

    def test_default_shows_top_thirty(self):
        data = pd.DataFrame([
            {'simulation_id': '1', 'model': 'A', 'fold': 'fold_1', 'output': 'Ux',
             'feature': f'feature_{i:02}', 'relative_shap': i}
            for i in range(32)
        ])
        ranking, model_scores = _top_shapley_features(data, data[KEYS], KEYS)
        self.assertEqual(len(ranking), 30)
        self.assertEqual(ranking.feature.iloc[0], 'feature_31')
        self.assertEqual(ranking.feature.iloc[-1], 'feature_02')
        self.assertEqual(len(model_scores), 30)
        fig = _top_shapley_plot(ranking, model_scores, str, 'Ux')
        self.assertIn('Selected 30', fig.layout.title.text)
        self.assertGreaterEqual(fig.layout.height, 1800)

    def test_plot_uses_distinct_feature_colors_and_model_markers(self):
        records = [{'simulation_id': '1', 'model': f'model_{model:02}',
                    'fold': 'fold_1', 'output': 'Ux', 'feature': f'feature_{feature:02}',
                    'relative_shap': feature + 1}
                   for model in range(15) for feature in range(30)]
        data = pd.DataFrame(records)
        ranking, model_scores = _top_shapley_features(data, data[KEYS], KEYS)
        fig = _top_shapley_plot(ranking, model_scores, str, 'Ux')
        self.assertEqual(len(set(fig.data[0].marker.color)), 30)
        self.assertAlmostEqual(fig.data[0].width, 72 / 55)
        self.assertGreater(fig.data[0].y[1] - fig.data[0].y[0], fig.data[0].width)
        self.assertEqual(list(fig.layout.yaxis.ticktext), ranking.feature.tolist())
        positions = dict(zip(fig.layout.yaxis.ticktext, fig.layout.yaxis.tickvals))
        self.assertEqual(fig.data[1].y[0], positions[fig.data[1].customdata[0][1]])
        self.assertEqual(len({trace.marker.symbol for trace in fig.data[1:]}), 15)
        self.assertEqual((fig.layout.legend.x, fig.layout.legend.y), (0.99, 0.99))
        self.assertEqual({trace.marker.color for trace in fig.data[1:]}, {'#000000', '#ffffff'})
        self.assertTrue(all(trace.marker.line.color == '#000000' for trace in fig.data[1:]))
        lollipop = _top_shapley_plot(ranking, model_scores, str, 'Ux', style='Lollipop chart')
        self.assertEqual(len(lollipop.data), 75)  # 30 stems + 30 endpoints + 15 models
        self.assertEqual(len({lollipop.data[2*i+1].marker.color for i in range(30)}), 30)
        self.assertEqual(len({trace.marker.symbol for trace in lollipop.data[60:]}), 15)
        self.assertEqual((lollipop.layout.legend.x, lollipop.layout.legend.y), (0.99, 0.99))
        self.assertEqual(lollipop.data[0].x[0], 0)
        self.assertEqual(lollipop.data[0].x[1], ranking.iloc[0].mean_absolute_relative_shap)
        self.assertEqual(lollipop.data[0].line.width, 40)
        custom = _top_shapley_plot(ranking, model_scores, str, 'Ux',
                                   style='Lollipop chart', stem_width=25)
        self.assertEqual(custom.data[0].line.width, 25)
        wider = _top_shapley_plot(ranking, model_scores, str, 'Ux', extra_spacing=30)
        self.assertEqual(wider.layout.height - fig.layout.height, 30 * len(ranking))
        self.assertEqual(wider.data[0].width, fig.data[0].width)
        self.assertGreater(wider.data[0].y[1] - wider.data[0].y[0],
                           fig.data[0].y[1] - fig.data[0].y[0])
        spaced_lollipop = _top_shapley_plot(ranking, model_scores, str, 'Ux',
                                            style='Lollipop chart', extra_spacing=30)
        self.assertEqual(spaced_lollipop.layout.height - lollipop.layout.height, 30 * len(ranking))
        self.assertEqual(spaced_lollipop.data[0].line.width, lollipop.data[0].line.width)
        thin = _top_shapley_plot(ranking, model_scores, str, 'Ux', bar_thickness=15)
        thick = _top_shapley_plot(ranking, model_scores, str, 'Ux', bar_thickness=120)
        self.assertAlmostEqual(thin.data[0].width, 15 / 55)
        self.assertAlmostEqual(thick.data[0].width, 120 / 55)
        self.assertGreater(thick.data[0].y[1] - thick.data[0].y[0], thick.data[0].width)

    def test_all_features_available_beyond_rank_thirty(self):
        data = pd.DataFrame([
            {'simulation_id': '1', 'model': 'A', 'fold': 'fold_1', 'output': 'Ux',
             'feature': f'feature_{i:02}', 'relative_shap': i}
            for i in range(40)
        ])
        ranking, scores = _top_shapley_features(data, data[KEYS], KEYS, limit=None)
        self.assertEqual(len(ranking), 40)
        self.assertEqual(len(ranking.head(15)), 15)
        chosen = ['feature_00', 'feature_39']
        selected = ranking[ranking.feature.isin(chosen)]
        selected_scores = scores[scores.feature.isin(chosen)]
        fig = _top_shapley_plot(selected, selected_scores, str, 'Ux',
                                feature_order=ranking.feature.tolist(), model_order=['A'])
        self.assertEqual(list(fig.layout.yaxis.ticktext), ['feature_39', 'feature_00'])
        self.assertEqual(set(selected_scores.feature), set(chosen))
        self.assertEqual(len(set(fig.data[0].marker.color)), 2)

    def test_feature_selector_preserves_and_resets_choices(self):
        from streamlit.testing.v1 import AppTest
        script = '''\nimport streamlit as st\nfrom journal_comparison import _select_shapley_features\nsmall = st.checkbox("Small cohort")\nfeatures = [f"feature_{i:02}" for i in range(5 if small else 40)]\nst.write(_select_shapley_features(features))\n'''
        app = AppTest.from_string(script).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.multiselect[0].value), 15)
        app.multiselect[0].set_value(['feature_00', 'feature_39']).run()
        self.assertEqual(app.multiselect[0].value, ['feature_00', 'feature_39'])
        app.run()
        self.assertEqual(app.multiselect[0].value, ['feature_00', 'feature_39'])
        app.multiselect[0].set_value([]).run()
        self.assertEqual(app.multiselect[0].value, [])
        app.button[0].click().run()
        self.assertEqual(len(app.multiselect[0].value), 15)
        app.multiselect[0].set_value(['feature_00', 'feature_39']).run()
        app.checkbox[0].check().run()
        self.assertEqual(app.multiselect[0].value, ['feature_00'])
        app.button[0].click().run()
        self.assertEqual(len(app.multiselect[0].value), 5)

    def test_cohort_absolute_values_and_equal_model_weights(self):
        records = []
        for case, model, fold, output, a, b in [
            ('1', 'A', 'fold_1', 'Ux', -10, 2),
            ('2', 'A', 'fold_1', 'Ux', 10, 2),
            ('3', 'A', 'fold_2', 'Ux', -10, 2),
            ('1', 'B', 'fold_1', 'Ux', 30, 6),
            ('1', 'B', 'fold_1', 'Uy', 99, 1),
        ]:
            for feature, value in [('A', a), ('B', b)]:
                records.append(dict(simulation_id=case, model=model, fold=fold,
                                    output=output, feature=feature, relative_shap=value))
        data = pd.DataFrame(records)
        cases = data.loc[data.output.eq('Ux') & data.feature.eq('A'), KEYS]
        ranking, models = _top_shapley_features(data, pd.concat([cases, cases]), KEYS)
        # Equal model weights: (10 + 30)/2, not the record-weighted mean of 15.
        self.assertEqual(ranking['feature'].tolist(), ['A', 'B'])
        self.assertAlmostEqual(ranking.iloc[0].mean_absolute_relative_shap, 20)
        self.assertAlmostEqual(ranking.iloc[1].mean_absolute_relative_shap, 4)
        self.assertEqual(int(models.loc[(models.feature == 'A') & (models.model == 'A'), 'observations'].iloc[0]), 3)
        # A selected range corresponds to a case cohort, not all feature records.
        restricted = cases.loc[cases.simulation_id.eq('1') & cases.model.eq('B')]
        selected, _ = _top_shapley_features(data, restricted, KEYS)
        self.assertEqual(selected.feature.tolist(), ['A', 'B'])
        self.assertAlmostEqual(selected.iloc[0].mean_absolute_relative_shap, 30)

    def test_missing_nonfinite_and_deterministic_ties(self):
        data = pd.DataFrame([
            ['1', 'A', 'fold_1', 'Ux', 'B', -5],
            ['1', 'A', 'fold_1', 'Ux', 'A', 5],
            ['1', 'B', 'fold_1', 'Ux', 'B', np.nan],
            ['1', 'B', 'fold_1', 'Ux', 'C', np.inf],
        ], columns=KEYS + ['feature', 'relative_shap'])
        ranking, model_scores = _top_shapley_features(data, data[KEYS], KEYS)
        self.assertEqual(ranking.feature.tolist(), ['A', 'B'])
        self.assertEqual(ranking.models.tolist(), [1, 1])
        self.assertTrue(model_scores.model.eq('A').all())
        fig = _top_shapley_plot(ranking, model_scores, str, 'Ux')
        self.assertEqual(len(fig.data), 2)
        self.assertEqual(fig.layout.xaxis.title.text, 'Mean absolute relative Shapley contribution (%)')
        with self.assertRaisesRegex(ValueError, 'No finite'):
            _top_shapley_features(data.iloc[2:], data.iloc[2:][KEYS], KEYS)

    def test_duplicate_explanations_rejected(self):
        row = {'simulation_id': '1', 'model': 'A', 'fold': 'fold_1',
               'output': 'Ux', 'feature': 'PGA', 'relative_shap': 10}
        data = pd.DataFrame([row, row])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            _top_shapley_features(data, data[KEYS], KEYS)

    def test_signed_summary_preserves_direction_and_handles_cancellation(self):
        rows = [
            ['1', 'A', 'fold_1', 'Ux', 'negative', -20],
            ['2', 'A', 'fold_1', 'Ux', 'negative', -10],
            ['3', 'A', 'fold_1', 'Ux', 'negative', -10],
            ['1', 'B', 'fold_1', 'Ux', 'negative', -30],
            ['1', 'A', 'fold_1', 'Ux', 'cancels', -10],
            ['2', 'A', 'fold_1', 'Ux', 'cancels', 10],
            ['1', 'B', 'fold_1', 'Ux', 'cancels', 0],
            ['1', 'A', 'fold_1', 'Uy', 'negative', 99],
        ]
        data = pd.DataFrame(rows, columns=KEYS + ['feature', 'relative_shap'])
        cases = data.loc[data.output.eq('Ux'), KEYS]
        ranking, scores = _top_shapley_features(data, cases, KEYS, limit=None, mode='signed')
        self.assertEqual(ranking.feature.tolist(), ['negative', 'cancels'])
        self.assertAlmostEqual(ranking.iloc[0].mean_signed_relative_shap, (-40/3 - 30)/2)
        self.assertAlmostEqual(ranking.iloc[1].mean_signed_relative_shap, 0)
        self.assertAlmostEqual(ranking.iloc[1].mean_absolute_relative_shap, 5)
        bar = _top_shapley_plot(ranking, scores, str, 'Ux', mode='signed')
        self.assertLess(bar.data[0].x[0], 0)
        self.assertIn('signed', bar.layout.xaxis.title.text)
        self.assertEqual(bar.layout.shapes[0].x0, 0)
        lollipop = _top_shapley_plot(ranking, scores, str, 'Ux',
                                     style='Lollipop chart', mode='signed')
        self.assertEqual(lollipop.data[0].x[0], 0)
        self.assertLess(lollipop.data[0].x[1], 0)
        self.assertIn('mean_signed_relative_shap', scores.columns)


if __name__ == '__main__':
    unittest.main()
