"""Regression tests for the provenance and semantics of the knowledge graph."""

import json
import tempfile
import unittest

import h5py
import numpy as np
import pandas as pd

from kg_visualization import (add_hdf5_inputs, build_knowledge_graph,
                              finite_element_topology_figure, knowledge_graph_figure)


def prediction(simulation, model, fold, ux=10.0, predicted_ux=12.0,
               uy=20.0, predicted_uy=24.0, split='test'):
    return {'simulation_id': simulation, 'model': model, 'fold': fold, 'split': split,
            'actual_Ux_mm': ux, 'predicted_Ux_mm': predicted_ux,
            'actual_Uy_mm': uy, 'predicted_Uy_mm': predicted_uy}


def shap(simulation, model, fold, output, feature, value):
    return {'simulation': simulation, 'model': model, 'fold': fold, 'output': output,
            'feature': feature, 'shapley_value': value, 'input_feature_mean': 1.0,
            'input_feature_min': 0.0, 'input_feature_max': 2.0,
            'input_feature_std': 0.5, 'permutations': 20}


def typed(nodes, kind):
    return [node for node in nodes if node['type'] == kind]


class KnowledgeGraphTests(unittest.TestCase):
    def setUp(self):
        self.predictions = pd.DataFrame([
            prediction('case1', 'm1', 'fold_1', predicted_ux=12),
            prediction('case1', 'm1', 'fold_2', predicted_ux=13),
            prediction('case1', 'm2', 'fold_1', predicted_ux=14),
            prediction('case2', 'm1', 'fold_1', predicted_ux=200),
        ])
        self.shapley = pd.DataFrame([
            shap('case1', 'm1', 1, 'Ux', 'PGA', 0.003),
            shap('case1', 'm1', 1, 'Ux', 'Diameter', -0.001),
            shap('case1', 'm1', 1, 'Uy', 'PGA', -0.009),
            shap('case1', 'm1', 2, 'Ux', 'PGA', 0.004),
            shap('case2', 'm1', 1, 'Ux', 'PGA', 0.500),
        ])

    def test_matches_case_model_fold_and_output_and_keeps_units(self):
        nodes, edges = build_knowledge_graph(self.predictions, self.shapley,
            'case1', 'Ux', selected_models=['m1'], selected_folds=['fold_1'], top_k=3)
        self.assertEqual(len(typed(nodes, 'Simulation')), 1)
        predicted = typed(nodes, 'Prediction')
        self.assertEqual(len(predicted), 1)
        self.assertEqual(predicted[0]['properties']['predicted_mm'], 12)
        self.assertEqual(predicted[0]['properties']['model'], 'm1')
        self.assertEqual(predicted[0]['properties']['fold'], 'fold_1')
        self.assertEqual(predicted[0]['properties']['output'], 'Ux')
        observed = typed(nodes, 'SimulationResponse')
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0]['properties']['simulation_mm'], 10)
        values = {a['properties']['feature']: a['properties']
                  for a in typed(nodes, 'Attribution')}
        self.assertEqual(set(values), {'PGA', 'Diameter'})
        self.assertAlmostEqual(values['PGA']['relative_shap_percent'], 75.0)
        self.assertAlmostEqual(values['Diameter']['relative_shap_percent'], -25.0)
        self.assertAlmostEqual(values['PGA']['shapley_value_m'], 0.003)
        self.assertTrue(all(a['output'] == 'Ux' and a['fold'] == 'fold_1' and a['model'] == 'm1'
                            for a in values.values()))
        ids = {node['id'] for node in nodes}
        self.assertEqual(len(ids), len(nodes))
        self.assertTrue(all(e['source'] in ids and e['target'] in ids for e in edges))

    def test_top_feature_normalization_uses_all_features(self):
        nodes, _ = build_knowledge_graph(self.predictions, self.shapley,
            'case1', 'Ux', selected_models=['m1'], selected_folds=['fold_1'], top_k=1)
        contributions = typed(nodes, 'Attribution')
        self.assertEqual(len(contributions), 1)
        self.assertEqual(contributions[0]['properties']['feature'], 'PGA')
        self.assertAlmostEqual(contributions[0]['properties']['relative_shap_percent'], 75.0)

    def test_other_direction_has_separate_contribution(self):
        nodes, _ = build_knowledge_graph(self.predictions, self.shapley,
            'case1', 'Uy', selected_models=['m1'], selected_folds=['fold_1'], top_k=3)
        attrs = typed(nodes, 'Attribution')
        self.assertEqual(len(attrs), 1)
        self.assertEqual(attrs[0]['properties']['output'], 'Uy')
        self.assertAlmostEqual(attrs[0]['properties']['relative_shap_percent'], -100.0)
        self.assertEqual(typed(nodes, 'SimulationResponse')[0]['properties']['simulation_mm'], 20)
        self.assertEqual(typed(nodes, 'Prediction')[0]['properties']['predicted_mm'], 24)

    def test_missing_explanations_are_not_synthesized(self):
        nodes, _ = build_knowledge_graph(self.predictions, self.shapley,
            'case1', 'Ux', selected_models=['m2'], selected_folds=['fold_1'])
        self.assertEqual(len(typed(nodes, 'Prediction')), 1)
        self.assertEqual(typed(nodes, 'Attribution'), [])
        self.assertEqual(typed(nodes, 'Feature'), [])

    def test_conflicting_simulation_values_remain_distinct(self):
        changed = self.predictions.copy()
        changed.loc[changed.model.eq('m2'), 'actual_Ux_mm'] = 11
        nodes, _ = build_knowledge_graph(changed, None, 'case1', 'Ux',
                                         selected_models=['m1', 'm2'],
                                         selected_folds=['fold_1'])
        actual_values = {node['properties']['simulation_mm'] for node in typed(nodes, 'SimulationResponse')}
        self.assertEqual(actual_values, {10, 11})

    def test_duplicate_predictions_and_shapley_records_rejected(self):
        with self.assertRaisesRegex(ValueError, '[Dd]uplicate'):
            build_knowledge_graph(pd.concat([self.predictions, self.predictions.iloc[[0]]]),
                                  self.shapley, 'case1', 'Ux')
        with self.assertRaisesRegex(ValueError, '[Dd]uplicate'):
            build_knowledge_graph(self.predictions,
                pd.concat([self.shapley, self.shapley.iloc[[0]]]), 'case1', 'Ux')
        duplicated = pd.concat([self.shapley, self.shapley.iloc[[0]]])
        nodes, _ = build_knowledge_graph(self.predictions, duplicated, 'case1', 'Ux',
                                         selected_models=['m2'])
        self.assertEqual(len(typed(nodes, 'Prediction')), 1)
        nodes, _ = build_knowledge_graph(self.predictions, duplicated, 'case1', 'Ux', top_k=0)
        self.assertEqual(typed(nodes, 'Attribution'), [])

    def test_nonfinite_shap_values_are_not_pretend_zero(self):
        data = self.shapley.copy()
        data.loc[data.feature.eq('Diameter'), 'shapley_value'] = np.nan
        nodes, _ = build_knowledge_graph(self.predictions, data, 'case1', 'Ux',
                                         selected_models=['m1'], selected_folds=['fold_1'])
        attrs = typed(nodes, 'Attribution')
        self.assertEqual(attrs, [])

    def test_all_zero_shap_values_do_not_create_percentages(self):
        data = self.shapley.copy()
        where = data['simulation'].eq('case1') & data.model.eq('m1') & data.fold.eq(1) & data.output.eq('Ux')
        data.loc[where, 'shapley_value'] = 0.0
        nodes, _ = build_knowledge_graph(self.predictions, data, 'case1', 'Ux',
                                         selected_models=['m1'], selected_folds=['fold_1'])
        self.assertEqual(typed(nodes, 'Attribution'), [])

    def test_hdf5_case_requires_exact_id_and_labeled_inputs(self):
        nodes, edges = build_knowledge_graph(self.predictions, None, 'case1', 'Ux',
                                             selected_models=['m1'], selected_folds=['fold_1'])
        with tempfile.NamedTemporaryFile(suffix='.h5') as temp:
            with h5py.File(temp.name, 'w') as h:
                group = h.create_group('case1')
                group.attrs['metadata_json'] = json.dumps({
                    'global_feature_names': ['diameter_m', 'target_pga_g'],
                    'earthquake': 'EQ1'})
                group.create_group('inputs').create_dataset('global_features', data=[1.5, 0.3])
            nodes, edges = add_hdf5_inputs(nodes, edges, temp.name, 'case1')
            inputs = {n['properties']['name']: n['properties']['value']
                      for n in typed(nodes, 'Input')}
            self.assertEqual(inputs, {'diameter_m': 1.5, 'target_pga_g': 0.3})
            self.assertEqual(typed(nodes, 'Earthquake')[0]['properties']['earthquake'], 'EQ1')
            self.assertTrue(any(e['type'] == 'HAS_INPUT_VALUE' for e in edges))
            with self.assertRaisesRegex(ValueError, 'exact'):
                add_hdf5_inputs(nodes, edges, temp.name, 'case2')

    def test_topology_uses_only_recorded_edges_inside_selected_subset(self):
        with tempfile.NamedTemporaryFile(suffix='.h5') as temp:
            with h5py.File(temp.name, 'w') as h:
                group = h.create_group('case1')
                group.attrs['metadata_json'] = json.dumps({'node_feature_names': ['z_m', 'x_m', 'y_m']})
                inputs = group.create_group('inputs')
                inputs.create_dataset('node_features', data=[[0., 0., 0.], [0., 1., 0.],
                                                             [-1., 2., 0.], [-2., 3., 0.]])
                inputs.create_dataset('edge_index', data=[[0, 1, 1, 2, 2, 3],
                                                         [1, 0, 2, 1, 3, 2]])
                group.create_group('geometry').create_dataset('node_ids', data=[11, 12, 13, 14])
            fig, info = finite_element_topology_figure(temp.name, 'case1', start=1, limit=2)
            self.assertEqual(info, {'nodes_shown': 2, 'nodes_total': 4,
                                    'edges_shown': 2, 'edges_total': 6})
            self.assertEqual(list(fig.data[1].customdata), ['12', '13'])
            self.assertEqual(list(fig.data[1].x), [1., 2.])
            self.assertEqual(list(fig.data[1].z), [0., -1.])
            self.assertEqual(list(fig.data[0].x), [1., 2., None, 2., 1., None])
            with self.assertRaisesRegex(ValueError, 'exact'):
                finite_element_topology_figure(temp.name, 'case2')
            with h5py.File(temp.name, 'r+') as h:
                h['case1'].attrs['metadata_json'] = '{}'
            with self.assertRaisesRegex(ValueError, 'node_feature_names'):
                finite_element_topology_figure(temp.name, 'case1')
            with h5py.File(temp.name, 'r+') as h:
                h['case1'].attrs['metadata_json'] = json.dumps({'node_feature_names': ['z_m', 'x_m', 'y_m']})
                h['case1/inputs/edge_index'][0, 0] = 99
            with self.assertRaisesRegex(ValueError, 'invalid node indices'):
                finite_element_topology_figure(temp.name, 'case1')

    def test_graph_uses_labeled_arrows_and_display_model_names(self):
        nodes, edges = build_knowledge_graph(self.predictions, self.shapley,
            'case1', 'Ux', selected_models=['m1'], selected_folds=['fold_1'])
        fig = knowledge_graph_figure(nodes, edges, lambda x: {'m1': 'MLP'}.get(x, x))
        model_trace = next(trace for trace in fig.data if trace.name == 'Model')
        pred_trace = next(trace for trace in fig.data if trace.name == 'Prediction')
        self.assertEqual(model_trace.text[0], 'MLP')
        self.assertIn('MLP', pred_trace.text[0])
        self.assertEqual(len(fig.layout.annotations), len(edges))
        self.assertTrue(any(annotation.ax == model_trace.x[0] and annotation.x == pred_trace.x[0]
                            for annotation in fig.layout.annotations))

    def test_streamlit_tab_switches_response_without_real_archive(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as tmp:
            import pathlib
            root = pathlib.Path(tmp)
            self.predictions.to_csv(root / 'comparison_metrics_V2.csv', index=False)
            (root / 'shapley').mkdir()
            self.shapley.to_csv(root / 'shapley' / 'shapley_sample_values.csv', index=False)
            script = f'''\nfrom pathlib import Path\nimport streamlit as st\nfrom kg_visualization import render_knowledge_graph\ndef capture(fig, **kwargs):\n    for trace in fig.data:\n        if trace.name == "Prediction":\n            st.write("GRAPH: " + " | ".join(trace.text))\nrender_knowledge_graph(Path({tmp!r}), str, capture)\n'''
            app = AppTest.from_string(script, default_timeout=20).run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertFalse(app.warning, str(app.warning))
            self.assertTrue(any('GRAPH:' in x.value and 'Ux' in x.value for x in app.markdown))
            app.radio[0].set_value('Uy').run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertFalse(app.warning, str(app.warning))
            self.assertTrue(any('GRAPH:' in x.value and 'Uy' in x.value for x in app.markdown))
            app.selectbox[0].set_value('case2').run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertFalse(app.warning, str(app.warning))
            self.assertTrue(any('GRAPH:' in x.value and 'Uy' in x.value for x in app.markdown))

    def test_streamlit_keeps_prediction_graph_when_shap_file_malformed(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as tmp:
            import pathlib
            root = pathlib.Path(tmp)
            self.predictions.to_csv(root / 'comparison_metrics_V2.csv', index=False)
            (root / 'shapley').mkdir()
            pd.DataFrame([{'wrong_column': 1}]).to_csv(root / 'shapley' / 'shapley_sample_values.csv', index=False)
            script = f'''\nfrom pathlib import Path\nimport streamlit as st\nfrom kg_visualization import render_knowledge_graph\ndef capture(fig, **kwargs):\n    for trace in fig.data:\n        if trace.name == "Prediction":\n            st.write("GRAPH: " + " | ".join(trace.text))\nrender_knowledge_graph(Path({tmp!r}), str, capture)\n'''
            app = AppTest.from_string(script, default_timeout=20).run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertTrue(any('Shapley sample file could not be read' in x.value for x in app.warning))
            self.assertTrue(any('GRAPH:' in x.value for x in app.markdown))


if __name__ == '__main__':
    unittest.main()
