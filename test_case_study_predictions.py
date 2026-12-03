"""Regression tests for the Case study prediction-table join."""
import ast
from pathlib import Path
import unittest

import pandas as pd


def load_helper():
    # app.py renders the full Streamlit application on import. Load this pure
    # function independently so tests do not need credentials or checkpoints.
    tree = ast.parse(Path(__file__).with_name('app.py').read_text())
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == '_case_study_predictions')
    namespace = {'pd': pd}
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'app.py', 'exec'), namespace)
    return namespace['_case_study_predictions']


combine = load_helper()


def row(case, model, fold, split, prediction):
    return {'simulation_id': case, 'model': model, 'fold': fold, 'split': split,
            'actual_Ux_mm': 2.0, 'predicted_Ux_mm': prediction,
            'actual_Uy_mm': 3.0, 'predicted_Uy_mm': prediction + 1}


class CaseStudyPredictionTests(unittest.TestCase):
    def test_adds_missing_heldout_hybrids_without_overwriting_existing(self):
        base = pd.DataFrame([row(1, 'mlp', 'fold_1', 'test', 10)])
        held = pd.DataFrame([row('1', 'mlp', 1, 'test', 99),
                             row('1', 'hybrid_mlp_gpr_predlevel', 1, 'test', 20),
                             row('2', 'hybrid_meshgraphnet_gpr_predlevel', 1, 'train', 30)])
        result = combine(base, held)
        self.assertEqual(len(result), 2)
        self.assertEqual(result.loc[result.model.eq('mlp'), 'predicted_Ux_mm'].iloc[0], 10)
        self.assertIn('hybrid_mlp_gpr_predlevel', result.model.tolist())
        self.assertNotIn('hybrid_meshgraphnet_gpr_predlevel', result.model.tolist())
        self.assertTrue(result.fold.eq('fold_1').all())
        shap = pd.DataFrame([{'simulation_id': '1', 'model': 'hybrid_mlp_gpr_predlevel',
                              'fold': 'fold_1', 'shapley_value': 0.1},
                             {'simulation_id': '1', 'model': 'absent_shap_model',
                              'fold': 'fold_1', 'shapley_value': 0.2}])
        matched = shap.merge(result, on=['simulation_id', 'model', 'fold'],
                             how='inner', validate='many_to_one')
        self.assertEqual(matched.model.tolist(), ['hybrid_mlp_gpr_predlevel'])

    def test_duplicate_and_missing_records_are_rejected(self):
        base = pd.DataFrame([row(1, 'mlp', 'fold_1', 'test', 10)])
        held = pd.DataFrame([row(1, 'hybrid', 1, 'test', 20)])
        with self.assertRaisesRegex(ValueError, 'Duplicate split-labeled'):
            combine(pd.concat([base, base]), held)
        with self.assertRaisesRegex(ValueError, 'Duplicate held-out'):
            combine(base, pd.concat([held, held]))
        with self.assertRaisesRegex(ValueError, 'missing columns'):
            combine(base, held.drop(columns='predicted_Uy_mm'))


if __name__ == '__main__':
    unittest.main()
