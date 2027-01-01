import unittest

import pandas as pd

from txgnn.utils import (
    complex_disease_fold,
    create_fold_cv,
    few_edeges_to_indications_fold,
    few_edeges_to_kg_fold,
    random_fold,
)


class FoldTest(unittest.TestCase):
    def test_relation_order_and_seed(self):
        df = pd.DataFrame({"relation": ["b"] * 10 + ["a"] * 10, "row": range(20)})
        df.index += 100
        result = random_fold(df, 7, [0.6, 0.2, 0.2])
        expected = {"train": [0, 1, 3, 4, 6, 7], "valid": [9, 2], "test": [8, 5]}
        for key, rows in expected.items():
            indices = rows + [i + 10 for i in rows]
            pd.testing.assert_frame_equal(result[key], df.iloc[indices].reset_index(drop=True))

    def test_mixed_relations(self):
        df = pd.DataFrame({
            "row": range(40),
            "relation": ["other"] * 20 + ["indication"] * 20,
            "x_type": "source", "y_type": "disease",
            "x_id": range(40), "y_id": list(range(20)) * 2,
            "x_idx": range(40), "y_idx": list(range(20)) * 2,
        })
        for fold in (complex_disease_fold, few_edeges_to_indications_fold,
                     few_edeges_to_kg_fold, create_fold_cv):
            with self.subTest(fold=fold.__name__):
                if fold is create_fold_cv:
                    parts = fold(df, 1, 5)
                else:
                    parts = fold(df, 7, [0.6, 0.2, 0.2]).values()
                self.assertEqual(sorted(pd.concat(parts).row), list(range(40)))

    def test_no_other_relations(self):
        df = pd.DataFrame({"relation": ["indication"] * 10, "y_idx": range(10)})
        parts = complex_disease_fold(df, 7, [0.6, 0.2, 0.2])
        self.assertEqual([len(part) for part in parts.values()], [6, 2, 2])
