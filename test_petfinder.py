import importlib.util
import unittest

import numpy as np
import pandas as pd

from petfinder import OptimizedRounder, impact_coding, rmse, run_cv_model, runGB


class PredictionTest(unittest.TestCase):
    def test_out_of_fold_alignment(self):
        index = [0, 4, 6, 8, 9, 12, 19, 20, 33, 40]
        target = pd.Series([0, 1, 2, 3, 4] * 2, index=index)
        frame = pd.DataFrame({"value": target + 0.1})
        test = pd.DataFrame({"value": [1.0, 2.0]})
        calls = []

        def fake(train, y, valid, actual, test, params, label):
            self.assertTrue(set(train.index).isdisjoint(valid.index))
            np.testing.assert_array_equal(target.loc[valid.index], actual)
            calls.append(len(calls))
            return valid.value, test.value + calls[-1], [1]

        result = run_cv_model(frame, test, target, fake, eval_fn=rmse, N_SPLITS=2)
        np.testing.assert_allclose(result["train"], target + 0.1)
        np.testing.assert_allclose(result["test"], [1.5, 2.5])
        np.testing.assert_allclose(result["cv"], [0.1, 0.1])
        np.testing.assert_allclose(result["qwk"], [1, 1])

    def test_encoding_excludes_own_label_and_preserves_index(self):
        data = pd.DataFrame({"breed": list("aaabcc"), "y": range(6)}, index=[3, 4, 9, 2, 6, 5])
        baseline, _, _ = impact_coding(data, "breed", n_folds=3)
        self.assertTrue(data.index.equals(baseline.index))
        for index in data.index:
            changed = data.copy()
            changed.loc[index, "y"] += 500
            result, _, _ = impact_coding(changed, "breed", n_folds=3)
            self.assertEqual(result.loc[index], baseline.loc[index])

    def test_thresholds(self):
        rounder = OptimizedRounder().fit([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(rounder.predict([-2, 0.5, 1.5, 2.5, 4.5]), range(5))
        with self.assertRaises(ValueError):
            rounder.predict([np.nan])

    @unittest.skipUnless(importlib.util.find_spec("lightgbm"), "requires LightGBM")
    def test_lightgbm(self):
        frame = pd.DataFrame({"age": list(range(5)) * 20})
        target = frame.age.to_numpy()
        params = dict(num_rounds=5, verbose_eval=0, early_stop=2, verbosity=-1,
                      num_threads=1, min_child_samples=2)
        result = run_cv_model(frame, frame.iloc[:3], target, runGB, params, rmse, "LGB", 2)
        self.assertEqual(result["test"].shape, (3,))
        self.assertTrue(np.isfinite(result["train"]).all())


if __name__ == "__main__":
    unittest.main()
