import contextlib
import importlib.util
import io
from itertools import combinations_with_replacement
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from petfinder import (OptimizedRounder, fold_categories, impact_coding, main,
                       quadratic_weighted_kappa, read_cache, rmse, run_cv_model, runGB,
                       save_submission)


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

    def test_compressed_scores_keep_their_order_without_local_plateaus(self):
        x = [1.8, 1.9, 2.0, 2.1, 2.2]
        y = np.arange(5)
        fitted = OptimizedRounder().fit(x, y)
        np.testing.assert_array_equal(fitted.predict(x), y)
        self.assertTrue(np.all(np.diff(fitted.coefficients()) > 0))
        for invalid in ([0, 1, 2, 3.2, 4], [0, 1], [1] * 5, [0, 1, 2, 3, 5]):
            with self.assertRaises(ValueError):
                OptimizedRounder().fit(x, invalid)

    def test_thresholds_match_exhaustive_search_with_ties(self):
        rng = np.random.default_rng(42)
        for unique in range(1, 7):
            scores = np.repeat(np.arange(unique) * 0.1, 4)
            candidates = np.array(list(combinations_with_replacement(range(5), unique)))
            predictions = np.repeat(candidates, 4, axis=1)
            for _ in range(5):
                y = rng.integers(0, 5, len(scores))
                y[:2] = [1, 2]
                observed = ((predictions - y) ** 2).mean(axis=1)
                expected = ((predictions[:, :, None] - y) ** 2).mean(axis=(1, 2))
                best = (1 - observed / expected).max()
                order = rng.permutation(len(scores))
                fitted = OptimizedRounder().fit(scores[order], y[order])
                actual = quadratic_weighted_kappa(y, fitted.predict(scores))
                self.assertAlmostEqual(actual, best)

    def test_grouped_folds_are_disjoint_and_test_average_uses_actual_fold_count(self):
        data = pd.DataFrame({"value": [0, 1, 0, 1, 0, 1, 0, 1]})
        groups = pd.Series(["a"] * 4 + ["b"] * 4)
        visited = []

        def fake(train, y, valid, actual, test, params, label):
            self.assertTrue(set(groups.loc[train.index]).isdisjoint(groups.loc[valid.index]))
            visited.extend(valid.index)
            return actual, np.ones(len(test)), [1]

        results = run_cv_model(data, data.iloc[:2], data.value, fake, groups=groups)
        np.testing.assert_allclose(results["test"], 1)
        self.assertEqual(sorted(visited), list(range(len(data))))
        self.assertEqual(results["pooled_qwk"], 1)

    def test_missing_model_rows_cannot_broadcast_silently(self):
        data = pd.DataFrame({"value": [0, 1, 0, 1]})
        for predictions in ([1], [np.nan, 2]):
            with self.assertRaisesRegex(ValueError, "finite estimate"):
                run_cv_model(data, data, data.value,
                             lambda *args: (predictions, np.zeros(4), [0]), N_SPLITS=2)
        with self.assertRaisesRegex(ValueError, "feature index"):
            run_cv_model(data, data, data.value[::-1], lambda *args: None, N_SPLITS=2)

    def test_fold_vocabulary_excludes_unseen_categories(self):
        data = pd.DataFrame({"breed": pd.Categorical(["dog", "cat", "unknown", "dog"])})
        a, b, c = fold_categories(data.iloc[:2], data.iloc[2:3], data.iloc[3:])
        self.assertNotIn("unknown", a.breed.cat.categories)
        self.assertTrue(b.breed.isna().all())
        self.assertEqual(c.breed.iloc[0], "dog")
        self.assertEqual(data.breed.iloc[2], "unknown")

    def test_cache_parsing_and_atomic_submission(self):
        text = "PetID;AdoptionSpeed;State\nNA;0;2\n1;2;3\n001;;4\nnull;;5\n"
        train, test = read_cache(io.StringIO(text))
        self.assertEqual(train.PetID.tolist(), ["NA", "1"])
        self.assertEqual(test.PetID.tolist(), ["001", "null"])
        grouped, _ = read_cache(io.StringIO(
            "PetID;AdoptionSpeed;RescuerID;Age\na;0;001;2\nb;1;1;5\nc;;;5\n"
        ))
        self.assertEqual(grouped.RescuerID.tolist(), ["001", "1"])
        for replacement in ("001;1.5;4", "001;5;4", "001;NA;4", "1;;4", ";;4"):
            with self.assertRaises(ValueError):
                read_cache(io.StringIO(text.replace("001;;4", replacement)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "submission.csv"
            path.write_bytes(b"previous")
            output = pd.DataFrame({"PetID": test.PetID, "AdoptionSpeed": [1, 0]})
            with self.assertRaises(ValueError):
                save_submission(path, output.iloc[::-1], test.PetID)
            with patch.object(Path, "replace", side_effect=OSError("disk unavailable")):
                with self.assertRaises(OSError):
                    save_submission(path, output, test.PetID)
            self.assertEqual(path.read_bytes(), b"previous")
            self.assertEqual(list(path.parent.iterdir()), [path])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--features", str(path), "--output", str(path)])
            self.assertEqual(path.read_bytes(), b"previous")
            save_submission(path, output, test.PetID)
            self.assertEqual(pd.read_csv(path, converters={"PetID": str}).PetID.tolist(), ["001", "null"])

    @unittest.skipUnless(importlib.util.find_spec("lightgbm"), "requires LightGBM")
    def test_lightgbm(self):
        frame = pd.DataFrame({"age": list(range(5)) * 20})
        target = frame.age.to_numpy()
        params = dict(num_rounds=5, verbose_eval=0, early_stop=2, verbosity=-1,
                      num_threads=1, min_child_samples=2)
        result = run_cv_model(frame, frame.iloc[:3], target, runGB, params, rmse, "LGB", 2)
        self.assertEqual(result["test"].shape, (3,))
        self.assertTrue(np.isfinite(result["train"]).all())

    @unittest.skipUnless(importlib.util.find_spec("xgboost"), "requires XGBoost")
    def test_xgboost_handles_unseen_test_categories(self):
        frame = pd.DataFrame({"age": list(range(5)) * 20, "breed": ["dog", "cat"] * 50})
        test = pd.DataFrame({"age": [1, 2], "breed": ["dog", "other"]})
        params = dict(num_rounds=4, verbose_eval=False, early_stop=2, nthread=1,
                      tree_method="hist", objective="reg:squarederror")
        result = run_cv_model(frame, test, frame.age, runGB, params, rmse, "XGB", 2)
        self.assertTrue(np.isfinite(result["test"]).all())


if __name__ == "__main__":
    unittest.main()
