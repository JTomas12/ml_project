import tempfile
import unittest
from pathlib import Path
import pandas as pd
from make_demo import generate
from predict import load, predict, project
from backtest import lagged, evaluate, FEATURES


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            generate(Path(tmp))
            cls.data = load(Path(tmp))

    def test_quota_and_scores(self):
        result = predict(*self.data)
        self.assertEqual(len(result), 12)
        self.assertEqual(result.groupby("confID").Playoff.sum().to_dict(), {"EA":4, "WE":4})
        self.assertTrue(result.score.between(0, 1).all())

    def test_no_current_season_stats(self):
        teams = self.data[0]
        changed = teams.copy()
        changed.loc[changed.year == 8, "won"] = 0
        pd.testing.assert_frame_equal(lagged(teams).query("year == 8")[FEATURES],
                                      lagged(changed).query("year == 8")[FEATURES])

    def test_no_double_count(self):
        _, _, history, players, roster = self.data
        multi = pd.concat([roster, roster.iloc[[0]].assign(tmID="WE1")])
        pd.testing.assert_series_equal(project(history, players, roster).sum(),
                                       project(history, players, multi).sum())

    def test_missing_outcomes_rejected(self):
        data = self.data[0].copy()
        data.loc[0,"playoff"] = None
        with self.assertRaises(ValueError):
            evaluate(data)

    def test_seasons(self):
        self.assertEqual(evaluate(self.data[0]).season.tolist(), list(range(3, 11)))
