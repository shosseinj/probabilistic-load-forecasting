import unittest
from study import *


class IntervalTests(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(correction(np.arange(10), 0.1), 9)
        self.assertEqual(correction(-np.ones(10), 0.1), 0)

    def test_insufficient_history(self):
        with self.assertRaises(ValueError):
            correction([1, 2], 0.01)

    def test_proper_score(self):
        x = scores(np.array([5, 11]), np.array([1, 1]), np.array([9, 9]), 0.2)
        self.assertAlmostEqual(x["interval_score_Wh"], 18)
        self.assertEqual(x["coverage"], 0.5)

    def test_future_corruption(self):
        y = pd.read_csv(HERE / "hourly.csv", parse_dates=["date"], index_col="date").Wh
        z = y.copy()
        z.iloc[-20:] += 10000
        pd.testing.assert_frame_equal(
            features(y).loc[: y.index[-20]], features(z).loc[: y.index[-20]]
        )

    def test_full_pipeline(self):
        y = pd.read_csv(HERE / "hourly.csv", parse_dates=["date"], index_col="date").Wh
        with threadpool_limits(limits=1):
            out = evaluate(y)
        self.assertTrue((out.upper >= out.lower).all() and (out.lower >= 0).all())
        for _, g in out.groupby("method"):
            self.assertTrue(g.index.equals(y.index[-672:]))
