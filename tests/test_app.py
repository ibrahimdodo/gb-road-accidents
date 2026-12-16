"""The app must give the same answers as the notebook. Run: python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402


class TestApp(unittest.TestCase):
    def test_predictions_match_notebook(self):
        meta, model = app.load_severity()
        rows = [e["features"] for e in meta["examples"]]
        expected = [e["proba"] for e in meta["examples"]]
        np.testing.assert_allclose(app.predict(meta, model, rows), expected, atol=1e-6)

    def test_every_default_is_a_valid_choice(self):
        meta, _ = app.load_severity()
        for f in meta["features"]:
            self.assertIn(meta["defaults"][f], meta["categories"][f])

    def test_forecast_covers_2010(self):
        fc, mae = app.load_forecast()
        self.assertEqual(fc["date"].min().year, 2010)
        self.assertEqual(fc["date"].max().year, 2010)
        self.assertFalse(fc.isna().any().any())
        self.assertIn("all 7 days", mae.index)


if __name__ == "__main__":
    unittest.main()
