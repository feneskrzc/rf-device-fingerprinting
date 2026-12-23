"""Regression checks with synthetic data only."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rf_fingerprint_gui as gui
import train_10tx as train
import wisig


def synthetic_data():
    rng = np.random.default_rng(7)
    return {
        "tx_list": list(range(10)),
        "rx_list": ["a", "b"],
        "capture_date_list": ["day"],
        "equalized_list": [0],
        "data": rng.normal(size=(10, 2, 1, 1, 50, 256, 2)),
    }


class FingerprintTests(unittest.TestCase):
    def test_zero_signal(self):
        features = wisig.extract_rf_features(np.zeros((256, 2)))
        self.assertEqual(len(wisig.FEATURE_NAMES), 18)
        np.testing.assert_array_equal(features, np.zeros(18))

    def test_tone(self):
        phase = 2 * np.pi * 7 * np.arange(256) / 256
        values = wisig.extract_rf_features(np.column_stack((np.cos(phase), np.sin(phase))))
        features = dict(zip(wisig.FEATURE_NAMES, values))
        self.assertAlmostEqual(features["Energy"], 256)
        self.assertAlmostEqual(features["RMS"], 1)
        self.assertEqual(features["Dominant_frequency_bin"], 7)

    def test_invalid_records(self):
        for x in (np.zeros((256,)), np.full((256, 2), np.nan)):
            with self.assertRaises(ValueError):
                wisig.extract_rf_features(x)

    def test_selection_tie_and_insufficient_coverage(self):
        obj = synthetic_data()
        self.assertEqual(wisig.find_best_combination(obj, 50)["rx_i"], 0)
        with self.assertRaises(ValueError):
            wisig.find_best_combination(obj, 51)

    def test_duplicate_rejected(self):
        record = np.ones((256, 2))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            wisig.check_disjoint([record], [record.copy()])

    def test_split_and_train_only_scaling(self):
        obj = synthetic_data()
        raw, labels, names = train.build_dataset(obj, wisig.find_best_combination(obj, 40))
        self.assertEqual(names, list(range(10)))
        first = train.split_dataset(raw, labels)
        for a, b in zip(first, train.split_dataset(raw, labels)):
            np.testing.assert_array_equal(a, b)
        x, test, y, held = first
        self.assertEqual(x.shape, (300, 18))
        self.assertEqual(test.shape, (100, 18))
        np.testing.assert_allclose(x.mean(axis=0), 0, atol=1e-12)
        np.testing.assert_array_equal(np.bincount(y), [30] * 10)
        np.testing.assert_array_equal(np.bincount(held), [10] * 10)

    def test_gui_roundtrip(self):
        obj = synthetic_data()
        with TemporaryDirectory() as tmp, patch.object(gui, "MODEL_PATH", Path(tmp) / "model.pkl"), \
                patch.object(gui, "load_dataset", return_value=obj):
            self.assertIsNone(gui.load_trained_system())
            gui.train_and_save_model()
            system = gui.load_trained_system()
        self.assertEqual(len(system["demo_pool"]), 200)
        item = system["demo_pool"][0]
        np.testing.assert_array_equal(item["sample"], obj["data"][0, 0, 0, 0, 30])
        result = gui.identify_signal(item["sample"], system)
        self.assertAlmostEqual(sum(result["probabilities"]), 1)
        self.assertEqual(result["predicted_label"], np.argmax(result["probabilities"]))
        system["confidence_threshold"] = result["confidence"]
        self.assertEqual(gui.identify_signal(item["sample"], system)["status"], "Tanındı")

    def test_language_switch_without_local_files(self):
        from streamlit.testing.v1 import AppTest

        with TemporaryDirectory() as tmp, patch.object(wisig, "MODEL_PATH", Path(tmp) / "absent.pkl"):
            app = AppTest.from_file(gui.__file__, default_timeout=20).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.title[0].value, "RF Device Fingerprinting")
            self.assertIn("No saved model", app.warning[0].value)
            app.selectbox[0].select("Türkçe").run()
            self.assertFalse(app.exception)
            self.assertIn("Cihaz Tanıma", app.title[0].value)
            self.assertIn("Henüz kayıtlı model yok", app.warning[0].value)
