import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np

from energy import Dataset, Scenario, TrainingConfig, fit_models, forecast_scenarios
from registry import ModelRegistry


class RegistryRestoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = Dataset()
        cls.config = TrainingConfig(models=("ridge",))
        cls.trained = fit_models(cls.dataset, cls.config)

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.registry = ModelRegistry(self.path)

    def save_run(self, identifier, minute):
        bundle = {**self.trained, "trained_at": f"2026-01-01T12:{minute:02d}:00+00:00"}
        return self.registry.save(bundle, self.config, identifier)

    def test_selected_older_run_and_predictions_survive_restart(self):
        self.save_run("first", 0)
        self.save_run("latest", 1)
        self.registry.activate("first")

        restarted = ModelRegistry(self.path)
        run, bundle, skipped = restarted.restore(restarted.runs())
        self.assertEqual(run["id"], "first")
        self.assertFalse(skipped)
        scenario = Scenario.model_validate(self.dataset.scenario())
        expected = forecast_scenarios(self.trained, [scenario])
        actual = forecast_scenarios(bundle, [scenario])
        np.testing.assert_array_equal(actual["ridge"], expected["ridge"])

    def test_corrupt_active_file_uses_older_model_even_after_cached_load(self):
        self.save_run("first", 0)
        latest = self.save_run("latest", 1)
        self.registry.load(latest)
        (self.path / "latest.joblib").write_bytes(b"Invalid Joblib data")

        with self.assertLogs("registry", level="WARNING"):
            run, bundle, skipped = self.registry.restore(self.registry.runs())
        self.assertEqual(run["id"], "first")
        self.assertIn("ridge", bundle["models"])
        self.assertTrue(skipped)

    def test_missing_or_incompatible_models_do_not_crash(self):
        self.assertEqual(self.registry.restore([]), (None, None, False))
        self.save_run("missing", 0)
        (self.path / "missing.joblib").unlink()
        self.assertEqual(self.registry.restore(self.registry.runs()), (None, None, True))

        self.save_run("incompatible", 1)
        manifest = self.path / "incompatible.json"
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        metadata["signature"][1] = "different"
        manifest.write_text(json.dumps(metadata), encoding="utf-8")
        self.assertEqual(self.registry.restore(self.registry.runs()), (None, None, True))

    def test_previous_joblib_format_can_be_restored_without_retraining(self):
        bundle = {
            **self.trained,
            "trained_at": "2026-01-01T12:00:00+00:00",
            "signature": tuple(self.registry.signature),
        }
        joblib.dump(bundle, self.path / "energy.joblib")
        self.registry.import_previous()
        run, cached, skipped = self.registry.restore(self.registry.runs())
        self.assertEqual(run["id"], "legacy")
        self.assertEqual(cached["trained_at"], bundle["trained_at"])
        self.assertFalse(skipped)
