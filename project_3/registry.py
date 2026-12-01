"""Store trained runs and their active selection in the Docker volume."""

from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from uuid import uuid4

import joblib
import sklearn

from energy import LEARNED_MODELS, ROOT, Dataset, TrainingConfig, fit_models

DATA_FILE = ROOT / "data" / "appliances.csv"
logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    """A saved run could not be loaded."""


@lru_cache(maxsize=5)
def read_bundle(path: Path, mtime_ns: int, ctime_ns: int, size: int) -> dict:
    return joblib.load(path)


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class ModelRegistry:
    def __init__(self, directory: Path):
        self.directory = directory
        self.signature = [1, sklearn.__version__, sha256(DATA_FILE.read_bytes()).hexdigest()]
        self.training_lock = Lock()

    def runs(self) -> list[dict]:
        runs = []
        for manifest in self.directory.glob("*.json"):
            try:
                info = json.loads(manifest.read_text(encoding="utf-8"))
                if (
                    info["id"] == manifest.stem
                    and info["signature"] == self.signature
                    and manifest.with_suffix(".joblib").is_file()
                ):
                    datetime.fromisoformat(info["trained_at"])
                    runs.append(info)
            except (OSError, ValueError, KeyError, TypeError):
                logger.warning("Could not read model manifest %s", manifest)
        return sorted(runs, key=lambda run: run["trained_at"], reverse=True)

    def load(self, run: dict) -> dict:
        path = self.directory / f"{run['id']}.joblib"
        try:
            metadata = path.stat()
            bundle = read_bundle(path, metadata.st_mtime_ns, metadata.st_ctime_ns, metadata.st_size)
            model_ids = set(bundle["models"])
            metric_ids = {item["id"] for item in run["metrics"]}
            required_ids = model_ids | {"baseline"}
            if "ensemble" in bundle["validation"]:
                required_ids.add("ensemble")
            if (
                not model_ids
                or not model_ids.issubset(LEARNED_MODELS)
                or not all(callable(getattr(model, "predict", None)) for model in bundle["models"].values())
                or run["metrics"] != bundle["metrics"]
                or run["best"] != bundle["best"]
                or run["best"] not in metric_ids
                or run["trained_at"] != bundle["trained_at"]
                or required_ids != metric_ids
                or not (metric_ids | {"actual", "timestamp"}).issubset(bundle["validation"].columns)
                or tuple(run["config"]["models"]) != tuple(bundle["models"])
                or not {"ridge_alpha", "forest_trees", "boosting_iterations"}.issubset(run["config"])
            ):
                raise ValueError("Model bundle does not match its manifest.")
            return bundle
        except Exception as error:
            raise ModelUnavailableError(f"Не вдалося завантажити запуск {run['id'][:8]}.") from error

    def restore(self, runs: list[dict]) -> tuple[dict | None, dict | None, bool]:
        pointer = self.directory / "active.txt"
        try:
            identifier = pointer.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            identifier = ""
        except (OSError, UnicodeError):
            identifier = None
        preferred = next((run for run in runs if run["id"] == identifier), None)
        skipped = identifier != "" and preferred is None
        ordered = ([preferred] if preferred else []) + [run for run in runs if run is not preferred]
        for run in ordered:
            try:
                return run, self.load(run), skipped
            except ModelUnavailableError:
                logger.warning("Could not restore run %s", run["id"], exc_info=True)
                skipped = True
        return None, None, skipped or any(self.directory.glob("*.joblib")) or any(self.directory.glob("*.json"))

    def activate(self, identifier: str) -> None:
        atomic_write(self.directory / "active.txt", lambda path: path.write_text(identifier, encoding="utf-8"))

    def save(self, bundle: dict, config: TrainingConfig, identifier: str) -> dict:
        info = {
            "id": identifier,
            "trained_at": bundle["trained_at"],
            "metrics": bundle["metrics"],
            "best": bundle["best"],
            "config": asdict(config),
            "signature": self.signature,
        }
        stem = self.directory / identifier
        atomic_write(stem.with_suffix(".joblib"), lambda path: joblib.dump(bundle, path, compress=3))
        atomic_write(stem.with_suffix(".json"), lambda path: path.write_text(
            json.dumps(info, ensure_ascii=False), encoding="utf-8"
        ))
        self.activate(identifier)
        return info

    def train(self, dataset: Dataset, config: TrainingConfig) -> dict:
        if not self.training_lock.acquire(blocking=False):
            raise RuntimeError("Навчання вже триває в іншій сесії.")
        try:
            bundle = fit_models(dataset, config)
            bundle["trained_at"] = datetime.now(timezone.utc).isoformat()
            return self.save(bundle, config, uuid4().hex)
        finally:
            self.training_lock.release()

    def import_previous(self) -> None:
        previous = self.directory / "energy.joblib"
        if previous.is_file() and not self.runs():
            try:
                bundle = joblib.load(previous)
                if list(bundle.get("signature", [])) == self.signature:
                    self.save(bundle, TrainingConfig(models=tuple(bundle["models"])), "legacy")
            except Exception:
                logger.exception("Could not import the previous model")
