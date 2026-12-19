"""Lightweight local model registry: version, metadata, metrics, and
promote/rollback semantics — the same contract SageMaker Model Registry
exposes, so swapping the backing store later doesn't change call sites.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from config.settings import settings


@dataclass
class ModelVersion:
    model_name: str
    version: str
    metrics: dict
    stage: str = "staging"  # staging | production | archived
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    artifact_path: str = ""


class ModelRegistry:
    def __init__(self, registry_dir: str | Path | None = None):
        self.registry_dir = Path(registry_dir or settings.model_registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.registry_dir / "manifest.json"
        if not self.manifest_path.exists():
            self.manifest_path.write_text(json.dumps({"models": {}}, indent=2))

    def _read_manifest(self) -> dict:
        return json.loads(self.manifest_path.read_text())

    def _write_manifest(self, manifest: dict) -> None:
        self.manifest_path.write_text(json.dumps(manifest, indent=2))

    def register(self, model_name: str, model_obj, metrics: dict, version: str | None = None) -> ModelVersion:
        manifest = self._read_manifest()
        existing_versions = manifest["models"].get(model_name, [])
        version = version or f"v{len(existing_versions) + 1}"

        artifact_dir = self.registry_dir / model_name
        artifact_dir.mkdir(exist_ok=True)
        artifact_path = artifact_dir / f"{version}.pkl"
        with open(artifact_path, "wb") as f:
            pickle.dump(model_obj, f)

        mv = ModelVersion(model_name=model_name, version=version, metrics=metrics, artifact_path=str(artifact_path))
        manifest["models"].setdefault(model_name, []).append(asdict(mv))
        self._write_manifest(manifest)
        return mv

    def promote(self, model_name: str, version: str, stage: str = "production") -> None:
        manifest = self._read_manifest()
        for entry in manifest["models"].get(model_name, []):
            if entry["version"] == version:
                entry["stage"] = stage
            elif stage == "production" and entry["stage"] == "production":
                entry["stage"] = "archived"
        self._write_manifest(manifest)

    def get_production_model(self, model_name: str):
        manifest = self._read_manifest()
        for entry in manifest["models"].get(model_name, []):
            if entry["stage"] == "production":
                with open(entry["artifact_path"], "rb") as f:
                    return pickle.load(f), entry
        return None, None

    def list_versions(self, model_name: str) -> list[dict]:
        return self._read_manifest()["models"].get(model_name, [])
