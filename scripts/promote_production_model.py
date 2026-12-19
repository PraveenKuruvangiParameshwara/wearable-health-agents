"""CI/CD helper invoked by mlops/ci_cd/train_deploy.yml after the
SageMaker pipeline run: promotes the newest model version to production
in the local registry if its MAE beats the current production model.
"""
from __future__ import annotations

from mlops.model_registry import ModelRegistry

MODEL_NAME = "sleep_score_forecaster"


def main() -> None:
    registry = ModelRegistry()
    versions = registry.list_versions(MODEL_NAME)
    if not versions:
        print(f"No versions found for {MODEL_NAME}; nothing to promote.")
        return

    latest = versions[-1]
    _, current_prod_meta = registry.get_production_model(MODEL_NAME)
    if current_prod_meta is None or latest["metrics"].get("mae", float("inf")) <= current_prod_meta["metrics"].get("mae", float("inf")):
        registry.promote(MODEL_NAME, latest["version"], stage="production")
        print(f"Promoted {MODEL_NAME} {latest['version']} to production.")
    else:
        print(f"Latest version {latest['version']} did not beat current production MAE; keeping existing production model.")


if __name__ == "__main__":
    main()
