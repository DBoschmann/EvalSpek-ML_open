from __future__ import annotations

from pathlib import Path

from regression.data.dataset_specs import DatasetSpec
from regression.utils.io import read_json, write_json
from regression.utils.paths import EXPORTS_DIR


REGISTRY_PATH = EXPORTS_DIR / "registry.json"


class DatasetRegistry:
    def __init__(self, registry_path: Path = REGISTRY_PATH):
        self.registry_path = registry_path
        self._datasets: dict[str, DatasetSpec] = {}
        if registry_path.exists():
            self._load()

    def _load(self) -> None:
        payload = read_json(self.registry_path)
        self._datasets = {
            name: DatasetSpec(
                name=name,
                bundle_dir=Path(spec["bundle_dir"]),
                source=spec["source"],
                stage=spec.get("stage"),
                pair_manifest=Path(spec["pair_manifest"]) if spec.get("pair_manifest") else None,
            )
            for name, spec in payload.get("datasets", {}).items()
        }

    def save(self) -> None:
        write_json(
            self.registry_path,
            {"datasets": {name: spec.to_dict() for name, spec in sorted(self._datasets.items())}},
        )

    def register(self, spec: DatasetSpec) -> None:
        self._datasets[spec.name] = spec
        self.save()

    def get(self, name: str) -> DatasetSpec:
        return self._datasets[name]

    def list(self) -> list[DatasetSpec]:
        return [self._datasets[name] for name in sorted(self._datasets)]
