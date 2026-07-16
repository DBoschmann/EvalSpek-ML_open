from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    bundle_dir: Path
    source: str
    stage: int | None = None
    pair_manifest: Path | None = None

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["bundle_dir"] = str(self.bundle_dir)
        payload["pair_manifest"] = str(self.pair_manifest) if self.pair_manifest else None
        return payload
