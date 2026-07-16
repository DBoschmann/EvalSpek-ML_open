from __future__ import annotations

from dataclasses import dataclass

from torch.utils.data import DataLoader

from regression.data.loaders import ArrayBackedDataset, LoadedDataset


@dataclass
class ExportDataModule:
    dataset: LoadedDataset
    batch_size: int = 32
    shuffle: bool = True

    def train_dataloader(self) -> DataLoader:
        return DataLoader(ArrayBackedDataset(self.dataset.inputs, self.dataset.targets), batch_size=self.batch_size, shuffle=self.shuffle)
