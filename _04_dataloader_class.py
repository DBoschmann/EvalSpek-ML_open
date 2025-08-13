print("-- Starting _04_dataloader_class.py", flush=True)
import random
from typing import List
from torch.utils.data import Dataset, DataLoader
print("-- Imported Dataset and DataLoader from torch.utils.data", flush=True)
from _05_spectrum import spectrum
print("-- Imported spectrum from _05_spectrum.py", flush=True)
import _00_args as args
import dill
import os
import torch
print("-- Imported all modules in _04_dataloader_class.py", flush=True)
from tqdm.auto import tqdm
import psutil, subprocess
import time
import threading
from multiprocessing import Pool

def get_gpu_usage():
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            encoding="utf-8"
        ).strip().split(',')
        util, used, total = [x.strip() for x in out]
        return f"{util}% | VRAM {used}/{total} MB"
    except Exception:
        return "GPU: N/A"

class SpectraDataset(Dataset):
    def __init__(self, spectra_list, scenario: str = "sc", coarseness: int = 2):
        self.spectra_list = spectra_list
        self.scenario = scenario
        self.coarseness = coarseness

    def __len__(self):
        return len(self.spectra_list)

    def __getitem__(self, idx):
        spectrum_instance = self.spectra_list[idx]
        return spectrum_instance

class SpectraDataLoader:
    def __init__(self, spectra_list = None, test_size: float = 0.2, n_folds: int = 5, batch_size: int = 32, scenario: str = "sc", coarseness=4,data_kind: str = "real", **dataloader_kwargs):
        """
        Initializes the SpectraDataLoader.

        Args:
            spectra_list (List[spectrum]): List of spectrum instances.
            test_size (float): Fraction of data to allocate to the test set.
            n_folds (int): Number of folds for cross-validation on the training set.
            batch_size (int): Batch size for DataLoader.
            **dataloader_kwargs: Additional keyword arguments for torch.utils.data.DataLoader.
        """
        self.original_spectra_list = spectra_list  # Keep the original list
        self.test_size = test_size
        self.n_folds = n_folds
        self.batch_size = batch_size
        self.scenario = scenario
        self.dataloader_kwargs = dataloader_kwargs  # Additional arguments for DataLoader

        self.training_loader = None
        self.validation_loader = None
        self.test_loader = None

        self.coarseness=coarseness
        self.data_kind = data_kind
    
        self.train_val_list = []
        self.test_list = []
        self.folds = []
        self.split_data(shuffle=True)  # Split data upon initialization


    def split_data(self, shuffle: bool = True):
        """
        Splits the data into train+validation and test sets, then splits train+validation into n_folds for cross-validation.

        Args:
            shuffle (bool): Whether to shuffle the data before splitting.
        """
        data = self.original_spectra_list.copy()
        if shuffle:
            random.shuffle(data)

        # Split data into test set and train+validation set
        test_size = int(len(data) * self.test_size)
        self.test_list = data[:test_size]
        self.train_val_list = data[test_size:]

        # Now split train_val_list into n_folds
        fold_size = len(self.train_val_list) // self.n_folds
        self.folds = [self.train_val_list[i*fold_size:(i+1)*fold_size] for i in range(self.n_folds)]
        # Handle remaining data
        remaining = len(self.train_val_list) % self.n_folds
        start_idx = self.n_folds * fold_size
        for i in range(remaining):
            self.folds[i].append(self.train_val_list[start_idx + i])

    def fold(self, fold_index: int, n_augments_per_spectrum: int = 1):
        """
        Retrieves DataLoader instances for a specific fold.

        Args:
            fold_index (int): Index of the fold to be used as the validation set.
            n_augments_per_spectrum (int): Number of augmented spectra to generate per original spectrum in the training set.

        Returns:
            Tuple[DataLoader, DataLoader, DataLoader]: Training, validation, and test DataLoader instances.
        """
        self.validation_set = self.folds[fold_index]
        self.training_set = []
        for i, fold in enumerate(self.folds):
            if i != fold_index:
                self.training_set.extend(fold)

        # Augment the training set only
        self.augmented_training_set = []
        for spectrum_instance in self.training_set:
            self.augmented_training_set.append(spectrum_instance)
            if n_augments_per_spectrum > 0:
                for _ in range(n_augments_per_spectrum):
                    augmented_spectrum = spectrum_instance.augment_spectrum()
                    self.augmented_training_set.append(augmented_spectrum)


    def precompute_tensors(self):
        if self.training_set is None or self.validation_set is None or self.test_list is None:
            raise ValueError("Data has not been split into training, validation, and test sets.")
        else:
            print(get_gpu_usage())
            self.training_data = [
                spectrum_instance.to_tensor(scenario=self.scenario, coarseness=self.coarseness)
                for spectrum_instance in tqdm(self.augmented_training_set, desc='Processing Training Data')
            ]
            print(get_gpu_usage())
            self.validation_data = [
                spectrum_instance.to_tensor(scenario=self.scenario, coarseness=self.coarseness)
                for spectrum_instance in tqdm(self.validation_set, desc='Processing Validation Data')
            ]
            print(get_gpu_usage())
            self.test_data = [
                spectrum_instance.to_tensor(scenario=self.scenario, coarseness=self.coarseness)
                for spectrum_instance in tqdm(self.test_list, desc='Processing Test Data')
            ]
            print(get_gpu_usage())

    def get_data(self):
        # now wrap into PyTorch DataLoaders as before
        if self.training_data is None or self.validation_data is None or self.test_data is None:
            print("Precomputing tensors for training, validation, and test sets...")
            self.precompute_tensors()


        training_dataset   = SpectraDataset(self.training_data, scenario=self.scenario, coarseness=self.coarseness)
        validation_dataset = SpectraDataset(self.validation_data,   scenario=self.scenario, coarseness=self.coarseness)
        test_dataset       = SpectraDataset(self.test_data,       scenario=self.scenario, coarseness=self.coarseness)

        training_loader   = DataLoader(training_dataset,   batch_size=self.batch_size, shuffle=True,  **self.dataloader_kwargs)
        validation_loader = DataLoader(validation_dataset, batch_size=self.batch_size, shuffle=False, **self.dataloader_kwargs)
        test_loader       = DataLoader(test_dataset,       batch_size=self.batch_size, shuffle=False, **self.dataloader_kwargs)

        print(f"got {len(self.augmented_training_set)} train, "
              f"{len(self.validation_set)} val, {len(self.test_list)} test")
        print("-- get_data returning loaders", flush=True)
        
        return training_loader, validation_loader, test_loader
    

    def save_data(self):
        with open(os.path.join(args.DILL_PATH, f"dataloader_{self.scenario}_{self.data_kind}.dill"), 'wb') as file:
            dill.dump(self, file)
    
def load_spectra_data(scenario: str = "sc", data_kind: str = "real"):
    with open(os.path.join(args.DILL_PATH, f"dataloader_{scenario}_{data_kind}.dill"), 'rb') as file:
        return dill.load(file)

