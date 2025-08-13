print("starting import: _06_save_data.py")
import _00_args as args
import dill
from _04_dataloader_class import SpectraDataLoader
import os
import torch
from tqdm import tqdm
import sys
print("Imported all modules in _06_save_data.py")

if __name__ == "__main__":
    # load the different sets
    with open(args.SPECTRA_LIST, 'rb') as file:
        real_spectras = dill.load(file)

    with open(os.path.join(args.DILL_PATH, 'data_simulation_500.dill'), 'rb') as file:
        simulated_spectras = dill.load(file)

    with open(os.path.join(args.DILL_PATH, "spectra_list_generated_500.dill"), 'rb') as file:
        generated_spectras = dill.load(file)
    print("opened all spectra lists")

    all_spectras = real_spectras + simulated_spectras + generated_spectras
    print(len(all_spectras))

    for sp in tqdm(simulated_spectras, desc='Calculating'):
        sp.to_tensor(scenario="sc")
        if torch.isnan(sp.energy_level_tensor).any():
            print(sp.name)
            print(sp.spectrum_type)
            raise Exception("NaN in tensor")

    data_loader = SpectraDataLoader(
        spectra_list=real_spectras,
        test_size=0.1,
        n_folds=5,
        batch_size=4,
        scenario="sc",
        num_workers=7,
        coarseness=8,
        data_kind="real"
    )
    data_loader.fold(fold_index=1, n_augments_per_spectrum=0)
    data_loader.precompute_tensors()
    data_loader.save_data()
    training_loader, validation_loader, test_loader = data_loader.get_data()

    print("DataLoader saved.")
