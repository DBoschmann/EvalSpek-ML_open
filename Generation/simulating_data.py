import sys
from pathlib import Path

# Determine the parent folder.
# __file__ is the path to the current script.
parent_folder = Path(__file__).resolve().parent.parent

# Add the parent folder to the module search path.
sys.path.insert(0, str(parent_folder))
import _00_args as args
from data_simulation_info import get_elemental_spectra
import numpy as np
from _05_spectrum import spectrum
import pandas as pd
import os 
import dill
from tqdm import tqdm
import time

ALL_SPECTRAL_DATA = args.get_all_data()
NORMALIZED_SPECTRA_DICT = args.load_normalized_spectra()

def simulate_spectra(df = ALL_SPECTRAL_DATA, composition = np.zeros(len(NORMALIZED_SPECTRA_DICT["AVAILABLE_ELEMENTS_LOC"]))):
    """
    Simulates a spectrum based on the composition of the elements given in the composition array.
    The composition array should have the same length as the number of elements in the dataset.
    The composition array should be normalized to 1.
    """
    if round(np.sum(composition), 4) != 1:
        raise ValueError("Composition array is not normalized to 1.")
    simulated_spectrum = np.zeros(21001)
    for i, element in enumerate(NORMALIZED_SPECTRA_DICT["AVAILABLE_ELEMENTS_LOC"]):
        if np.isnan(get_elemental_spectra(df, element)['Counts']).any():
            print(f"Element: {element}")
            get_elemental_spectra(df, element, print_errors=True)
            raise ValueError("Elemental spectrum has nan values.")
        simulated_spectrum += composition[i] * get_elemental_spectra(df, element)['Counts']
    if np.isnan(simulated_spectrum).any():
        print(simulated_spectrum)
        raise ValueError("Simulated spectrum has nan values.")
    energy_values = range(0, 21001)  # Adjust the range as needed
    df_spectrum = pd.DataFrame(data={'Counts':simulated_spectrum[:2**14], 'Energy':energy_values[:2**14]}, index=range(1,2**14+1))
    df_composition = pd.DataFrame(data={'w%\nel/el':100*composition, 'unc\n%.4':args.get_sigma()}, index=NORMALIZED_SPECTRA_DICT["AVAILABLE_ELEMENTS_LOC"])
    simulated_spec = spectrum(energy_level= df_spectrum,
                peaks=None,
                composition= df_composition, 
                weight=1,
                live_time=1,
                flux= 1, 
                name= 'Simulated Spectrum',
                width = 0.7,
                spectrum_type="simulated")
    
    simulated_spec.energy_rebinning()
    simulated_spec.energy_level['Efficiency'] = np.ones(len(simulated_spec.energy_level['Counts']))
    simulated_spec.approx_background()
    simulated_spec.calc_uncertainty()
    simulated_spec.normalize_counts()
    simulated_spec.normalization_distribution()
    simulated_spec.reconstruct_spectra()
    simulated_spec.calc_sigma()  # add this line, after the sigma file is generated
    simulated_spec.to_tensor()
    return simulated_spec


def generate_composition():
    """
    Generates a random composition array that is normalized to 1.
    """
    composition = np.random.random(len(NORMALIZED_SPECTRA_DICT["AVAILABLE_ELEMENTS_LOC"]))
    composition /= np.sum(composition)
    return composition

def simulate_spectra_with_random_composition(number_of_spectra):
    """
    Simulates a spectrum with a random composition.
    """
    spectras = []
    for i in tqdm(range(number_of_spectra), desc='Calculating'):
        composition = generate_composition()
        spectras.append(simulate_spectra(composition=composition))
    return spectras


if __name__ == "__main__":
    composition = generate_composition()
    print(composition.sum())
    simulated_spectrum = simulate_spectra(composition=composition)
    simulated_spectrum.plot_spectra()
    spectras=simulate_spectra_with_random_composition(500)
    with open(os.path.join(args.DILL_PATH, 'data_simulation_500.dill'), 'wb') as f:
        dill.dump(spectras, f)


