import sys
from pathlib import Path

# Determine the parent folder.
# __file__ is the path to the current script.
parent_folder = Path(__file__).resolve().parent.parent

# Add the parent folder to the module search path.
sys.path.insert(0, str(parent_folder))

from _05_spectrum import spectrum
import _00_args as args
import numpy as np
from datetime import datetime 
import pandas as pd
import os
import random
import dill


NORMALIZED_SPECTRA_DICT = args.load_normalized_spectra()

def read_normalized_spectra():
    #Generate data
    #get normalized spectra
    normalized_spectra = []
    energy = NORMALIZED_SPECTRA_DICT["NORMALIZED_SPECTRA"].iloc[:,0]
    efficiency = NORMALIZED_SPECTRA_DICT["NORMALIZED_SPECTRA_EFF"]
    sigma = args.get_sigma()
    for i in NORMALIZED_SPECTRA_DICT["AVAILABLE_ELEMENTS_LOC"]:
        composition = pd.DataFrame(data= {"w%\nel/el": np.zeros(len(NORMALIZED_SPECTRA_DICT["AVAILABLE_ELEMENTS_LOC"])), "sigma": sigma}, index = NORMALIZED_SPECTRA_DICT["AVAILABLE_ELEMENTS_LOC"])
        composition.loc[i, "w%\nel/el"]= 100
        composition['unc\n%.4']= sigma
        spec = spectrum(energy_level = pd.DataFrame(data = {"Energy": energy, "Counts": NORMALIZED_SPECTRA_DICT["NORMALIZED_SPECTRA"].iloc[:,i+2], "Efficiency": efficiency}),
                peaks = None,
                composition= composition,
                columns=['w%\nel/el','unc\n%.4'],
                index= range(1, len(energy)+1),
                weight = 1,
                live_time=1,
                flux = 1, 
                files= None,
                date = datetime.now(),
                name="element_" + str(i+1),
                width = 0.7,
                eff_file = os.path.join(args.PATH, "eff.xlsm"),
                c_energy_level=['Normalized Counts'], 
                c_peaks=['CHANNEL', 'ENERGY'], 
                c_composition=['w%\nel/el', 'sigma'],
                p = False,
                spectrum_type="generated")
        spec.calc_uncertainty()
        normalized_spectra.append(spec)
    return normalized_spectra
        
def combine_spectra(spectra1: spectrum, spectra2: spectrum, factor1: float= 0.5, name: str = "combined", noisefactor: float = 0.03):
    """Adds two spectra together with the given factor factor1 and factor2=1-factor1"""
    # Combine spectra
    if noisefactor > 0:
        noise1 = np.random.normal(1-noisefactor, 1+noisefactor, len(spectra1.energy_level['Counts']))
        noise2 = np.random.normal(1-noisefactor, 1, len(spectra2.energy_level['Counts']))
        spectra1.energy_level['Counts'] = noise1 * spectra1.energy_level['Counts'] 
        spectra2.energy_level['Counts'] = noise2 * spectra2.energy_level['Counts']
        spectra1.composition['w%\nel/el'] = np.clip(np.random.normal(1-noisefactor, 1+noisefactor, len(spectra1.composition['w%\nel/el']))* spectra1.composition['w%\nel/el'], 
                                                    a_min=spectra1.composition['Uncertainty (min)'], 
                                                    a_max=spectra1.composition['Uncertainty (max)'])
        spectra2.composition['w%\nel/el'] = np.clip(np.random.normal(1-noisefactor, 1+noisefactor, len(spectra2.composition['w%\nel/el']))* spectra2.composition['w%\nel/el'], 
                                                    a_min=spectra2.composition['Uncertainty (min)'], 
                                                    a_max=spectra2.composition['Uncertainty (max)'])
        spectra1.composition['unc\n%.4'] *= (1+2*noisefactor)
        spectra2.composition['unc\n%.4'] *= (1+2*noisefactor)
        
    if 0>=factor1 or factor1 >= 1:
        raise ValueError("Factor1 must be between 0 and 1")
    spec = spectrum(energy_level = factor1 * spectra1.energy_level + (1-factor1) * spectra2.energy_level,
            peaks = None,
            composition= factor1 * spectra1.composition + (1-factor1) * spectra2.composition,
            columns=['w%\nel/el','unc\n%.4'],
            index= range(1, len(spectra1.energy_level['Energy'])+1),
            weight = 1,
            live_time=1,
            flux = 1, 
            files= None,
            date = datetime.now(),
            name=name,
            width = 0.7,
            eff_file = os.path.join(args.PATH, "eff.xlsm"),
            c_energy_level=['Normalized Counts'], 
            c_peaks=['CHANNEL', 'ENERGY'], 
            c_composition=['w%\nel/el', 'sigma'],
            p = False,
            spectrum_type="generated")
    spec.calc_uncertainty()
    spec.normalize_counts()
    return spec


def gen_spectra(n: int, spectra: list = None):
    """Generates n spectra"""
    if spectra is None:
        spectra = read_normalized_spectra()
    fails = 0
    while len(spectra) < n:
        try:
            random1 = random.randint(0, len(spectra)-1)
            random2 = random.randint(0, len(spectra)-1)
            new = combine_spectra(spectra[random1], spectra[random2], factor1=random.randint(10, 90)/100, noisefactor=0)
            spectra.append(new)
        except ValueError as e:
            print(e)
            print(len(spectra))
            fails += 1
            continue
    return spectra


def add_noise(spectra: spectrum, noisefactor: float = 0.05):
    """Adds noise to the spectrum"""
    noise = np.random.normal(1, noisefactor, len(spectra.energy_level['Counts']))
    spectra.energy_level['Counts'] = noise * spectra.energy_level['Counts']
    spectra.composition['w%\nel/el'] = np.clip(np.random.normal(1-noisefactor, 1+noisefactor, len(spectra.composition['w%\nel/el']))* spectra.composition['w%\nel/el'], 
                                                a_min=spectra.composition['Uncertainty (min)'], 
                                                a_max=spectra.composition['Uncertainty (max)'])
    spectra.composition['unc\n%.4'] *= (1+2*noisefactor)
    return spectra


if __name__ == "__main__":
    normalized_spectra = read_normalized_spectra()
    with open(os.path.join(args.DILL_PATH, f"normalized_spectra.dill"), 'wb') as file:
        dill.dump(normalized_spectra, file)
    spectra = gen_spectra(500, spectra=normalized_spectra)
    noisy_spectra = [add_noise(spec) for spec in spectra]
    with open(os.path.join(args.DILL_PATH, f"spectra_list_generated_500.dill"), 'wb') as file:
        dill.dump(noisy_spectra, file)
