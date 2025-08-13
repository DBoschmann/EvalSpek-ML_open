import sys
from pathlib import Path

# Determine the parent folder.
# __file__ is the path to the current script.
parent_folder = Path(__file__).resolve().parent.parent

# Add the parent folder to the module search path.
sys.path.insert(0, str(parent_folder))

import zipfile
import _00_args as args
import os
import glob
import re
import pandas as pd
from io import StringIO
import random
import numpy as np
import matplotlib.pyplot as plt
import dill


NORMALIZED_SPECTRA_DICT = args.load_normalized_spectra()


def read_zips(zip_path):
    with zipfile.ZipFile(zip_path, 'r') as z:
        # List all file names in the ZIP archive
        file_list = z.namelist()
        if file_list:
            # If there's just one file, or if you know the txt file's name,
            # you can select it directly. For multiple files, filter by '.txt':
            txt_files = [name for name in file_list if name.endswith('.txt')]
            if txt_files:
                txt_filename = txt_files[0]  # or choose the specific file you want
                with z.open(txt_filename) as f:
                    # Read file content as bytes then decode to a string
                    content = f.read().decode('utf-8')
                    return content
            else:
                print("No .txt file found in the archive.")
        else:
            print("The ZIP archive is empty.")

def find_zip_paths(parent_folder=os.path.join(args.PATH_TO_GIT, 'pgaa/spectra')):
    pattern = os.path.join(parent_folder, "*_suppressed_spectra_zeros_32_subsets.txt.zip")
    matching_files = glob.glob(pattern)
    return matching_files


def read_txt(txt_content):
    header = ['Energy']
    for i in range(32):
        header.append(f'Counts_{i}')
    csv_data = StringIO(txt_content)

    # Read the CSV data using whitespace as delimiter
    df = (pd.read_csv(csv_data, delimiter=r'\s+', header=None)
        .fillna(0)
        .astype(float))
    df.columns = header
    return df


def extract_mass_and_element(filepath):
    # Get the filename from the complete filepath
    filename = os.path.basename(filepath)
    # Define a regex pattern to match:
    # - 1 to 3 digits at the beginning (mass number)
    # - A hyphen (optional based on your naming, adjust if necessary)
    # - 1 or 2 letters (elemental symbol)
    pattern = r'^(\d{1,3})-?([A-Za-z]{1,2})'
    match = re.match(pattern, filename)
    if match:
        mass_number = match.group(1)
        elemental_symbol = match.group(2)
        return mass_number, elemental_symbol
    else:
        print("No match found.")
        return None, None


def get_abundances(file):
    
    # Open the file and read all lines
    with open(file, 'r') as f:
        lines = f.readlines()

    # Compile a regex pattern:
    #   - '--->' followed by any whitespace
    #   - 'Isotope:' then one or more non-whitespace characters (the isotope, e.g., "Kr78")
    #   - then 'Z =' and a number, 'N =' and a number,
    #   - then 'A =' and a number (which can include decimals), followed by "g/mole"
    #   - finally, "abundance:" and a number (the percentage) followed by a '%'
    pattern = re.compile(
        r'--->\s+Isotope:\s+([A-Za-z]{1,2})(\d{1,3})\s+Z\s*=\s*(\d+)\s+N\s*=\s*(\d+)\s+A\s*=\s*([\d.]+)\s*g/mole\s+abundance:\s*([\d.]+)\s*%'
    )

    # Extract all matching lines and capture the groups
    matches = []
    for line in lines:
        match = pattern.search(line)
        if match:
            # Each match returns a tuple:
            # (isotope, atomic number Z, neutron number N, atomic mass A, abundance)
            matches.append(match.groups())
    df = pd.DataFrame(matches, columns=['Elemental symbol', 'Mass number (natural occurance)', 'Z', 'N', 'A', 'Abundance'])
    return df

def get_sum_of_k0(file):
        # Open the file and read all lines
    with open(file, 'r') as f:
        lines = f.readlines()

    # Define the pattern:
    # - Literal "Sum_of_k_0s("
    # - Capture one or more digits: (\d+)
    # - A hyphen and one or more letters: -([A-Za-z]+)
    # - A literal closing parenthesis: \)
    # - One or more whitespace characters: \s+
    # - Capture a numeric value that can be a float or in scientific notation:
    #   ([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
    pattern = re.compile(
        r"Sum_of_k_0s\((\d+)-([A-Za-z]+)\)\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"   )
    matches = []
    for line in lines:
        match = pattern.search(line)
        if match:
            # Each match returns a tuple:
            # (isotope, atomic number Z, neutron number N, atomic mass A, abundance)
            matches.append(match.groups())
    df = pd.DataFrame(matches, columns=['Mass number (enriched)', 'Elemental symbol',  'Sum_of_k0'])
    return df

def choose_row(df:pd.DataFrame, mass_number:int, elemental_symbol:str):
    return df[(df['Mass number (natural occurance)'] == mass_number) & (df["Elemental symbol"] == elemental_symbol)]

def get_spectral_data():
    df = pd.DataFrame(columns=['Mass number (enriched)', 'Elemental symbol', 'Data'])
    for zip_path in find_zip_paths():
        mass_number, elemental_symbol = extract_mass_and_element(zip_path)
        txt_content = read_zips(zip_path)
        df_element = read_txt(txt_content)
        if mass_number == 4 and elemental_symbol == 'He':
            print(txt_content)
        new_row = {'Mass number (enriched)': mass_number, 'Elemental symbol': elemental_symbol, 'Data': df_element}
        df.loc[len(df)] = new_row
    return df


def get_elemental_spectra(df:pd.DataFrame, elemental_symbol, print_errors=False):
    #check if elemental symbol is a string
    if isinstance(elemental_symbol, str):
        rows = df[df['Elemental symbol'] == elemental_symbol]
    elif isinstance(elemental_symbol, int):
        rows = df[df['Z'] == elemental_symbol]
    else:
        print("Elemental symbol must be a string or an int")
        return None
    counts = np.zeros(21001)
    for idx, row in enumerate(rows.index):
        #choose a Count column from 0 to 31
        #print(row.columns)
        #print(row.index)
        i = random.randint(0, 31)
        try:
            if isinstance(rows.loc[row]['Data'], pd.DataFrame):
                row_index = idx
                if not np.isnan(rows.loc[row]['factor']):
                    counts += rows.loc[row]['Data'][f'Counts_{i}']*rows.loc[row]['factor']
        except:
            print(pd.isna(rows.loc[row]['Data']))
            print(f"Error at row {row}")
            print(rows.loc[row])
            print(choose_row(df, rows.loc[row]['Mass number (natural occurance)'], rows.loc[row]['Elemental symbol']))
            raise ValueError
        if print_errors:
            if pd.isna(counts).any():
                print(f"Element: {elemental_symbol}")
                print(f"Mass number: {rows.loc[row]['Mass number (natural occurance)']}")
                print(f"Counts: {rows.loc[row]['Data'][f'Counts_{i}']}")
                print(rows.loc[row])
                raise ValueError("Elemental spectrum has nan values.")
        if isinstance(rows.loc[row]['Data'], pd.DataFrame):
            data = {'Energy (KeV)': rows.loc[rows.index[idx]]['Data']['Energy']*1000, 'Counts': counts}
    return pd.DataFrame(data=data)




if __name__ == '__main__':
    # columns= ['Elemental symbol', 'Mass number (natural occurance)', 'Z', 'N', 'A', 'Abundance']
    abundances = get_abundances(os.path.join(args.PATH_TO_GIT, 'pgaa/infos/G4_Pure_materials.txt')) 
    #print(abundances.columns)
    abundances['Mass number (natural occurance)'] = abundances['Mass number (natural occurance)'].astype(int)
    abundances['Mass number (enriched)'] = abundances['Mass number (natural occurance)']+1
    #columns=['Mass number (enriched)', 'Elemental symbol', 'Data']
    spectral_data = get_spectral_data()
    spectral_data['Mass number (enriched)'] = spectral_data['Mass number (enriched)'].astype(int)
    spectral_data['Mass number (natural occurance)'] = spectral_data['Mass number (enriched)']-1
    #columns=['Mass number (enriched)', 'Elemental symbol',  'Sum_of_k0']
    sum_of_k0 =get_sum_of_k0(os.path.join(args.PATH_TO_GIT, 'pgaa/infos/Sum_of_k0s_correct.txt'))
    sum_of_k0['Mass number (enriched)'] = sum_of_k0['Mass number (enriched)'].astype(int)
    sum_of_k0['Mass number (natural occurance)'] = sum_of_k0['Mass number (enriched)']-1
    
    all_data = pd.merge(abundances, spectral_data, on=['Elemental symbol', 'Mass number (natural occurance)','Mass number (enriched)'], how='outer')
    all_data = all_data.dropna(subset=['Z'])
    all_data['Z'] = all_data['Z'].astype(int)
    all_data['factor'] = all_data['Abundance'].astype(float)*all_data['Mass number (natural occurance)'].astype(float)*sum_of_k0['Sum_of_k0'].astype(float)
    elemental_spectra =[]
    errors_in = []
    print(sum_of_k0['Sum_of_k0'])
    for element in NORMALIZED_SPECTRA_DICT["AVAILABLE_ELEMENTS_LOC"]:
        single_spectra =get_elemental_spectra(all_data, element)
        elemental_spectra.append(single_spectra)

        # Plot columns 'y' and 'z' against 'x'
        plt.rcParams['lines.linewidth'] = 0.1
        single_spectra.plot(x='Energy (KeV)', y=['Counts'], kind='line', marker=None)
        plt.title(f"Element {element}")
        plt.xlabel('Energy (KeV)')
        plt.ylabel('Counts')
        plt.savefig(f'Element_{element}_simulated.png', format='png')
        plt.close()
    print('errors in: ', errors_in)
    with open(os.path.join(args.DILL_PATH, 'elemental_spectra_simulation.dill'), 'wb') as f:
        dill.dump(all_data, f)

