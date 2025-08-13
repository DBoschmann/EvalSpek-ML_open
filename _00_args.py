import os
import torch
import numpy as np
import gc
import dill
from datetime import datetime
import pandas as pd
from pytorch_lightning.callbacks import EarlyStopping
import subprocess

# Set the maximum number of rows and columns to display
pd.set_option('display.max_rows', 10000)  # Or None to show all rows
pd.set_option('display.max_columns', 500)  # Or None to show all columns
pd.set_option('display.max_colwidth', 200)  # sets the maximum width of each column to 20 characters
pd.set_option('display.width', 1000)  # Width in characters
FOLDER_NAME = "Comparison_old_paper"



def ensure_folder_exists(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"Created directory: {folder_path}")
    else:
        print(f"Directory already exists: {folder_path}")


def get_path_to_git(current_path):
    # Check if 'git' is in the path

    git_index = current_path.find('Git')
    if git_index != -1:
        # Return the path up to and including 'git'
        return current_path[:git_index + 4]
    else:
        # 'git' not found in the path
        return "You are not in your git folder."

SEED_VALUE=42

# NN parameters

MAX_ENERGY_LEVELS= 16795

HIGHEST_ELEMENT = 92
PATIENCE = 50
CALLBACK = EarlyStopping(monitor='val_loss',  # Validation loss to monitor
                        min_delta=0.000,  # Minimum change to qualify as an improvement
                        patience=PATIENCE,  # Number of epochs with no improvement after which training will be stopped
                        verbose=True
                        )

#paths to all important folders and files
PATH_TO_GIT = get_path_to_git(str(os.getcwd())) #Path to the main folder, in here should be the EvalSpek folder and the Data folder
PATH = os.path.join(PATH_TO_GIT, FOLDER_NAME)
DATA_FOLDER = os.path.join(PATH_TO_GIT, "NewData")
NEW_DATA_FOLDER = os.path.join(PATH_TO_GIT, "NewData")
CURRENT_DATE = datetime.now().strftime("%Y-%m-%d")
PLOT_PATH = os.path.join(PATH, "plots")
DILL_PATH = os.path.join(PATH, "dills")
MODEL_PATH = os.path.join(PATH, "Models")
TB_LOGS_PATH=os.path.join(PATH, f"tb_logs/{CURRENT_DATE}")
DATA_FILE_PATHS = os.path.join(DILL_PATH, "data_triplets.dill")
SPECTRA_LIST = os.path.join(DILL_PATH, "spectra_list.dill")
DATALOADER_PATH = os.path.join(DILL_PATH, "dataloader.dill")




# Elemental lists and dicts
elements_data = [
    (1, "H", "Hydrogen"), (2, "He", "Helium"), (3, "Li", "Lithium"),
    (4, "Be", "Beryllium"), (5, "B", "Boron"), (6, "C", "Carbon"),
    (7, "N", "Nitrogen"), (8, "O", "Oxygen"), (9, "F", "Fluorine"),
    (10, "Ne", "Neon"), (11, "Na", "Sodium"), (12, "Mg", "Magnesium"),
    (13, "Al", "Aluminum"), (14, "Si", "Silicon"), (15, "P", "Phosphorus"),
    (16, "S", "Sulfur"), (17, "Cl", "Chlorine"), (18, "Ar", "Argon"),
    (19, "K", "Potassium"), (20, "Ca", "Calcium"), (21, "Sc", "Scandium"),
    (22, "Ti", "Titanium"), (23, "V", "Vanadium"), (24, "Cr", "Chromium"),
    (25, "Mn", "Manganese"), (26, "Fe", "Iron"), (27, "Co", "Cobalt"),
    (28, "Ni", "Nickel"), (29, "Cu", "Copper"), (30, "Zn", "Zinc"),
    (31, "Ga", "Gallium"), (32, "Ge", "Germanium"), (33, "As", "Arsenic"),
    (34, "Se", "Selenium"), (35, "Br", "Bromine"), (36, "Kr", "Krypton"),
    (37, "Rb", "Rubidium"), (38, "Sr", "Strontium"), (39, "Y", "Yttrium"),
    (40, "Zr", "Zirconium"), (41, "Nb", "Niobium"), (42, "Mo", "Molybdenum"),
    (43, "Tc", "Technetium"), (44, "Ru", "Ruthenium"), (45, "Rh", "Rhodium"),
    (46, "Pd", "Palladium"), (47, "Ag", "Silver"), (48, "Cd", "Cadmium"),
    (49, "In", "Indium"), (50, "Sn", "Tin"), (51, "Sb", "Antimony"),
    (52, "Te", "Tellurium"), (53, "I", "Iodine"), (54, "Xe", "Xenon"),
    (55, "Cs", "Cesium"), (56, "Ba", "Barium"), (57, "La", "Lanthanum"),
    (58, "Ce", "Cerium"), (59, "Pr", "Praseodymium"), (60, "Nd", "Neodymium"),
    (61, "Pm", "Promethium"), (62, "Sm", "Samarium"), (63, "Eu", "Europium"),
    (64, "Gd", "Gadolinium"), (65, "Tb", "Terbium"), (66, "Dy", "Dysprosium"),
    (67, "Ho", "Holmium"), (68, "Er", "Erbium"), (69, "Tm", "Thulium"),
    (70, "Yb", "Ytterbium"), (71, "Lu", "Lutetium"), (72, "Hf", "Hafnium"),
    (73, "Ta", "Tantalum"), (74, "W", "Tungsten"), (75, "Re", "Rhenium"),
    (76, "Os", "Osmium"), (77, "Ir", "Iridium"), (78, "Pt", "Platinum"),
    (79, "Au", "Gold"), (80, "Hg", "Mercury"), (81, "Tl", "Thallium"),
    (82, "Pb", "Lead"), (83, "Bi", "Bismuth"), (84, "Po", "Polonium"),
    (85, "At", "Astatine"), (86, "Rn", "Radon"), (87, "Fr", "Francium"),
    (88, "Ra", "Radium"), (89, "Ac", "Actinium"), (90, "Th", "Thorium"),
    (91, "Pa", "Protactinium"), (92, "U", "Uranium"), (93, "Np", "Neptunium"),
    (94, "Pu", "Plutonium"), (95, "Am", "Americium"), (96, "Cm", "Curium"),
    (97, "Bk", "Berkelium"), (98, "Cf", "Californium"), (99, "Es", "Einsteinium"),
    (100, "Fm", "Fermium"), (101, "Md", "Mendelevium"), (102, "No", "Nobelium"),
    (103, "Lr", "Lawrencium"), (104, "Rf", "Rutherfordium"), (105, "Db", "Dubnium"),
    (106, "Sg", "Seaborgium"), (107, "Bh", "Bohrium"), (108, "Hs", "Hassium"),
    (109, "Mt", "Meitnerium"), (110, "Ds", "Darmstadtium"), (111, "Rg", "Roentgenium"),
    (112, "Cn", "Copernicium"), (113, "Nh", "Nihonium"), (114, "Fl", "Flerovium"),
    (115, "Mc", "Moscovium"), (116, "Lv", "Livermorium"), (117, "Ts", "Tennessine"),
    (118, "Og", "Oganesson")
]

# Generate the first dictionary: Name and Symbol to Atomic Number - 1
ELEMENTS = {name: atomic_num - 1 for atomic_num, symbol, name in elements_data}
ELEMENTS.update({symbol: atomic_num - 1 for atomic_num, symbol, name in elements_data})

# Generate the second dictionary: Atomic Number to Symbol
ATOMIC_SYMBOL_TO_SYMBOL = {atomic_num: symbol for atomic_num, symbol, name in elements_data}
ELEMENT_SYMBOLS =  [
    'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
    'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca',
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr',
    'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn',
    'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd',
    'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb',
    'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th',
    'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm',
    'Md', 'No', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds',
    'Rg', 'Cn', 'Nh', 'Fl', 'Mc', 'Lv', 'Ts', 'Og'
]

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

def load_normalized_spectra():
    normalized_spectra_path = os.path.join(PATH, "normalized_spectra.xlsx")
    normalized_spectra_sheet = "Sheet1"

    NORMALIZED_SPECTRA = pd.read_excel(normalized_spectra_path, 
                                       sheet_name=normalized_spectra_sheet, 
                                       skiprows=1, nrows=MAX_ENERGY_LEVELS)

    NORMALIZED_SPECTRA.fillna(0, inplace=True)

    NORMALIZED_SPECTRA_TENSOR = torch.from_numpy( #_CPU
        NORMALIZED_SPECTRA.iloc[:, 2:93].values
    ).float()
    NORMALIZED_SPECTRA_EFF = pd.read_excel(normalized_spectra_path, 
                                           sheet_name='Sheet2', header=4)['Eff-Bud'][:16795]

    NORMALIZED_SPECTRA_EFF.fillna(1, inplace=True)

    AVAILABLE_ELEMENTS_LOC = [1, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 19,
                              20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 35,
                              38, 40, 47, 48, 49, 50, 51, 52, 53, 56, 57, 60, 62, 63,
                              64, 66, 68, 70, 72, 73, 74, 75, 77, 78, 79, 82]

    AVAILABLE_ELEMENTS_ILOC = [indx - 1 for indx in AVAILABLE_ELEMENTS_LOC]

    NORMALIZED_SPECTRA_TENSOR_ILOC = NORMALIZED_SPECTRA_TENSOR[:, AVAILABLE_ELEMENTS_ILOC]

    return {
        "NORMALIZED_SPECTRA": NORMALIZED_SPECTRA,
        "NORMALIZED_SPECTRA_TENSOR": NORMALIZED_SPECTRA_TENSOR,
        "NORMALIZED_SPECTRA_EFF": NORMALIZED_SPECTRA_EFF,
        "AVAILABLE_ELEMENTS_LOC": AVAILABLE_ELEMENTS_LOC,
        "AVAILABLE_ELEMENTS_ILOC": AVAILABLE_ELEMENTS_ILOC,
        "NORMALIZED_SPECTRA_TENSOR_ILOC": NORMALIZED_SPECTRA_TENSOR_ILOC
    }
    
def get_sigma():
    """Returns MIN_SIGMA and MIN_SIGMA[AVAILABLE_ELEMENTS_LOC]"""
    try:
        with open(os.path.join(DILL_PATH, "min_sigma.dill"), 'rb') as file:
            MIN_SIGMA =dill.load(file)
    except FileNotFoundError:
        MIN_SIGMA = np.zeros(92)
        print("The file 'min_sigma.dill' does not exist. Please run the script '_03_Calc_sigma.py' to create the file.")
    return MIN_SIGMA

def get_all_data():
    """Returns the DataFrame with all data from the dill file 'elemental_spectra_simulation.dill'."""
    with open(os.path.join(DILL_PATH, 'elemental_spectra_simulation.dill'), 'rb') as f:
        ALL_DATA_DF=dill.load(f)
    return ALL_DATA_DF
