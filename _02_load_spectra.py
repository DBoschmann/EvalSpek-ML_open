import _00_args as args
from _05_spectrum import spectrum
import dill
import os
from tqdm import tqdm

with open(args.DATA_FILE_PATHS, 'rb') as file:
    paths = dill.load(file)

spectras = []
corrupted = {}

spec = spectrum(files=paths[0])  # Test if the first file can be loaded

for p in tqdm(paths, desc='Calculating'):
    try:
        spec = spectrum(files=p) 
        spectras.append(spec)  
    except AssertionError as e:
        print('Error in: ', p, 'Error: ', e, sep='\n')
        corrupted[p] = e
        continue
    except FileNotFoundError as e:
        print('Error in: ', p, 'Error: ', e, sep='\n')
        corrupted[p] = e
        continue 
    except Exception as e:
        print('Error in: ', p, 'Error: ', e, sep='\n')
        corrupted[p] = e
        continue
print('Corrupted files: ', corrupted)

with open(os.path.join(args.DILL_PATH, "data_triplets_corrupted.dill"), 'wb') as file:
    dill.dump(corrupted, file)

with open(args.SPECTRA_LIST, 'wb') as file:
    dill.dump(spectras, file)