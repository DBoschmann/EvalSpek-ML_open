import dill
import pandas as pd
import _00_args as args
import os

#This creates the "min_sigma.dill" file in the DILL_PATH folder
#The sigma is only used for the normalization of the loss function
#while training the neural network

with open(args.SPECTRA_LIST, 'rb') as file:
    spectras=dill.load(file)

df = pd.DataFrame()

data = {}
for i, spec in enumerate(spectras):
    data[f"{i}"] = spec.composition["sigma"]
df = pd.DataFrame(data)

sigma = df.where(df > 0).min(axis=1)
sigma = sigma.dropna()

with open(os.path.join(args.DILL_PATH, "min_sigma.dill"), 'wb') as file:
    dill.dump(sigma, file)

for spectra in spectras:
    spectra.calc_sigma()

with open(args.SPECTRA_LIST, 'wb') as file:
    dill.dump(spectras, file)


    