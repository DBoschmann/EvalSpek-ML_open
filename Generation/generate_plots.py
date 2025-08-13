import sys
from pathlib import Path

# Determine the parent folder.
# __file__ is the path to the current script.
parent_folder = Path(__file__).resolve().parent.parent

# Add the parent folder to the module search path.
sys.path.insert(0, str(parent_folder))

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import _00_args as args
import dill

with open(args.SPECTRA_LIST, 'rb') as file:
    real_spectras = dill.load(file)

elements = range(1,93,1)
thresholds = [0, 0.1, 1, 5, 10, 20, 50, 95]

counts_dict = {
    (element, thr): 0
    for element in elements
    for thr in thresholds
}
data = {}
for i, sp in enumerate(real_spectras):
    data[i] = sp.composition['w%\nel/el']


df = pd.DataFrame(data)

for element in df.index:
    for comp in df.columns:
        value = df.loc[element, comp]
        for thr in thresholds:
            if value > thr:
                counts_dict[(element, thr)] += 1
    

data_list = []
for (element, thr), count in counts_dict.items():
    data_list.append({"Element": element, "Threshold": thr, "Count": count})

counts_df = pd.DataFrame(data_list)
# Make sure Threshold is treated as an ordered category (optional)
counts_df['Threshold'] = pd.Categorical(
    counts_df['Threshold'],
    categories=sorted(thresholds),  # ascending numeric sort
    ordered=True
)
counts_df.sort_values(['Element', 'Threshold'], inplace=True)

# Unique elements and thresholds in sorted order
elements = counts_df['Element'].unique()
threshold_cats = counts_df['Threshold'].cat.categories

# Set up x-coordinates for each element
x = np.arange(len(elements))
bar_width = 0.9  # broader bars
#colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan', 'magenta', 'yellow']
colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(threshold_cats)))

fig, ax = plt.subplots(figsize=(10, 6))
for i, thr in enumerate(threshold_cats):
    subset = counts_df[counts_df['Threshold'] == thr]
    counts_for_thr = subset['Count'].values  # counts aligned with each element
    ax.bar(
        x,                    # use same x positions for overlap
        counts_for_thr,
        bar_width,
        label=f"{thr}%",
        color=colors[i],
        alpha=0.6             # adjust transparency to see overlap
    )

ax.set_xticks(x)
ax.set_xticklabels(elements, rotation=90)
ax.set_yscale('log')
ax.set_ylabel('Number of DataFrames (log scale)')
ax.set_title('Number of DataFrames Exceeding Elemental Thresholds')
ax.legend(title='Threshold', loc='upper right')

plt.tight_layout()
plt.show()
plt.savefig('Number_of_elements.svg', format='svg')
