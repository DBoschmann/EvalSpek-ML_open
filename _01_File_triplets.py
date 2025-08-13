import re
from pathlib import Path
import _00_args as args
import dill

# Here you have to specify the path to your data folder and the script will 
# create a dill with all data path triplets, of (Spectrum, PKL, Analysis) 
# for each common prefix e.g. P01234. Those triplets can directly be used 
# with the spectrum class.

# Base directory and subfolders
parent_folder = Path(args.PATH_TO_GIT)
base_dir = parent_folder / "SpectraforML"
subfolders = {
    "Analysis": base_dir / "Analysis",
    "PKL": base_dir / "PKL",
    "Spectrum": base_dir / "Spectrum"
}

# Pattern for files starting with P followed by 5 digits (e.g., "P12345")
pattern = re.compile(r"^(P\d{5})")

# Build a dictionary for each folder mapping the prefix to its file path.
files_by_prefix = {name: {} for name in subfolders}
for folder_name, folder_path in subfolders.items():
    for file_path in folder_path.iterdir():
        if file_path.is_file():
            match = pattern.match(file_path.name)
            if match:
                prefix = match.group(1)
                files_by_prefix[folder_name][prefix] = file_path.resolve()

# Find the common prefixes across all three subfolders.
common_prefixes = set(files_by_prefix["Analysis"].keys()) & \
                  set(files_by_prefix["PKL"].keys()) & \
                  set(files_by_prefix["Spectrum"].keys())

# Create triplets (Spectrum, PKL, Analysis) for each common prefix.
triplets = []
for prefix in sorted(common_prefixes):
    triplet = (files_by_prefix["Spectrum"][prefix],
               files_by_prefix["PKL"][prefix],
               files_by_prefix["Analysis"][prefix])
    triplets.append(triplet)

# Print the resulting triplets.
for spec, pkl, analysis in triplets:
    print("Spectrum:", spec)
    print("PKL:     ", pkl)
    print("Analysis:", analysis)
    print("-" * 40)
print(f"Found {len(triplets)} triplets.")

args.ensure_folder_exists(args.DILL_PATH)
print(len(triplets), "triplets found and saved to", args.DATA_FILE_PATHS)
# Save the triplets to a file using dill.
with open(args.DATA_FILE_PATHS, "wb") as file:
    dill.dump(triplets, file)
