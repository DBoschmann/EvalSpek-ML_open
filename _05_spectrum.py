print("--- Starting _05_spectrum.py", flush=True)
import pandas as pd
import torch
import numpy as np
print("--- start with _00_args", flush=True)
import _00_args 
print("--- Imported _00_args", flush=True)
import io
import datetime 
import re
import os
from typing import Union
import matplotlib.pyplot as plt
import warnings
import copy
from xlrd.biffh import XLRDError
from matplotlib import gridspec

pd.set_option('display.max_rows', 2**14)

print("--- Imported all modules in _05_spectrum.py", flush=True)

LOADED_NORMALZED_SPECTRA=_00_args.load_normalized_spectra()

class spectrum:
    def __init__(self, energy_level: pd.DataFrame=None,
                peaks: pd.DataFrame=None,
                composition: pd.DataFrame=None, 
                columns: list[str]=['w%\nel/el','unc\n%.4'],
                index: list[int]=range(1, _00_args.HIGHEST_ELEMENT+1),
                weight: float=0,
                live_time:float=0,
                flux: float = 0, 
                files: list[str]= None,
                date: datetime.datetime = None,
                name: str = None,
                width = 0.7,
                energy_level_tensor: torch.Tensor = None,
                peaks_tensor: torch.Tensor = None,
                composition_tensor: torch.Tensor = None,
                eff_file = os.path.join(_00_args.PATH, "eff.xlsm"),
                c_energy_level=['Normalized Counts', 'Reconstruction Counts'], 
                c_peaks=['CHANNEL', 'ENERGY'], 
                c_composition=['w%\nel/el', 'sigma'], # add 'sigma' only after generating the sigma file first
                p = False,
                max_tensor_channels = 2**14,
                spectrum_type = "real",
                total_normalized_counts = None
                ):
        
        """
        A class to store all relevant information about a PGAA spectrum.

        energy_level: pd.DataFrame
            A DataFrame containing the energy levels of the spectrum.
            It has two features: 'energy' and 'counts'.
            'energy' is the energy level in keV.
            'counts' is the number of counts at that energy level.
            it has a consistant length (normally 16795)
            additional features:
                Normalized Counts: The counts normalized to the live time, flux, efficiency and weigth.
                Efficiency: The efficiency curve of the spectrum.
                Min Counts: The minimum counts of the spectrum.
                Max Counts: The maximum counts of the spectrum.
                Background: The background of the spectrum.
                Normalized Background: The normalized background of the spectrum.
        peaks: pd.DataFrame
            A DataFrame containing the peaks of the spectrum.
            There are a variable amount of peaks.
            Every peak has the following features:
            CHSQ/SLIM: Measure of the quality of the fit (Good fits are below 1  (0.4-0.7 but not lower than 0.2).
            Channcel: The center channel of the peak.
            Peak Position Energy: The center energy of the peak
            E-UNC: The uncertainty of the energy level.
            FWHM keV: The full width at half maximum of the peak.
            UNC: The uncertainty of the peak.
            Area Counts: The area under the peak in counts
            %UNC: The uncertainty of the area.
                ['SLIM', 'CHANNEL', 'ENERGY', 'E-UNC', 'keV', 'UNC', 'COUNTS', '%UNC']
        composition: pd.DataFrame
            A DataFrame containing the composition of the spectrum.
            Right now, only the elemental percentage is given:
            'w%\nel/el' : The percentage of the element weigth in the spectrum.
        columns: list[str]
            The columns of the composition DataFrame.
        index: list[int]
            The index of the composition DataFrame.
        weight: float
            The weight of the iridiated compound.
        live_time: float
            live time of the spectrum while mesuring.
        flux: float
            The flux of the neutron beam.
        files: list[str]
            A list containing the filepaths of the spectrum.
            The order is the following:
            1. The raw spectrum file.
            2. The peak file.
            3. The composition file.
        date: datetime.datetime
            date the spectrum was taken (important for the efficiency curve)
        name: str
            The name of the spectrum.
            The first 6 digits of the filename
        width: float
            The width of the energy bins, which is used for rebinning.
        energy_level_tensor: torch.Tensor
            A tensor containing the energy levels of the spectrum.
        peaks_tensor: torch.Tensor
            A tensor containing the peaks of the spectrum.
        composition_tensor: torch.Tensor
            A tensor containing the composition of the spectrum.
            Dimensions: (# of elements, 1)
        c_energy_level: list[str]
            The columns of the energy_level DataFrame to be converted to a tensor.
        c_peaks: list[str]
            The columns of the peaks DataFrame to be converted to a tensor.
        c_composition: list[str]
            The columns of the composition DataFrame to be converted to a tensor.
        p: bool
            Print flag for debugging.
        max_tensor_channels: int
            The maximum number of channels for the energy level tensor
        total_normalized_counts: float
            The total counts of the spectrum, after normalization.
        """
        self.energy_level = energy_level
        self.peaks = peaks
        self.composition = composition
        self.weight = weight
        self.live_time = live_time
        self.files = files
        self.flux = flux
        self.columns = columns
        self.index = index
        self.date = date
        self.energy_level_tensor = energy_level_tensor
        self.peaks_tensor = peaks_tensor
        self.composition_tensor = composition_tensor
        self.eff_file = eff_file
        self.eff_sheet = None
        self.name = name
        self.width = width
        self.c_energy_level = c_energy_level
        self.c_peaks = c_peaks
        self.c_composition = c_composition
        self.max_tensor_channels = max_tensor_channels
        self.spectrum_type = spectrum_type
        if files is not None:
            self.load_files(p = p)
            self.raw_data_vector()
            self.energy_rebinning()
            self.approx_background()
            self.calc_uncertainty()
            self.normalize_counts()
            self.normalization_distribution()
            self.reconstruct_spectra()
            self.calc_sigma()  # add this line, after the sigma file is generated
            self.to_tensor(scenario="sc")
            
    def load_spectra(self, p=False):
        """
        Load the spectra from the txt or xls file.
        """
        try:
            file = os.path.join(_00_args.DATA_FOLDER, "spectrum", self.files[0])
            if p:
                print(f"loading spectra from file: {file}")
            if file.endswith('.txt'): # This should be the only case rigth now
                def find_dates_in_file(file_path):
                    # Define the date pattern (e.g., 2016-Nov-05 14:46:09)
                    date_pattern = r'\b\d{4}-[A-Za-z]{3}-\d{2} [0-2][0-9]:[0-5][0-9]:[0-5][0-9]\b'
                    
                    # Read the file content
                    with open(file_path, 'r') as file:
                        content = file.read()
                        
                        # Find all matching dates in the content
                        dates_found = re.findall(date_pattern, content)
                    
                    return dates_found
                self.date = find_dates_in_file(file)[0]
                
                with open(file) as f:
                    for line_num, line in enumerate(f, start=1):
                        if 'Energy Counts' in line:
                            break
                self.energy_level = (pd.read_csv(file, delimiter=r'\s+', skiprows=line_num-1)[['Energy', 'Counts']] # 
                                    .fillna(0)
                                    .reset_index(drop=True)
                                    .astype(float))
                self.energy_level.index += 1
                #if self.energy_level.isna().any().any():
                #    print("Error: NaN values in energy_level. file: ", file)
                self.energy_level.fillna(0, inplace=True)
            else: # this should not be happening, i.e. the file should be a txt file
                def find_integer_location(df, search_string):
                    # Create a boolean DataFrame by searching for the string in each cell
                    match = df.map(lambda x: search_string.lower() in str(x).lower())

                    # Get the row and column index of the first match
                    match_pos = match.stack()[match.stack()].index

                    # If we found a match
                    if not match_pos.empty:
                        row_label, col_label = match_pos[0]  # Get the first match
                        row_int = df.index.get_loc(row_label)  # Get the integer location of the row
                        col_int = df.columns.get_loc(col_label)  # Get the integer location of the column
                        return row_int, col_int
                    else:
                        return None  # Return None if no match is found
                df_date = pd.read_excel(file, engine='xlrd')
                df = pd.read_excel(file, usecols=[0, 1], header=None, engine='xlrd')

                # Rename columns
                df.columns = ['Energy', 'Counts']

                # Remove rows where either 'Energy' or 'Counts' is empty
                df.dropna(subset=['Energy', 'Counts'], inplace=True)
                positions = find_integer_location(df_date, 'acqstart.time')
                unix_timestamp = df_date.iloc[positions[0], positions[1]+1]

                # Convert the UNIX timestamp to a human-readable date
                readable_date = datetime.datetime.utcfromtimestamp(unix_timestamp).strftime("%Y-%b-%d %H:%M:%S")
                self.date = readable_date
                # Set a custom index starting from 1 to 2**14
                # Ensure there are enough rows to accommodate this range
                max_index = 2**14
                if len(df) > max_index:
                    df = df.iloc[:max_index]
                df.index = range(1, len(df) + 1)
                self.energy_level = df
        except Exception as e:
            print(f"Error in load_spectra of file: {self.files[0]}")
            print(e)
            raise ValueError("Error in load_spectra")

    def raw_data_vector(self):
        vector = np.concatenate((self.energy_level['Energy'].values[:2**14], self.energy_level['Counts'].values[:2**14]))
        self.raw_vector_tensor = torch.tensor(vector, dtype=torch.float32)

    def load_peaks(self, p=False):
        """
        Load the peaks from the files.
        """
        try:
            file_path = os.path.join(_00_args.DATA_FOLDER, "peaklist", self.files[1])
            if p:
                print(f"loading peaks from file: {file_path}")

            with open(file_path, 'r') as file:
                lines = file.readlines()
                
            header = 'No.'
            # Find the line index of the header
            header_line_index = None
            for idx, line in enumerate(lines):
                if header in line:
                    header_line_index = idx
                    break
            
            if header_line_index is None:
                raise ValueError(f'Header "{header}" not found in the CSV file {file_path}.')
            
            # Skip general information and read the table
            table_lines = lines[header_line_index:]

            cleaned_lines = []
            for line in table_lines:
                parts = line.strip().split()
                if len(parts) == 10:
                    parts = parts[-9:]  # keep the last 9 entries
                cleaned_lines.append(" ".join(parts))

            # Reconstruct the cleaned data as a single string.
            cleaned_table_data = "\n".join(cleaned_lines)

            # Join the table lines and read them with pandas using whitespace as delimiter
            table_data = ''.join(cleaned_table_data)
            self.peaks = pd.read_csv(io.StringIO(table_data), sep=r'\s+')
            self.peaks['No.'] = self.peaks['No.'].apply(
                lambda x: int(re.search(r'\d+', str(x)).group()) if re.search(r'\d+', str(x)) else np.nan
            )
            self.peaks.set_index('No.', inplace=True)
        except Exception as e:
            print(f"Error in load_peaks of file: {self.files[1]}")
            print(e)
            raise ValueError("Error in load_peaks")

    def load_composition(self, p=False):
        """
        Load the composition from the files.
        """
        try:
            file = os.path.join(_00_args.DATA_FOLDER, "composition", self.files[2])
            if p:
                print(f"loading composition from file: {file}")
            try:
                xldr_flag = True
                df = pd.read_excel(file, sheet_name="result", header=None, engine='xlrd')
            except XLRDError:
                xldr_flag = False
                df = pd.read_excel(file, sheet_name="result", header=None, engine='openpyxl')

            #sub programms to find the corresponding rows
            def find_start_row(df):
                # We want to find rows where three consecutive columns match "Z", "El", "M".
                for row_i in range(df.shape[0]):
                    # We'll go up to len(columns) - 2, so we can check col, col+1, col+2
                    for col_i in range(df.shape[1] - 2):
                        val1 = df.iat[row_i, col_i]
                        val2 = df.iat[row_i, col_i + 1]
                        val3 = df.iat[row_i, col_i + 2]
                        # Compare them to "Z", "El", and "M"
                        if val1 == "Z" and val2 == "El" and val3 == "M":
                            return row_i
            
            def find_end_row(df, pattern = "Quantification limit for"):
                found_mask = df.apply(lambda col: col.map(lambda x: pattern in str(x) if x else False))
        
                # Get row/column indices where the pattern is found
                rows, cols = found_mask.to_numpy().nonzero()
                return rows[0]-3
            
            start_row = find_start_row(df)
            try:
                end_row = find_end_row(df)
            except IndexError:
                end_row = find_end_row(df, pattern ="Quantification limit, %")
            try:
                data = pd.read_excel(file, sheet_name="result", skiprows=range(0, start_row), nrows=(end_row - start_row + 1), engine='xlrd')
            except XLRDError:
                data = pd.read_excel(file, sheet_name="result", skiprows=range(0, start_row), nrows=(end_row - start_row + 1), engine='openpyxl')

            data.dropna(subset=['Z'], inplace=True)
            #spectrum file: print(df.iloc[0,3])
            if xldr_flag:
                if isinstance(df.iloc[0, 3], float):
                    self.name = df.iloc[0, 4]
                    self.flux = df.iloc[1, 8]
                    self.live_time = df.iloc[1, 4]
                else:
                    self.name = df.iloc[0, 3][0:6]
                    self.flux = df.iloc[1, 7]
                    self.live_time = df.iloc[1, 3]
            else:
                self.name = df.iloc[0, 0]
                self.flux = df.iloc[1, 7]
                self.live_time = df.iloc[1, 3]


            indexes_to_drop = data.index[(data.eq(0) | data.isna()).all(axis=1)]
            # Drop the identified indexes
            data.drop(indexes_to_drop, inplace=True)
            data['Z'] = data['Z'].astype(int)
            data.set_index('Z', inplace=True)
            data = data.drop_duplicates(subset=data.columns, keep='first')
            if 'c%\nel/el' in data.columns:
                # Rename the column
                data.rename(columns={'c%\nel/el': 'w%\nel/el'}, inplace=True)
            if 'c%\nel/ox' in data.columns:
                # Rename the column
                data.rename(columns={'c%\nel/ox': 'w%\nel/ox'}, inplace=True)
            
            # Identify indexes where all values are NaN or 0
            if self.composition is None:
                self.composition = pd.DataFrame(data=0, columns=self.columns, index=self.index, dtype=float)    
            for index, row in data.iterrows():
                # Iterate through columns
                for col in data.columns:
                    # Check if the index and column combination exists in df2
                    if index in self.composition.index and col in self.composition.columns:
                        # Update the value in df1 with the corresponding value from df2
                        value = data.at[index, col]
                        if isinstance(value, (pd.Series, list)):
                            # If it's a Series, use .sum(), if it's a list, use Python's built-in sum.
                            value = value.sum() if isinstance(value, pd.Series) else sum(value)
                        self.composition.at[index, col] = value

            self.weight = float(data['m\nnet'].sum())
            self.composition.fillna(0, inplace=True)
            self.composition = self.composition.astype(float)
        except AssertionError as e:
            print(f"Error in load_composition of file: {self.files[2]}")
            print(e)
            raise AssertionError("Error in load_composition, with AssertionError ")
        except FileNotFoundError as e:
            print(f"Error in load_composition of file: {self.files[2]}")
            print(e)
            raise FileNotFoundError("Error in load_composition, with FileNotFoundError")
        except Exception as e:
            print(f"Error in load_composition of file: {self.files[2]}")
            print(e)
            raise ValueError("Error in load_composition")

    def load_files(self, p=False):
        """
        Load the files of the spectrum.
        """
        if self.files is None:
            raise ValueError("Error: No files to load.")
        try:
            if self.files[0] is not None:
                self.load_spectra(p=p)
            if self.files[1] is not None:
                self.load_peaks(p=p)
            if self.files[2] is not None:
                self.load_composition(p=p)
        except FileNotFoundError as e:
            print(f"Error in load_files of file: {self.files}")
            print(e)
            raise FileNotFoundError("Error in load_files")

    def energy_rebinning(self, p=False):
        """
        Rebinning of the energycounts to a normalized bin width of "width" (0.7 Default).
        Instead of overwriting, keep the original columns as 'Energy_original' and 'Counts_original'.
        """
        # Rename existing columns if not already done
        if 'Energy_original' not in self.energy_level.columns and 'Counts_original' not in self.energy_level.columns:
            self.energy_level.rename(columns={'Energy': 'Energy_original', 'Counts': 'Counts_original'}, inplace=True)

        energy_values = [self.width * i for i in range(0, _00_args.MAX_ENERGY_LEVELS)]  # Adjust the range as needed
        counts_values = [0.0] * len(energy_values)
        df_new = pd.DataFrame({
            'Energy': energy_values,
            'Counts': counts_values
        })

        df = self.energy_level
        i = 0
        for j in df.index[:-1]:
            x_j = df.loc[j]['Energy_original']
            x_j1 = df.loc[j+1]['Energy_original']
            z_i = df_new.loc[i]['Energy']
            z_i1 = df_new.loc[i+1]['Energy']
            if x_j > 0.7*2**14:
                break
            flag = True
            while z_i < x_j1 or flag:
                flag = False
                if x_j >= z_i1:
                    i += 1
                    if p:
                        print("No Intersection: z_i1 is to small")
                elif x_j <= z_i < x_j1 <= z_i1:
                    df_new.loc[i, 'Counts'] += df.loc[j]['Counts_original'] * (x_j1 - z_i) / (x_j1 - x_j)
                    if p:
                        print("Partial Intersection: x_j to z_i1")
                        print("x_j: ", x_j, "z_i1: ", z_i1)
                    break
                elif z_i <= x_j < z_i1 <= x_j1:
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter("always", category=FutureWarning)
                        df_new.loc[i, 'Counts'] += df.loc[j]['Counts_original'] * (z_i1 - x_j) / (x_j1 - x_j)
                        i += 1
                        if p:
                            print("Partial Intersection: z_i to x_j1")
                            print("z_i: ", z_i, "x_j1: ", x_j1)
                        if len(w) > 0:
                            print(w)
                            print("x_j1 - x_j: ", x_j1 - x_j)
                            print("z_i1 - x_j: ", z_i1 - x_j)
                            print("df.loc[j]['Counts_original']: ", df.loc[j]['Counts_original'])
                elif z_i <= x_j <= x_j1 <= z_i1:
                    df_new.loc[i, 'Counts'] += df.loc[j]['Counts_original']
                    if p:
                        print("x interval fully contained within z interval")
                        print("x_j: ", x_j, "x_j1: ", x_j1, "z_i: ", z_i, "z_i1: ", z_i1)
                elif x_j <= z_i <= z_i1 <= x_j1:
                    df_new.loc[i, 'Counts'] += df.loc[j]['Counts_original'] * (z_i1 - z_i) / (x_j1 - x_j)
                    i += 1
                    if p:
                        print("z interval fully contained within x interval")
                        print("x_j: ", x_j, "x_j1: ", x_j1, "z_i: ", z_i, "z_i1: ", z_i1)
                elif x_j == z_i and x_j1 == z_i1:
                    df_new.loc[i, 'Counts'] += df.loc[j]['Counts_original'] * (z_i1 - z_i) / (x_j1 - x_j)
                    i += 1
                    if p:
                        print("Exact Overlap")
                        print("x_j: ", x_j, "x_j1: ", x_j1, "z_i: ", z_i, "z_i1: ", z_i1)
                elif x_j1 < 0:
                    df_new.loc[0, 'Counts'] += df.loc[j]['Counts_original']
                    if p:
                        print("x is below 0")
                        print("x_j: ", x_j, "x_j1: ", x_j1, "z_i: ", z_i, "z_i1: ", z_i1)
                else:
                    print("Unexpected Case")
                    print("x_j: ", x_j, "x_j1: ", x_j1, "z_i: ", z_i, "z_i1: ", z_i1, sep="\n")
                z_i = df_new.loc[i]['Energy']
                z_i1 = df_new.loc[i+1]['Energy']
            if z_i > x_j1:
                if x_j1 < 0:
                    df_new.loc[0, 'Counts'] += df.loc[j]['Counts_original']
                    if p:
                        print("x is below 0")
                        print("x_j: ", x_j, "x_j1: ", x_j1, "z_i: ", z_i, "z_i1: ", z_i1)
                elif x_j1 > 0:
                    print("No Intersection: z_i is to big \n The loop is finished or something went wrong!")
                    break
        if len(df_new) > _00_args.MAX_ENERGY_LEVELS-1:
            df_new = df_new.iloc[:_00_args.MAX_ENERGY_LEVELS]
        # Merge new columns into the original DataFrame
        self.energy_level = pd.concat([self.energy_level.reset_index(drop=True), df_new.reset_index(drop=True)], axis=1)

    def normalize_counts(self):
        """
        Normalize the counts of the spectrum.
        """
        if 'Efficiency' not in self.energy_level.columns:
            if self.spectrum_type == "real":
                self.calc_efficiency()
            else:
                self.energy_level['Efficiency'] = np.ones(len(self.energy_level))
            

        normalization_factor = self.live_time * self.flux * self.weight * self.energy_level['Efficiency']
        self.energy_level['Normalized Counts'] = np.where(
                normalization_factor != 0,
                np.clip(self.energy_level['Counts'] / normalization_factor, 0, 10**10),
                0
            )
        if "Background" in self.energy_level.columns:
            self.energy_level['Normalized Background'] = np.where(
                normalization_factor != 0,
                np.clip(self.energy_level['Background'] / normalization_factor, 0, 10**10),
                0
            )
            self.energy_level['Normalized Max_counts'] = np.where(
                normalization_factor != 0,
                np.clip(self.energy_level['Max_counts'] / normalization_factor, 0, 10**10),
                0
            )
            self.energy_level['Normalized Min_counts'] = np.where(
                normalization_factor != 0,
                np.clip(self.energy_level['Min_counts'] / normalization_factor, 0, 10**10),
                0
            )

    def approx_background(self, safty_factor=0.9):
        """ATTENTION: Background calculation is very basic."""
        def moving_min_filter(data, window_size):
            if window_size % 2 == 0:
                raise ValueError("Window size must be odd")
            
            half_window = window_size // 2
            filtered_data = np.empty(len(data))
            
            for i in range(len(data)):
                start_index = max(i - half_window, 0)
                end_index = min(i + half_window + 1, len(data))
                filtered_data[i] = np.min(data[start_index:end_index])
            
            return filtered_data
        
        def smooth_function(values, window_size, base=10):
            """
            Smooths a function by taking the natural log, applying a moving average filter,
            and then exponentiating. Handles zero values by adding 1 before the log and
            subtracting 1 after exponentiating.

            Args:
                values (array-like): The input function values to smooth.
                window_size (int): The size of the moving average window (must be odd).

            Returns:
                np.ndarray: The smoothed function values.
            """
            values = np.array(values, dtype=np.float64)

            # Ensure window_size is odd
            if window_size % 2 == 0:
                raise ValueError("window_size must be odd.")

            # Handle zero values by adding 1
            values_plus_one = values + 1

            # Check for negative values
            if np.any(values_plus_one <= 0):
                raise ValueError("All values plus one must be positive to compute the logarithm.")

            # Take the natural log
            log_values = np.log(values_plus_one) / np.log(base)

            # Apply moving average filter over the log values
            # Pad the array to handle boundaries
            pad_size = window_size // 2
            padded_log_values = np.pad(log_values, pad_width=pad_size, mode='edge')

            padded_log_values = moving_min_filter(padded_log_values, window_size)
            
            # Compute the moving average
            kernel = np.ones(window_size) / window_size
            smoothed_log_values = np.convolve(padded_log_values, kernel, mode='valid')
            # Exponentiate and subtract 1 to reverse the transformation
            smoothed_values_plus_one = np.power(base, smoothed_log_values)
            smoothed_values = np.clip(smoothed_values_plus_one - 1, 0, None)

            return smoothed_values
        background = smooth_function(self.energy_level['Counts'], 201)
        self.energy_level['Max_counts'] = np.clip(self.energy_level['Counts'] + safty_factor * np.sqrt(np.clip(self.energy_level['Counts'] - background, 1, None)), 0, None)
        self.energy_level['Min_counts'] = np.clip(self.energy_level['Counts'] - safty_factor * np.sqrt(np.clip(self.energy_level['Counts'] - background, 1, None)), 0, None)
        self.energy_level['Difference'] = self.energy_level['Max_counts'] - self.energy_level['Min_counts']
        self.energy_level['Counts diff'] = self.energy_level['Counts'] - background
        self.energy_level['Background'] = background

    def to_tensor(self, scenario="sc", coarseness=2, c_energy_level=None):
        """
        Convert the DataFrames to tensors for a given scenario.
        Returns (x, y) tensors.
        """
        # Use provided c_energy_level or default
        c_energy_level = c_energy_level if c_energy_level is not None else self.c_energy_level

        # --- Scenario: Standard regression/classification ---
        if scenario == "sc":
            # Always use "Normalized Counts"
            if self.energy_level is not None:
                if "Normalized Counts" not in self.energy_level.columns:
                    self.normalize_counts()
                arr = self.energy_level["Normalized Counts"].values[:self.max_tensor_channels]
                x = torch.from_numpy(arr).float().unsqueeze(0)  
            else:
                print("energy_level is None")
                x = torch.zeros((1, self.max_tensor_channels), dtype=torch.float32)
            aivailable_elements = LOADED_NORMALZED_SPECTRA["AVAILABLE_ELEMENTS_LOC"]
            if self.composition is not None:
                important_elements = self.composition.loc[aivailable_elements]
                y = torch.tensor(important_elements[self.c_composition].to_numpy(), dtype=torch.float32).permute(1, 0)
            else:
                y = torch.zeros((len(self.c_composition), len(aivailable_elements)), dtype=torch.float32)
            self.energy_level_tensor = x
            self.composition_tensor = y
            return x, y

        # --- Scenario: Single channel regression ---
        if scenario == "s":
            if self.energy_level is not None:
                if 'Normalized Counts' in c_energy_level and 'Normalized Counts' not in self.energy_level.columns:
                    self.normalize_counts()
                x = torch.tensor(
                    self.energy_level[c_energy_level].to_numpy()[:self.max_tensor_channels, 0],
                    dtype=torch.float32
                ).unsqueeze(0)  # shape: [1, bins]
                y = x.clone()
            else:
                x = y = torch.zeros((1, self.max_tensor_channels), dtype=torch.float32)
            return x, y

        # --- Scenario: Single channel vs reconstruction regression ---
        if scenario == "sr":
            if self.energy_level is not None:
                if 'Normalized Counts' in c_energy_level and 'Normalized Counts' not in self.energy_level.columns:
                    self.normalize_counts()
                if 'Reconstruction Counts' not in self.energy_level.columns:
                    self.reconstruct_spectra()
                x = torch.tensor(
                    self.energy_level[c_energy_level].to_numpy()[:self.max_tensor_channels, 0],
                    dtype=torch.float32
                ).unsqueeze(0)
                y = torch.tensor(
                    self.energy_level['Reconstruction Counts'].to_numpy()[:self.max_tensor_channels],
                    dtype=torch.float32
                ).unsqueeze(0)
            else:
                x = y = torch.zeros((1, self.max_tensor_channels), dtype=torch.float32)
            return x, y

        # --- Scenario: GADF (2D image) regression ---
        if scenario == "gadf":
            self.compute_gadf(coarseness=coarseness, frame=range(self.max_tensor_channels))
            x = torch.tensor(self.gadf, dtype=torch.float32).unsqueeze(0)  # [1, N, N]
            aivailable_elements = LOADED_NORMALZED_SPECTRA["AVAILABLE_ELEMENTS_LOC"]
            if self.composition is not None:
                important_elements = self.composition.loc[aivailable_elements]
                y = torch.tensor(important_elements[self.c_composition].to_numpy(), dtype=torch.float32).permute(1, 0)
            else:
                y = torch.zeros((len(self.c_composition), len(aivailable_elements)), dtype=torch.float32)
            return x, y

        # --- Scenario: 1D classification (real/simulated/generated) ---
        if scenario == "classification_1d":
            if self.energy_level is not None:
                if 'Normalized Counts' in c_energy_level and 'Normalized Counts' not in self.energy_level.columns:
                    self.normalize_counts()
                x = torch.tensor(
                    self.energy_level[c_energy_level].to_numpy()[120:12000, 0],
                    dtype=torch.float32
                ).unsqueeze(0)  # [1, bins]
            else:
                x = torch.zeros((1, 12000-120), dtype=torch.float32)
            # One-hot encoding for type
            if self.spectrum_type == "real":
                y = torch.tensor([1, 0, 0], dtype=torch.float32)
            elif self.spectrum_type == "simulated":
                y = torch.tensor([0, 1, 0], dtype=torch.float32)
            elif self.spectrum_type == "generated":
                y = torch.tensor([0, 0, 1], dtype=torch.float32)
            else:
                y = torch.zeros(3, dtype=torch.float32)
            return x, y

        # --- Scenario: 2D classification (real/simulated/generated) ---
        if scenario == "classification_2d":
            self.compute_gadf(coarseness=coarseness, frame=range(120, 12000))
            x = torch.tensor(self.gadf, dtype=torch.float32).unsqueeze(0)  # [1, N, N]
            if self.spectrum_type == "real":
                y = torch.tensor([1, 0, 0], dtype=torch.float32)
            elif self.spectrum_type == "simulated":
                y = torch.tensor([0, 1, 0], dtype=torch.float32)
            elif self.spectrum_type == "generated":
                y = torch.tensor([0, 0, 1], dtype=torch.float32)
            else:
                y = torch.zeros(3, dtype=torch.float32)
            return x, y

        # --- Scenario: AiNT (binary classification) ---
        if scenario == "AiNT":
            if self.name == "W4":
                y = torch.tensor([1], dtype=torch.float32)
            else:
                y = torch.tensor([0], dtype=torch.float32)
            x = self.data_tensor if hasattr(self, 'data_tensor') else torch.zeros(1)
            return x, y

        # --- Scenario: Unprocessed/raw vector ---
        if scenario == "unprocessed":
            self.raw_data_vector()
            x = self.raw_vector_tensor
            aivailable_elements = LOADED_NORMALZED_SPECTRA["AVAILABLE_ELEMENTS_LOC"]
            if self.composition is not None:
                important_elements = self.composition.loc[aivailable_elements]
                y = torch.tensor(important_elements[self.c_composition].to_numpy(), dtype=torch.float32).permute(1, 0)
            else:
                y = torch.zeros((len(self.c_composition), len(aivailable_elements)), dtype=torch.float32)
            return x, y

        raise ValueError(f"Unknown scenario: {scenario}")
    
    def get_sheet_name(self):
        """
        Function to get the corresponding sheet name for a given date.
        
        Args:
        date_str (str): Date in the format 'YYYY.MM.DD'
        
        Returns:
        str: Corresponding sheet name
        """
        xls = pd.ExcelFile(self.eff_file)
        metadata_df = pd.read_excel(xls, sheet_name='Replace')

        # Convert date columns to datetime
        metadata_df['from'] = pd.to_datetime(metadata_df['from'], format='%Y.%m.%d')
        metadata_df['to'] = pd.to_datetime(metadata_df['to'], format='%Y.%m.%d')
        parsed_date = datetime.datetime.strptime(self.date, "%Y-%b-%d %H:%M:%S")
        date = parsed_date.strftime("%Y.%m.%d")
        #date = pd.to_datetime(self.date, format='%Y.%m.%d')
        
        for idx, row in metadata_df.iterrows():
            if row['from'] <= parsed_date <= row['to']:
                self.eff_sheet = row['eff']
        
    def calc_efficiency(self):
        """
        Calculate the efficiency of the spectrum.
        """
        try:
            if self.eff_sheet is None:
                self.get_sheet_name()
            df = pd.read_excel(self.eff_file, sheet_name=self.eff_sheet)
        
            # Initialize dictionaries to store extracted information
            polynomial = {'Degree': [], 'Coefficient': [], 'Sigma': []}
            ortho_poly = {'Degree': [], 'Norm.fact.': [], 'a': [], 'b': []}
            linear_transform = {}
            variance_covariance_matrix = []
            
            # Parse through the dataframe to find the relevant sections
            section = None
            for index, row in df.iterrows():
                
                if 'POLYNOMIAL OF' in str(row.iloc[0]):
                    section = 'polynomial'
                    continue
                if 'CHSQ:=' in str(row.iloc[0]):
                    section = 'chsq'
                    chsq = row.iloc[1]
                    continue
                if 'PARAMETERS OF THE ORTHO-NORMAL POLYNOMIALS' in str(row.iloc[0]):
                    section = 'ortho_poly'
                    continue
                if 'LINEAR TRANSFORMATION OF THE X AXIS' in str(row.iloc[0]):
                    section = 'linear_transform'
                    continue
                if 'VARIANCE-COVARIANCE MATRIX' in str(row.iloc[0]):
                    section = 'variance_covariance_matrix'
                    continue
                
                #check if the row is empty, the covariance matrix is not empty and we are in the covariance section, if all is true break the loop
                if pd.isna(row.iloc[0]) and len(variance_covariance_matrix) > 0 and section == 'variance_covariance_matrix':
                    break
                
                
                # Extract data based on section
                if section == 'polynomial' and pd.notna(row.iloc[0]):
                    polynomial['Degree'].append(row.iloc[0])
                    polynomial['Coefficient'].append(row.iloc[1])
                    polynomial['Sigma'].append(row.iloc[2])
                elif section == 'ortho_poly' and pd.notna(row.iloc[0]):
                    ortho_poly['Degree'].append(row.iloc[0])
                    ortho_poly['Norm.fact.'].append(row.iloc[1])
                    ortho_poly['a'].append(row.iloc[2])
                    ortho_poly['b'].append(row.iloc[3])
                elif section == 'linear_transform' and pd.notna(row.iloc[0]):
                        if 'c0=' in str(row.iloc[0]):
                            linear_transform['c0'] = float(row.iloc[1])
                        elif 'c1=' in str(row.iloc[0]):
                            linear_transform['c1'] = float(row.iloc[1])
                elif section == 'variance_covariance_matrix' and pd.notna(row.iloc[0]):
                    variance_covariance_matrix.append(row.tolist())
        except:
            print(self.files)
            print(self.eff_sheet)
            print(self.date)
            raise ValueError("Error in calc_efficiency. In reading the information of the efficiency curve from excel sheet.")
        
        try:
            #print(polynomial.index)
            polynomial = pd.DataFrame(data=polynomial).drop(index=0)
            ortho_poly = pd.DataFrame(data=ortho_poly).drop(index=0)
            # Define the orthonormal polynomials T[i]
            def T_polynomials(X, a, b):
                T = [1, X - a[0]]
                for i in range(2, len(polynomial['Coefficient'])):
                    T.append((X - a[i-1]) * T[i-1] - b[i-2] * T[i-2])
                return T
            
            # Calculate the parameter X from energy
            def calculate_X(E, c_0, c_1):
                if E == 0:
                    return c_0 + c_1 * np.log(self.width)
                return c_0 + c_1 * np.log(E)
            
            # Calculate efficiency for each energy
            efficiencies = []
        except Exception as e:
            print(self.files)
            print(self.eff_sheet)
            print(self.date)
            print(e)

            raise ValueError("Error in calc_efficiency. In calculating the efficiency curve.")
        for E in self.energy_level['Energy']:
            X = calculate_X(E, linear_transform['c0'], linear_transform['c1'])
            T = T_polynomials(X, ortho_poly['a'][1:].values, ortho_poly['b'][2:].values)
            efficiency = np.exp(sum(polynomial['Coefficient'][i+1] * ortho_poly['Norm.fact.'][i+1] * T[i] for i in range(len(polynomial['Coefficient']))))
            efficiencies.append(efficiency)
        
        self.energy_level['Efficiency'] = efficiencies

    def plot_spectra(self, log=True, save=True, x='Energy', y: Union[str, list]='Normalized Counts', title='Normalized Counts over Energy', linewidth=0.5, ylim=[1e-20, None], xlim=[None, None]):
        """
        Plot the spectra.
        """
        self.energy_level.plot(x=x, y=y, title='Normalized Counts over Energy', linewidth=linewidth)
            
        if log:
            plt.yscale('log')
        plt.title(title)
        plt.xlabel('Energy')
        plt.ylabel('Counts')
        plt.ylim(*ylim)
        plt.xlim(*xlim)
        if save:
            path = os.path.join(_00_args.PLOT_PATH, self.name + '_plot.svg')
            plt.savefig(path, format='svg')
        plt.show()

    def calc_uncertainty(self):
        """
        Calculate the uncertainty range of the spectrum.
        """
        self.composition['Uncertainty (min)'] = np.maximum(self.composition['w%\nel/el'] * (1 - self.composition['unc\n%.4'] / 100), np.zeros(len(self.composition['w%\nel/el'])))
        self.composition['Uncertainty (max)'] = np.minimum(self.composition['w%\nel/el'] * (1 + self.composition['unc\n%.4'] / 100), 100* np.ones(len(self.composition['w%\nel/el'])))
        if sum(self.composition['Uncertainty (min)']) > 100 or sum(self.composition['Uncertainty (max)']) < 100:
            print(self.composition)
            if self.files is not None:
                print(self.files[0])
            raise ValueError(f"Error: The sum of the first column is not 100%; \n Uncertainty (max): {sum(self.composition['Uncertainty (max)'])} \n Uncertainty (min): {sum(self.composition['Uncertainty (min)'])} \nFunction: normalizsation_composition")
    
    def calc_sigma(self):
        try:
            sigma = _00_args.get_sigma()
        except:
            sigma = np.zeros(len(self.composition['w%\nel/el']))
            print("Error: No minimum sigma given. Using 0 as minimum sigma.")
        self.composition['sigma'] = np.maximum((self.composition['Uncertainty (max)'] - self.composition['Uncertainty (min)'])/2, sigma)

    def reconstruct_spectra(self):
        """Reconstract the spectra from the composition, as linear combination of the normalized elemental spectra."""
        reconstruction_counts = np.zeros(len(self.energy_level))
        #print("length of the energy level: ", len(self.energy_level))
        available_elements = LOADED_NORMALZED_SPECTRA["AVAILABLE_ELEMENTS_LOC"]
        for ele in available_elements:
            reconstruction_counts += self.composition['w%\nel/el'][ele] * LOADED_NORMALZED_SPECTRA["NORMALIZED_SPECTRA"].iloc[:, ele]
        self.energy_level['Reconstruction Counts'] = reconstruction_counts

    def augment_spectrum(self):
        """
        Augment the spectrum in the magnitute of the square root of the peak. 
        """
        augmented_spectrum = copy.deepcopy(self)
        augmented_spectrum.energy_level['Counts'] = self.energy_level['Min_counts'] + np.random.rand(len(self.energy_level['Counts'])) * (self.energy_level['Max_counts'] - self.energy_level['Min_counts'])
        augmented_spectrum.normalize_counts()
        augmented_spectrum.name = self.name + '_augmented'
        return augmented_spectrum

    def normalization_distribution(self):
        """
        Calculate the distribution of the normalization.
        """
        self.total_normalized_counts = sum(self.energy_level['Normalized Counts'])   
        self.energy_level['Normalized Relative Counts'] = self.energy_level['Normalized Counts'] / self.total_normalized_counts 

    def compute_gadf(self, coarseness=2, frame=range(2**14)):
        """
        Compute the Gramian Angular Difference Field (GADF) for a 1D time series.
        Returns a matrix of shape (N, N) with values in [0,1].
        """
        spectra = self.energy_level['Counts'][frame].to_numpy()
        time_series = spectra.reshape(-1,coarseness).sum(axis=1)
        ts = time_series.astype(np.float32)
        # Min-max scale to [-1,1]
        ts_min, ts_max = ts.min(), ts.max()
        if ts_max - ts_min > 1e-6:
            scaled = (ts - ts_min) / (ts_max - ts_min)
            scaled = scaled * 2 - 1
        else:
            scaled = np.zeros_like(ts)
        # Polar angles
        phi = np.arccos(scaled)
        # GADF matrix
        gadf = np.sin(phi.reshape(-1,1) - phi.reshape(1,-1))
        # Scale to [0,1]
        self.gadf = (gadf + 1) / 2.0
    
    def plot_gadf(self, save=True, coarseness= 2, frame=range(2**14)):
        """
        Plot the GADF.
        """
        self.compute_gadf(coarseness=coarseness, frame=frame)
        spectra = self.energy_level['Counts'][frame].to_numpy()
        time_series = spectra.reshape(-1,coarseness).sum(axis=1)
        # Example data generation (replace these with your actual data)
        matrix_values = self.gadf  # Your matrix of values
        top_spectrum = time_series       # Your top spectra
        side_spectrum = time_series      # Your side spectra

        # Create figure with precise GridSpec layout
        fig = plt.figure(figsize=(10, 9))
        gs = gridspec.GridSpec(2, 3, width_ratios=[1, 4, 0.2], height_ratios=[1, 4],
                            wspace=0.05, hspace=0.05)

        # Top spectrum (horizontal alignment)
        ax_top = plt.subplot(gs[0, 1])
        ax_top.plot(np.arange(len(top_spectrum)), top_spectrum, color='blue')
        ax_top.set_xlim(-0.5, matrix_values.shape[1] - 0.5)
        ax_top.set_xticks([])
        ax_top.spines['top'].set_visible(True)
        ax_top.spines['right'].set_visible(True)
        ax_top.spines['left'].set_visible(True)
        ax_top.spines['bottom'].set_visible(True)

        # Side spectrum (vertical alignment)
        ax_side = plt.subplot(gs[1, 0])
        ax_side.plot(side_spectrum, np.arange(len(side_spectrum)), color='blue')
        ax_side.set_ylim(matrix_values.shape[0] - 0.5, -0.5)
        ax_side.invert_xaxis()
        ax_side.set_yticks([])
        ax_side.set_xscale('log')
        ax_side.spines['top'].set_visible(True)
        ax_side.spines['right'].set_visible(True)
        ax_side.spines['left'].set_visible(True)
        ax_side.spines['bottom'].set_visible(True)

        # Central heatmap with precise alignment
        ax_matrix = plt.subplot(gs[1, 1])
        im = ax_matrix.imshow(matrix_values, cmap='jet', aspect='auto',
                            extent=[-0.5, matrix_values.shape[1] - 0.5,
                                    matrix_values.shape[0] - 0.5, -0.5])
        ax_matrix.spines['top'].set_visible(True)
        ax_matrix.spines['right'].set_visible(True)
        ax_matrix.spines['left'].set_visible(True)
        ax_matrix.spines['bottom'].set_visible(True)
        ax_matrix.set_xticks([])
        ax_matrix.set_yticks([])

        # Separate Colorbar subplot
        ax_colorbar = plt.subplot(gs[1, 2])
        cbar = plt.colorbar(im, cax=ax_colorbar)
        cbar.ax.tick_params(labelsize=8)

        # Hide unused subplot (top-left corner)
        ax_empty = plt.subplot(gs[0, 0])
        ax_empty.axis('off')

        # Hide unused subplot (top-right corner)
        ax_empty_top_right = plt.subplot(gs[0, 2])
        ax_empty_top_right.axis('off')

        plt.show()
        plt.savefig(f'GADF_spectra_{coarseness}.png', dpi=300, bbox_inches='tight')