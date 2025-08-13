import os
import torch
import matplotlib.pyplot as plt
from gadf_nn import CustomNet
from _04_dataloader_class import load_spectra_data

def plot_gadf_from_spectrum(spectrum_instance, model_kwargs=None, save_path=None):
    """
    Plots the GADF image for a given spectrum instance using CustomNet's preprocess.
    """
    if model_kwargs is None:
        model_kwargs = {}
    # Ensure Normalized Counts exist
    if "Normalized Counts" not in spectrum_instance.energy_level.columns:
        spectrum_instance.normalize_counts()
    arr = spectrum_instance.energy_level["Normalized Counts"].to_numpy()
    arr = arr[:2**14]  # Ensure correct length
    x = torch.tensor(arr, dtype=torch.float32).unsqueeze(0)  # shape: (1, L)

    # Create a CustomNet instance (no need to train)
    model = CustomNet(**model_kwargs)
    gadf = model.preprocess(x)  # shape: (1, 1, L', L')
    gadf_img = gadf.squeeze().cpu().numpy()  # shape: (L', L')

    plt.figure(figsize=(6, 6))
    plt.imshow(gadf_img, cmap='RdBu_r', origin='lower', aspect='auto')
    plt.colorbar(label="GADF Value")
    plt.title(f"GADF Image: {getattr(spectrum_instance, 'name', 'Unknown')}")
    plt.xlabel("Channel")
    plt.ylabel("Channel")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"GADF plot saved to {save_path}")
    plt.close()

# Example usage:
if __name__ == "__main__":
    # Directory to save plots
    save_dir = "gadf_plots"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Load your spectra list (adjust scenario/data_kind as needed)
    spectra_list = load_spectra_data(scenario="sc", data_kind="all").original_spectra_list

    # Plot and save the first 50 spectra
    for i, spectrum_instance in enumerate(spectra_list[:50]):
        name = getattr(spectrum_instance, 'name', f'spectrum_{i}')
        save_path = os.path.join(save_dir, f"{name}_gadf.png")
        plot_gadf_from_spectrum(spectrum_instance, save_path=save_path)