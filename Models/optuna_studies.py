
import sys
import os
# Add the parent directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import optuna
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping
from _04_dataloader_class import SpectraDataLoader, load_spectra_data
from autoencoder_nn import Autoencoder
from linear_regression_nn import LinearRegression
from mlp_nn import MLP
from random_forest_sklearn import RandomForestModel
from gadf_nn import CustomNet
from XG_boost import XGBoostModel
import numpy as np
import psutil
import subprocess
import gc
import torch

# Example: Load your spectra list here
# from somewhere import spectra_list

torch.set_float32_matmul_precision("medium")
def set_seed(seed):
    """Set the random seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    # If using CUDA, set the seed for all GPUs
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Seed set to {seed}")

def dataloader_to_numpy(loader):
    X, y = [], []
    for xb, yb in loader:
        X.append(xb.view(xb.size(0), -1).cpu().numpy())
        y.append(yb.view(yb.size(0), -1).cpu().numpy())
    X = np.concatenate(X, axis=0)
    y = np.concatenate(y, axis=0)
    return X, y

def unified_objective(trial, model_type, dataloader, X_train, X_val, y_train, y_val, max_epochs):
    if model_type == "mlp":
        lr = trial.suggest_loguniform('mlp_lr', 1e-5, 1e-2)
        hidden_dim = trial.suggest_int('mlp_hidden_dim', 128, 1024)
        model = MLP(lr=lr, layer_sizes=[hidden_dim]*5, input_channels=2**14, input_dim=1)
        # Use the base class setup
        model.setup_trainer_and_data(data_loader=dataloader, max_epochs=max_epochs)
        model.start_training()
        return model.trainer.callback_metrics["val_loss"].item()
    elif model_type == "rf":
        n_estimators = trial.suggest_int('rf_n_estimators', 10, 200)
        max_depth = trial.suggest_int('rf_max_depth', 2, 16)
        model = RandomForestModel(n_estimators=n_estimators, max_depth=max_depth)
        model.fit(X_train, y_train)
        return model.score(X_val, y_val)
    elif model_type == "xgb":
        n_estimators = trial.suggest_int('xgb_n_estimators', 10, 200)
        max_depth = trial.suggest_int('xgb_max_depth', 2, 16)
        learning_rate = trial.suggest_float('xgb_learning_rate', 1e-3, 0.3, log=True)
        model = XGBoostModel(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, n_jobs = -1)# ,tree_method='gpu_hist', predictor='gpu_predictor')
        model.fit(X_train, y_train)
        return model.score(X_val, y_val)
    elif model_type == "gadf":
        lr = trial.suggest_loguniform('gadf_lr', 1e-5, 1e-2)
        crop_start = trial.suggest_int('gadf_crop_start', 0, 512, step=64)
        crop_end = trial.suggest_int('gadf_crop_end', 0, 4096, step=256)
        rebin_factor = trial.suggest_categorical('gadf_rebin_factor', [1, 2, 4, 8, 16])
        fc_dim1 = trial.suggest_int('gadf_fc_dim1', 64, 512, step=64)
        fc_dim2 = trial.suggest_int('gadf_fc_dim2', 32, 256, step=32)
        model = CustomNet(
            crop_start=crop_start,
            crop_end=crop_end,
            rebin_factor=rebin_factor,
            fc_dims=[fc_dim1, fc_dim2],
            lr=lr,

        )
        model.setup_trainer_and_data(data_loader=dataloader, max_epochs=max_epochs)
        model.start_training()
        return model.trainer.callback_metrics["val_loss"].item()
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

def get_gpu_usage():
    try:
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            encoding="utf-8"
        )
        usage = result.strip().split('\n')[0].split(',')
        gpu_util = usage[0].strip()
        mem_used = usage[1].strip()
        mem_total = usage[2].strip()
        return f"GPU: {gpu_util}% | VRAM: {mem_used}/{mem_total} MB"
    except Exception:
        return "GPU: N/A"

def status_print(msg):
    cpu = psutil.cpu_percent(interval=0.1)
    ram = psutil.virtual_memory()
    gpu = get_gpu_usage()
    print(f"{msg} | CPU: {cpu}% | RAM: {ram.percent}% ({ram.used // (1024**2)}MB/{ram.total // (1024**2)}MB) | {gpu}")

if __name__ == "__main__":
    set_seed(42)  # Set a random seed for reproducibility
    status_print("Starting Optuna studies...")
    n_trials = 10  # Number of trials
    max_epochs = 200  # Number of epochs

    # ===== Part 1: Dataloader-based methods (mlp, gadf) =====
    status_print("Loading data loaders for Dataloader-based models...")
    dataloader =  load_spectra_data(scenario="sc", data_kind='real')

    study_dl = optuna.create_study(direction="minimize", study_name="dataloader_models_sc", storage="sqlite:///dataloader_models.db", load_if_exists=True)

    for model_type in ["mlp", "gadf"]:
        print(f"Starting study for {model_type} (dataloader-based)...")
        study_dl.optimize(
            lambda trial: unified_objective(trial, model_type, dataloader, None, None, None, None, max_epochs),
            n_trials=n_trials
        )
        study_dl.trials_dataframe().to_csv(f"study_{model_type}.csv", index=False)
        print(f"Best {model_type} trial:", study_dl.best_trial.params)

    # Clear dataloader memory
    torch.cuda.empty_cache()
    gc.collect()
    status_print("Memory cleared after dataloader-based methods.")

    # ===== Part 2: Numpy-array-based methods (rf, xgb) =====
    status_print("Loading data for numpy-array-based models...")
    train_loader_np, val_loader_np, _ = dataloader.get_data()
    del dataloader  # Clear dataloader to free memory
    torch.cuda.empty_cache()
    gc.collect()
    status_print("Memory cleared after dataloader-based methods.")

    status_print("Converting loaders to numpy arrays...")
    X_train, y_train = dataloader_to_numpy(train_loader_np)
    X_val, y_val = dataloader_to_numpy(val_loader_np)

    study_np = optuna.create_study(direction="minimize", study_name="numpy_models", storage="sqlite:///numpy_models.db", load_if_exists=True)

    for model_type in ["xgb", "rf" ]:
        print(f"Starting study for {model_type} (numpy-based)...")
        study_np.optimize(
            lambda trial: unified_objective(trial, model_type, None, X_train, X_val, y_train, y_val, max_epochs),
            n_trials=n_trials
        )
        study_np.trials_dataframe().to_csv(f"study_{model_type}.csv", index=False)
        print(f"Best {model_type} trial:", study_np.best_trial.params)

    # Clear numpy arrays from memory
    del train_loader_np, val_loader_np, X_train, X_val, y_train, y_val
    gc.collect()
    status_print("Memory cleared after numpy-array-based methods.")


