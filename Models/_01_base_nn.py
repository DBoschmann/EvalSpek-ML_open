import sys
import os

# Add the parent directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytorch_lightning as pl
import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau
from pytorch_lightning.callbacks import EarlyStopping
from _04_dataloader_class import SpectraDataLoader
from torch.utils.data import DataLoader

class BaseLightningModule(pl.LightningModule):
    def __init__(self, lr=1e-3, scheduler_step=10, scheduler_gamma=0.1):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.scheduler_step = scheduler_step
        self.scheduler_gamma = scheduler_gamma
        self.trainer = None
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None

    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=self.lr)
        scheduler = {
            'scheduler': ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.1),
            'monitor': 'val_loss',  # Monitors validation loss
            'interval': 'epoch',
            'frequency': 1
        }
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y)
        self.log("val_loss", loss)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y)
        self.log("test_loss", loss)
        return loss

    def loss_fn(self, y_hat, y):
        # y_hat: [batch, 56], y: [batch, 2, 56]
        if y.dim() == 3 and y.shape[1] == 2:
            y = y[:, 0, :]  # Use only the first channel as target
        return nn.MSELoss()(y_hat, y)

    def save_model(self, path):
        torch.save(self.state_dict(), path)

    def load_model(self, path, map_location=None):
        self.load_state_dict(torch.load(path, map_location=map_location))

    def setup_trainer_and_data(self, data_loader, max_epochs=100, callbacks=None):
        """
        Accepts a SpectraDataLoader instance and sets up the trainer and data loaders.
        """
        # Add EarlyStopping callback for 20 epochs of no improvement
        early_stop = EarlyStopping(monitor="val_loss", patience=20, mode="min", verbose=True)
        if callbacks is None:
            callbacks = [early_stop]
        else:
            callbacks.append(early_stop)
        # Assume data_loader is an instance of SpectraDataLoader
        self.train_loader, self.val_loader, self.test_loader = data_loader.get_data()
        self.trainer = pl.Trainer(max_epochs=max_epochs, callbacks=callbacks, enable_progress_bar=True, )

    def start_training(self):
        if self.trainer is None or self.train_loader is None:
            raise RuntimeError("Call setup_trainer_and_data first.")
        self.trainer.fit(self, self.train_loader, self.val_loader)

    def test_data(self):
        if self.trainer is None or self.test_loader is None:
            raise RuntimeError("Call setup_trainer_and_data first.")
        return self.trainer.test(self, self.test_loader)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=0, **self.dataloader_kwargs)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0, **self.dataloader_kwargs)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0, **self.dataloader_kwargs)