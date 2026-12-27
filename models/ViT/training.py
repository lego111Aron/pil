from tqdm import tqdm
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
import random
import numpy as np
import random
import numpy as np
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import torch
import torch.nn as nn
from torch.nn import Softmax, GELU
from dataclasses import dataclass
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import collections
from torchvision.transforms.v2 import MixUp, CutMix

import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR

from einops import rearrange, repeat
from tqdm import tqdm
import pandas as pd

class Trainer:
    def __init__(self, model, train_loader, val_loader, optimizer, scaler, lr_scheduler, epochs):
        self.device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.mps.is_available() else 'cpu')
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = nn.CrossEntropyLoss()
        self.optim = optimizer
        self.scaler = scaler
        self.lr_sch = lr_scheduler
        self.epochs = epochs
    def _train_one_epoch(self):
        model = self.model
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        for image, label in tqdm(self.train_loader, desc='Training'):
            img, label = image.to(self.device), label.to(self.device)
            # Trying automatic mixed precision (AMP)
            if self.device =='cuda':
                with torch.amp.autocast(device_type=self.device):
                    logits = model(img)
                    loss = self.criterion(logits, label)
            # Backpropagation
            self.optim.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optim)
            self.scaler.update()
            # Update lr
            self.lr_sch.step()
            # Metrics
            total_loss += loss.item()
            _, predicted = torch.max(logits.data, 1)
            # Check if labels are one-hot/soft (multi-dimensional) or hard integers (1D)
            if label.dim() > 1: # This means it's one-hot or soft labels from Mixup/CutMix
                _, true_labels = torch.max(label, 1) # Convert soft labels back to hard labels
            else: # This means it's hard integer labels
                true_labels = label # Labels are already the class IDs
            total_samples += label.size(0)
            total_correct += (predicted == true_labels).sum().item()

        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100 * total_correct / total_samples
        return avg_loss, accuracy
    def _validate(self):
        model = self.model
        model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc="Validating"):
                images, labels = images.to(self.device), labels.to(self.device)

                # Note: No need for AMP here, but it's fine if used
                outputs = model(images)
                loss = self.criterion(outputs, labels)

                # Metrics
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_samples += labels.size(0)
                total_correct += (predicted == labels).sum().item()

        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100 * total_correct / total_samples
        return avg_loss, accuracy
    def _run_trainer(self, model_path):
        model = self.model
        model.to(self.device)
        best_val_accuracy = 0.0
        history = []
        print("Starting Training...")
        for epoch in range(self.epochs):
            print(f"--- Epoch {epoch+1}/{self.epochs} ---")

            train_loss, train_acc = self._train_one_epoch()
            val_loss, val_acc = None, None
            

            print(f"Epoch {epoch+1} Summary:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            if self.val_loader is not None:
                val_loss, val_acc = self._validate()
                print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            print(f"  Current Learning Rate: {self.optim.param_groups[0]['lr']:.6f}")


            history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'lr': f"{self.optim.param_groups[0]['lr']:.6f}"
            })

            # Save the model if it has the best validation accuracy so far
            if self.val_loader is not None and val_acc > best_val_accuracy:
                best_val_accuracy = val_acc
                torch.save(model.state_dict(), model_path)
                print(f"✅ New best model saved with accuracy: {best_val_accuracy:.2f}%")

        print("--- Training Finished ---")
        if self.val_loader is not None:
            print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")
        return history
    @staticmethod
    def set_seed(seed: int):
      """
      Sets the seed for reproducibility. We will avoid the strictest settings
      to prevent runtime errors on the GPU.
      """
      random.seed(seed)
      np.random.seed(seed)
      torch.manual_seed(seed)

      if torch.cuda.is_available():
          torch.cuda.manual_seed(seed)
          torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.

      torch.backends.cudnn.deterministic = False
      torch.backends.cudnn.benchmark = True # Set to True for speed