# src/utils/custom_dataset.py

import torch
from torch.utils.data import Dataset
import numpy as np

class EEGFeaturesDataset(Dataset):
    """
    Custom PyTorch Dataset for EEG features and labels.
    """
    def __init__(self, features, labels):
        """
        Args:
            features (np.ndarray): The feature matrix (samples x features).
            labels (np.ndarray): The corresponding labels (samples).
        """
        # Ensure features are float32 and labels are long (for CrossEntropyLoss)
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

        if len(self.features) != len(self.labels):
            raise ValueError("Features and labels must have the same number of samples.")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]