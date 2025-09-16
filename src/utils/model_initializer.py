# src/utils/model_initializer.py

import os
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
from snntorch import utils
import inspect # For debugging/inspection if needed

# Import your RecurrentAttentionSNN from its location
from src.models.recurrent_attention_snn import RecurrentAttentionSNN # <--- NEW IMPORT

print(f"--- DEBUG (model_initializer.py): This file is active: {os.path.abspath(__file__)} ---")

# REMOVED THE '*' for simplicity and direct positional argument mapping
def initialize_model(model_name, input_features_dim, num_classes, hidden_neurons, T_timesteps, lif_params_dict):
    """
    Initializes the specified model with parameters.
    Args:
        model_name (str): The name of the model to initialize.
        input_features_dim (int): The number of input features.
        num_classes (int): The number of output classes.
        hidden_neurons (int): Number of neurons in the hidden layer.
        T_timesteps (int): Simulation timesteps for the SNN.
        lif_params_dict (dict): Dictionary containing LIF specific parameters.
    """
    model = None
    if model_name == "TemporalSNNClassifier":
        model = TemporalSNNClassifier(
            input_dim=input_features_dim,
            hidden_dim=hidden_neurons,
            num_classes=num_classes,
            T=T_timesteps,
            lif_params=lif_params_dict
        )
    elif model_name == "RecurrentAttentionSNN": # <--- NEW MODEL INITIALIZATION
        model = RecurrentAttentionSNN(
            input_dim=input_features_dim,
            hidden_dim=hidden_neurons,
            num_classes=num_classes,
            T=T_timesteps, # T here is the internal simulation timesteps
            lif_params=lif_params_dict
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    return model