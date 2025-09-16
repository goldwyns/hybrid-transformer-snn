# src/models/recurrent_attention_snn.py

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

class RecurrentAttentionSNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, T, lif_params):
        super().__init__()
        self.T = T # Internal simulation timesteps
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        beta = lif_params.get("beta", 0.9)
        threshold = lif_params.get("threshold", 1.0)
        spike_grad_name = lif_params.get("spike_grad", "fast_sigmoid")
        spike_grad_fn = getattr(surrogate, spike_grad_name)

        self.fc_in = nn.Linear(input_dim, hidden_dim)

        # snn.RLeaky is the recurrent Leaky Integrate-and-Fire neuron
        self.lif_recurrent_layer = snn.RLeaky(
            beta=beta,
            threshold=threshold,
            spike_grad=spike_grad_fn(),
            all_to_all=True,
            linear_features=hidden_dim,
            init_hidden=True # Essential for managing internal state across timesteps
        )

        self.attn_weights = nn.Linear(hidden_dim, 1)
        self.fc_out = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        # x: Expected input shape from DataLoader is [batch_size, num_features_selected]
        # This model assumes `x` is a static feature vector per segment,
        # and `self.T` refers to the internal simulation timesteps of the SNN.

        batch_size = x.shape[0]

        # Reset the hidden states of the recurrent LIF neuron for each new batch
        # THIS IS CRUCIAL when init_hidden=True and you are processing independent samples/batches.
        # Otherwise, the state will carry over from the previous batch.
        self.lif_recurrent_layer.reset_hidden()


        # Apply input linear layer once
        # Result: [batch_size, hidden_dim]
        encoded_x = self.fc_in(x)

        spk_rec = [] # To record spikes at each internal SNN timestep

        # Loop for self.T internal simulation steps, feeding the same `encoded_x` at each step
        for t in range(self.T):
            # Feed the static encoded input at each internal timestep
            # snn.RLeaky with init_hidden=True internally manages (mem, spk) and updates them.
            # You only pass the input `encoded_x`.
            spk_out = self.lif_recurrent_layer(encoded_x) # Input shape [batch_size, hidden_dim]
            spk_rec.append(spk_out)

        spk_stack = torch.stack(spk_rec, dim=1) # Stack all spike outputs: [batch_size, T, hidden_dim]

        # Event-based attention mechanism
        # attn_weights: [batch_size, hidden_dim] -> [batch_size, 1] for each timestep
        attn_scores = self.attn_weights(spk_stack).squeeze(-1) # [batch_size, T]
        attn_weights = torch.softmax(attn_scores, dim=1) # [batch_size, T]
        
        # Context vector: weighted sum of hidden states (spikes) across timesteps
        # spk_stack: [batch_size, T, hidden_dim]
        # attn_weights.unsqueeze(-1): [batch_size, T, 1]
        context = torch.sum(spk_stack * attn_weights.unsqueeze(-1), dim=1) # [batch_size, hidden_dim]

        return self.fc_out(context) # Final classification layer: [batch_size, num_classes]