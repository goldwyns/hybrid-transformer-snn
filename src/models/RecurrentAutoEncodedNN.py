# src/models/recurrent_autoencoded_nn.py

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

class RecurrentAutoEncodedNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, T, lif_params, latent_dim):
        """
        New argument:
        - latent_dim: Size of the compressed representation.
        """
        super().__init__()
        self.T = T
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        beta = lif_params.get("beta", 0.9)
        threshold = lif_params.get("threshold", 1.0)
        spike_grad_name = lif_params.get("spike_grad", "fast_sigmoid")
        spike_grad_fn = getattr(surrogate, spike_grad_name)

        # Encoder: compress input to latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
            nn.ReLU()
        )

        # Input to recurrent layer
        self.fc_in = nn.Linear(latent_dim, hidden_dim)

        self.lif_recurrent_layer = snn.RLeaky(
            beta=beta,
            threshold=threshold,
            spike_grad=spike_grad_fn(),
            all_to_all=True,
            linear_features=hidden_dim,
            init_hidden=True
        )

        self.attn_weights = nn.Linear(hidden_dim, 1)
        self.fc_out = nn.Linear(hidden_dim, num_classes)

        # Decoder: reconstruct input from latent
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, input_dim)
        )

    def forward(self, x):
        """
        x: [batch_size, input_dim]

        Returns:
        - logits: [batch_size, num_classes]
        - x_recon: [batch_size, input_dim]  (for optional reconstruction loss)
        """
        batch_size = x.shape[0]

        self.lif_recurrent_layer.reset_hidden()

        # Encode input
        z = self.encoder(x)  # [batch_size, latent_dim]

        # Reconstruct input from latent
        x_recon = self.decoder(z)  # [batch_size, input_dim]

        # Map latent to hidden input for SNN
        encoded_x = self.fc_in(z)  # [batch_size, hidden_dim]

        spk_rec = []

        for t in range(self.T):
            spk_out = self.lif_recurrent_layer(encoded_x)
            spk_rec.append(spk_out)

        spk_stack = torch.stack(spk_rec, dim=1)  # [batch_size, T, hidden_dim]

        attn_scores = self.attn_weights(spk_stack).squeeze(-1)  # [batch_size, T]
        attn_weights = torch.softmax(attn_scores, dim=1)

        context = torch.sum(spk_stack * attn_weights.unsqueeze(-1), dim=1)

        logits = self.fc_out(context)  # [batch_size, num_classes]

        return logits, x_recon
