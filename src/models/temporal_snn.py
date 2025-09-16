import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
from snntorch import utils

# Optional: Add a Transformer Encoder Block
class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim),
        )
        self.layernorm1 = nn.LayerNorm(embed_dim)
        self.layernorm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        attn_output, _ = self.attn(x, x, x)
        x = self.layernorm1(x + self.dropout1(attn_output))
        ffn_output = self.ffn(x)
        x = self.layernorm2(x + self.dropout2(ffn_output))
        return x

class AdversarialTransformerSNNClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, T, lif_params,
                 num_transformer_layers=1, num_heads=4, ff_dim=128, dropout=0.1):
        super().__init__()
        self.T = T
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        # LIF neuron parameters
        beta = lif_params.get("beta", 0.9)
        threshold = lif_params.get("threshold", 1.0)
        spike_grad_name = lif_params.get("spike_grad", "fast_sigmoid")
        spike_grad = getattr(surrogate, spike_grad_name)

        # Input encoding
        self.fc_in = nn.Linear(input_dim, hidden_dim)

        # Transformer Encoder Stack
        self.transformer_encoder_layers = nn.ModuleList([
            TransformerEncoderBlock(hidden_dim, num_heads, ff_dim, dropout)
            for _ in range(num_transformer_layers)
        ])
        # Optional: Positional Encoding (Crucial for Transformers)
        self.positional_encoding = nn.Parameter(torch.randn(1, T, hidden_dim))


        # Recurrent Cell + LIF Neuron
        # You could also use nn.LSTMCell or nn.GRUCell for better memory
        self.rnn_cell = nn.GRUCell(hidden_dim, hidden_dim) # Using GRUCell for simplicity
        self.lif = snn.Leaky(beta=beta, threshold=threshold, spike_grad=spike_grad())

        # Attention mechanism (applied after RNN/LIF sequence)
        self.attn_weights = nn.Linear(hidden_dim, 1)

        # Output classifier
        self.fc_out = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1) # [B, 1, input_dim] -> [B, T, input_dim] if T=1
        
        batch_size, T_actual, _ = x.shape # Capture actual sequence length

        # Ensure positional encoding matches current sequence length T_actual
        if self.positional_encoding.shape[1] != T_actual:
            # Re-initialize positional encoding if input sequence length changes
            self.positional_encoding = nn.Parameter(torch.randn(1, T_actual, self.hidden_dim, device=x.device))

        x = self.fc_in(x) # [B, T, H]

        # Apply Positional Encoding
        x = x + self.positional_encoding # Add broadcasting to handle different batch sizes

        # Pass through Transformer Encoder
        for transformer_block in self.transformer_encoder_layers:
            x = transformer_block(x) # [B, T, H]

        # Initialize hidden state and membrane potential for RNN/LIF
        h = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        mem = torch.zeros(batch_size, self.hidden_dim, device=x.device)

        spikes = []
        for t in range(T_actual):
            h = self.rnn_cell(x[:, t], h) # Input to RNN is the Transformer output for this timestep
            spk, mem = self.lif(h, mem)
            spikes.append(spk)

        spk_seq = torch.stack(spikes, dim=1) # [B, T, H]

        attn_scores = self.attn_weights(spk_seq).squeeze(-1) # [B, T]
        attn_weights = torch.softmax(attn_scores, dim=1)     # [B, T]
        context = torch.sum(spk_seq * attn_weights.unsqueeze(-1), dim=1) # [B, H]

        logits = self.fc_out(context) # [B, num_classes]
        return logits