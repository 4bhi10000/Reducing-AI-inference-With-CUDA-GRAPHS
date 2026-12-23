"""Lightweight Transformer encoder for sequence classification inference benchmarking."""

from __future__ import annotations

import torch
import torch.nn as nn


class InferenceTransformer(nn.Module):
    """Lightweight Transformer encoder with token + positional embeddings and multi-head attention."""

    model_type = "transformer"

    def __init__(
        self,
        vocab_size: int = 1000,
        seq_len: int = 64,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.num_classes = int(num_classes)

        self.token_embedding = nn.Embedding(self.vocab_size, self.d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.seq_len, self.d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=0.0,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
        self.norm = nn.LayerNorm(self.d_model)
        self.head = nn.Linear(self.d_model, self.num_classes)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_length = token_ids.shape[1]
        x = self.token_embedding(token_ids) + self.pos_embedding[:, :seq_length, :]
        x = self.encoder(x)
        x = self.norm(x.mean(dim=1))
        return self.head(x)

    def config_signature(self) -> str:
        return f"Transformer:L{self.num_layers}_D{self.d_model}_H{self.nhead}_S{self.seq_len}->{self.num_classes}"

    def make_input(self, batch_size: int, device: torch.device | str = "cuda") -> torch.Tensor:
        return torch.randint(
            0,
            self.vocab_size,
            (int(batch_size), self.seq_len),
            device=torch.device(device),
            dtype=torch.long,
        )
