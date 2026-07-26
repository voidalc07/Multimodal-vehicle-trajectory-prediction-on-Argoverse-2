"""Dense, padded-tensor trajectory predictor for AV2 Motion Forecasting."""

from __future__ import annotations

import torch
from torch import Tensor, nn

try:  # Support both ``from src.model`` and ``PYTHONPATH=src`` imports.
    from .preprocess import MAX_AGENTS, MAX_POLY, OBJECT_TYPES, POLY_LEN, T_FUT, T_HIST
except ImportError:  # pragma: no cover - exercised by command-line scripts later.
    from preprocess import MAX_AGENTS, MAX_POLY, OBJECT_TYPES, POLY_LEN, T_FUT, T_HIST


N_MODES = 6
D_MODEL = 64
N_HEADS = 4
N_LAYERS = 3


def masked_max_pool(features: Tensor, mask: Tensor, dim: int) -> Tensor:
    """Max-pool a padded dimension, returning zeros for all-masked entries."""
    invalid = ~mask.bool().unsqueeze(-1)
    fill_value = torch.finfo(features.dtype).min
    pooled = features.masked_fill(invalid, fill_value).max(dim=dim).values
    has_valid_entry = mask.bool().any(dim=dim, keepdim=True)
    return torch.where(has_valid_entry, pooled, torch.zeros_like(pooled))


class AgentEncoder(nn.Module):
    """Encode padded agent histories with a fixed object-type vocabulary."""

    def __init__(self, d_model: int = D_MODEL) -> None:
        super().__init__()
        self.type_embedding = nn.Embedding(len(OBJECT_TYPES), d_model)
        self.mlp = nn.Sequential(
            nn.Linear(4, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
        )

    def forward(self, hist: Tensor, hist_mask: Tensor, agent_type: Tensor) -> Tensor:
        type_indices = agent_type.long().clamp(min=0, max=len(OBJECT_TYPES) - 1)
        timestep_features = self.mlp(hist) + self.type_embedding(type_indices).unsqueeze(2)
        return masked_max_pool(timestep_features, hist_mask, dim=2)


class MapEncoder(nn.Module):
    """Encode padded, fixed-length lane-centreline features."""

    def __init__(self, d_model: int = D_MODEL) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
        )

    def forward(self, mapf: Tensor, map_mask: Tensor) -> Tensor:
        point_features = self.mlp(mapf)
        return masked_max_pool(point_features, map_mask, dim=2)


class TrajectoryPredictor(nn.Module):
    """Predict six cumulative-offset trajectories and their mode logits."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        n_layers: int = N_LAYERS,
        n_modes: int = N_MODES,
        t_future: int = T_FUT,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_modes = n_modes
        self.t_future = t_future
        self.agent_encoder = AgentEncoder(d_model)
        self.map_encoder = MapEncoder(d_model)
        self.token_type_embedding = nn.Embedding(2, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=256,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(encoder_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.traj_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Linear(256, n_modes * t_future * 2),
        )
        self.logit_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, n_modes),
        )
        print(f"TrajectoryPredictor parameters: {self.parameter_count():,}")

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    @staticmethod
    def deltas_to_trajectory(deltas: Tensor) -> Tensor:
        """Integrate per-step displacement predictions into cumulative offsets."""
        return torch.cumsum(deltas, dim=2)

    def forward(
        self,
        hist: Tensor,
        hist_mask: Tensor,
        agent_type: Tensor,
        mapf: Tensor,
        map_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if hist.shape[1:3] != (MAX_AGENTS, T_HIST):
            raise ValueError(f"hist must have [B, {MAX_AGENTS}, {T_HIST}, 4], got {tuple(hist.shape)}")
        if mapf.shape[1:3] != (MAX_POLY, POLY_LEN):
            raise ValueError(f"mapf must have [B, {MAX_POLY}, {POLY_LEN}, 4], got {tuple(mapf.shape)}")

        agent_tokens = self.agent_encoder(hist, hist_mask, agent_type)
        map_tokens = self.map_encoder(mapf, map_mask)
        tokens = torch.cat((agent_tokens, map_tokens), dim=1)

        agent_valid = hist_mask.bool().any(dim=2)
        map_valid = map_mask.bool().any(dim=2)
        token_padding_mask = ~torch.cat((agent_valid, map_valid), dim=1)
        token_types = torch.cat(
            (
                torch.zeros((hist.shape[0], MAX_AGENTS), device=hist.device, dtype=torch.long),
                torch.ones((hist.shape[0], MAX_POLY), device=hist.device, dtype=torch.long),
            ),
            dim=1,
        )
        tokens = tokens + self.token_type_embedding(token_types)
        fused_tokens = self.fusion(tokens, src_key_padding_mask=token_padding_mask)

        focal_token = fused_tokens[:, 0]
        deltas = self.traj_head(focal_token).view(-1, self.n_modes, self.t_future, 2)
        trajectories = self.deltas_to_trajectory(deltas)
        logits = self.logit_head(focal_token)
        return trajectories, logits
