from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import AppConfig


class WeightMLP(nn.Module):
    """MLP that predicts edge weight from two concatenated embeddings."""

    def __init__(self, embed_dim: int, hidden1: int = 128, hidden2: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * embed_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class WeightModel:
    """
    Symmetric weight function: W(i,j) = (MLP(ei||ej) + MLP(ej||ei)) / 2
    """

    def __init__(self, cfg: AppConfig):
        self._dim = cfg.embedding.embed_dim
        self._lr = cfg.weight_model.learning_rate
        self._checkpoint_path = cfg.checkpoint_path
        self._checkpoint_every = cfg.weight_model.checkpoint_every
        self._step = 0

        self.model = WeightMLP(
            self._dim,
            cfg.weight_model.hidden1,
            cfg.weight_model.hidden2,
        )
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self._lr)
        self.device = torch.device("cpu")

    def load_checkpoint(self) -> None:
        p = Path(self._checkpoint_path)
        if not p.exists():
            return
        checkpoint = torch.load(str(p), map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self._step = checkpoint.get("step", 0)

    def save_checkpoint(self) -> None:
        p = Path(self._checkpoint_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "step": self._step,
            },
            str(p),
        )

    def _to_tensor(self, vec: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(vec.astype(np.float32)).to(self.device)

    def predict(self, ei: np.ndarray, ej: np.ndarray) -> float:
        self.model.eval()
        with torch.no_grad():
            ti = self._to_tensor(ei)
            tj = self._to_tensor(ej)
            fwd = self.model(torch.cat([ti, tj]).unsqueeze(0))
            rev = self.model(torch.cat([tj, ti]).unsqueeze(0))
            return float((fwd + rev) / 2)

    def predict_batch(
        self,
        ei_batch: np.ndarray,  # (N, dim)
        ej_batch: np.ndarray,  # (N, dim)
    ) -> np.ndarray:
        """Returns shape (N,) float32."""
        self.model.eval()
        with torch.no_grad():
            ti = torch.from_numpy(ei_batch.astype(np.float32))
            tj = torch.from_numpy(ej_batch.astype(np.float32))
            fwd = self.model(torch.cat([ti, tj], dim=1))   # (N,)
            rev = self.model(torch.cat([tj, ti], dim=1))   # (N,)
            return ((fwd + rev) / 2).numpy()

    def train_step(
        self,
        ei: np.ndarray,
        ej: np.ndarray,
        strength: float,
        neg_embeddings: list[np.ndarray],
        suppress_embeddings: list[np.ndarray],
        lambda_neg: float,
        mu_suppress: float,
    ) -> float:
        """One gradient step. Returns loss value."""
        self.model.train()
        self.optimizer.zero_grad()

        ti = self._to_tensor(ei)
        tj = self._to_tensor(ej)

        def sym_weight(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return (
                self.model(torch.cat([a, b]).unsqueeze(0))
                + self.model(torch.cat([b, a]).unsqueeze(0))
            ) / 2

        w_pos = sym_weight(ti, tj)
        loss = -strength * torch.log(w_pos + 1e-8)

        # Negative samples
        if neg_embeddings:
            neg_losses = []
            for neg_vec in neg_embeddings:
                tn = self._to_tensor(neg_vec)
                w_neg = sym_weight(ti, tn)
                neg_losses.append(torch.log(1 - w_neg + 1e-8))
            loss = loss - lambda_neg * torch.stack(neg_losses).mean()

        # Neighbor suppression
        if suppress_embeddings:
            sup_losses = []
            for sup_vec in suppress_embeddings:
                ts = self._to_tensor(sup_vec)
                w_sup = sym_weight(ti, ts)
                sup_losses.append(torch.log(1 - w_sup + 1e-8))
            loss = loss - mu_suppress * torch.stack(sup_losses).mean()

        loss.backward()
        self.optimizer.step()

        self._step += 1
        if self._step % self._checkpoint_every == 0:
            self.save_checkpoint()

        return float(loss.detach())
