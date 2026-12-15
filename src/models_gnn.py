"""Custom PyTorch Geometric Siamese GIN and GATv2 multi-task GNN models for DDI."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATv2Conv, GINEConv, global_max_pool, global_mean_pool

from src import SEED, SEVERITY_LABELS, SEVERITY_WEIGHTS
from src.evaluate import compute_risk_index as _compute_risk_index_core
from src.features import ATOM_FEATURE_DIM, BOND_FEATURE_DIM, smiles_to_pyg_data

BackboneType = Literal["gin", "gatv2"]


def set_global_seed(seed: int = SEED) -> None:
    """Pin Python, NumPy, PyTorch, and CUDA RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_risk_index(ddi_prob: float, severity_probs: Sequence[float]) -> float:
    """Compute composite Risk Index in [0, 1] per GLOSSARY.md."""
    return float(_compute_risk_index_core(float(ddi_prob), np.asarray(severity_probs, dtype=np.float64)))


def build_graph_cache(id_to_smiles: Mapping[str, str]) -> dict[str, Data]:
    """Precompute a PyG molecular Data graph once per unique drug identifier."""
    return {drug_id: smiles_to_pyg_data(smiles) for drug_id, smiles in id_to_smiles.items()}


class PairGraphDataset(Dataset[tuple[Data, Data, float, int]]):
    """Dataset of unordered drug pairs backed by a precomputed drug-to-PyG-graph map."""

    def __init__(
        self,
        pairs: Sequence[tuple[str, str]],
        graph_cache: Mapping[str, Data],
        y_bin: Sequence[float] | np.ndarray | Tensor,
        y_sev: Sequence[int] | np.ndarray | Tensor | None = None,
    ) -> None:
        self._pairs: list[tuple[str, str]] = [(str(a), str(b)) for a, b in pairs]
        self._graph_cache: Mapping[str, Data] = graph_cache

        y_bin_arr = np.asarray(y_bin, dtype=np.float32).reshape(-1)
        if len(y_bin_arr) != len(self._pairs):
            raise ValueError(
                f"Length mismatch: got {len(self._pairs)} pairs and {len(y_bin_arr)} binary labels."
            )
        self._y_bin = y_bin_arr

        if y_sev is None:
            self._y_sev = np.full(len(self._pairs), -1, dtype=np.int64)
        else:
            y_sev_arr = np.asarray(y_sev, dtype=np.int64).reshape(-1)
            if len(y_sev_arr) != len(self._pairs):
                raise ValueError(
                    f"Length mismatch: got {len(self._pairs)} pairs and {len(y_sev_arr)} severity labels."
                )
            self._y_sev = y_sev_arr

        missing_keys = {
            drug_id
            for pair in self._pairs
            for drug_id in pair
            if drug_id not in self._graph_cache
        }
        if missing_keys:
            sample_missing = sorted(missing_keys)[:5]
            raise KeyError(
                f"Missing {len(missing_keys)} drug graph(s) in graph_cache, e.g. {sample_missing}."
            )

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, idx: int) -> tuple[Data, Data, float, int]:
        drug_a, drug_b = self._pairs[idx]
        return (
            self._graph_cache[drug_a],
            self._graph_cache[drug_b],
            float(self._y_bin[idx]),
            int(self._y_sev[idx]),
        )


def collate_pair_graphs(
    batch: Sequence[tuple[Data, Data, float, int]],
) -> tuple[Batch, Batch, Tensor, Tensor]:
    """Collate paired PyG graphs and multi-task targets into batched tensors."""
    if not batch:
        raise ValueError("Cannot collate an empty batch.")
    graphs_a = [item[0] for item in batch]
    graphs_b = [item[1] for item in batch]
    y_bin = torch.tensor([item[2] for item in batch], dtype=torch.float32)
    y_sev = torch.tensor([item[3] for item in batch], dtype=torch.long)
    return Batch.from_data_list(graphs_a), Batch.from_data_list(graphs_b), y_bin, y_sev


def _normalize_per_node_attention(
    attn_edge_index: Tensor,
    alpha: Tensor,
    num_nodes: int,
    batch: Tensor,
) -> Tensor:
    """Aggregate multi-head edge attention onto source nodes and normalize per graph."""
    edge_alpha = alpha.mean(dim=-1)
    src = attn_edge_index[0]
    node_scores = torch.zeros(num_nodes, device=edge_alpha.device, dtype=edge_alpha.dtype)
    node_scores.scatter_add_(0, src, edge_alpha)

    if num_nodes == 0:
        return node_scores

    num_graphs = int(batch.max().item()) + 1
    graph_sums = torch.zeros(num_graphs, device=node_scores.device, dtype=node_scores.dtype)
    graph_sums.scatter_add_(0, batch, node_scores)
    return node_scores / graph_sums[batch].clamp_min(1e-12)


class SharedMolecularEncoder(nn.Module):
    """Shared 3-layer GINEConv or GATv2Conv molecular graph encoder with mean+max readout."""

    def __init__(
        self,
        backbone: BackboneType = "gin",
        atom_in_dim: int = ATOM_FEATURE_DIM,
        bond_in_dim: int = BOND_FEATURE_DIM,
        hidden_dim: int = 128,
        embed_dim: int = 128,
        num_layers: int = 3,
        heads: int = 4,
        dropout: float = 0.2,
        edge_dim: int | None = None,
    ) -> None:
        super().__init__()
        if backbone not in ("gin", "gatv2"):
            raise ValueError(f"Unsupported backbone {backbone!r}; expected 'gin' or 'gatv2'.")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
        if backbone == "gatv2" and hidden_dim % heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads}) for gatv2."
            )

        self.backbone: BackboneType = backbone
        self.atom_in_dim = int(atom_in_dim)
        self.bond_in_dim = int(bond_in_dim)
        self.hidden_dim = int(hidden_dim)
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.heads = int(heads)
        self.dropout_p = float(dropout)
        self.edge_dim = int(hidden_dim if edge_dim is None else edge_dim)

        self.atom_proj = nn.Linear(self.atom_in_dim, self.hidden_dim)
        self.bond_proj = nn.Linear(self.bond_in_dim, self.edge_dim)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        for _ in range(self.num_layers):
            if self.backbone == "gin":
                mlp = nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.BatchNorm1d(self.hidden_dim),
                    nn.ReLU(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                )
                conv: nn.Module = GINEConv(nn=mlp, edge_dim=self.edge_dim, train_eps=True)
            else:
                conv = GATv2Conv(
                    in_channels=self.hidden_dim,
                    out_channels=self.hidden_dim // self.heads,
                    heads=self.heads,
                    edge_dim=self.edge_dim,
                    concat=True,
                    dropout=self.dropout_p,
                    fill_value=0.0,
                )
            self.convs.append(conv)
            self.norms.append(nn.BatchNorm1d(self.hidden_dim))
            self.dropouts.append(nn.Dropout(p=self.dropout_p))

        self.readout_proj = nn.Linear(2 * self.hidden_dim, self.embed_dim)

    @overload
    def forward(self, data: Batch | Data, return_attention: Literal[False] = False) -> Tensor: ...

    @overload
    def forward(
        self,
        data: Batch | Data,
        return_attention: Literal[True],
    ) -> tuple[Tensor, Tensor | None]: ...

    def forward(
        self,
        data: Batch | Data,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        """Encode a PyG molecular graph or batch into (batch_size, embed_dim) embeddings."""
        x: Tensor = data.x
        edge_index: Tensor = data.edge_index
        edge_attr: Tensor | None = getattr(data, "edge_attr", None)
        batch: Tensor | None = getattr(data, "batch", None)

        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        if edge_attr is None:
            edge_attr = torch.zeros(
                (edge_index.size(1), self.bond_in_dim),
                dtype=x.dtype,
                device=x.device,
            )

        h = self.atom_proj(x)
        edge_emb = self.bond_proj(edge_attr)

        node_attention: Tensor | None = None
        last_layer_idx = self.num_layers - 1

        for layer_idx, (conv, norm, drop) in enumerate(
            zip(self.convs, self.norms, self.dropouts, strict=True)
        ):
            residual = h
            if self.backbone == "gatv2" and return_attention and layer_idx == last_layer_idx:
                h_conv, (attn_edge_index, alpha) = conv(
                    h,
                    edge_index,
                    edge_emb,
                    return_attention_weights=True,
                )
                node_attention = _normalize_per_node_attention(
                    attn_edge_index=attn_edge_index,
                    alpha=alpha,
                    num_nodes=h.size(0),
                    batch=batch,
                )
            else:
                h_conv = conv(h, edge_index, edge_emb)

            h = residual + drop(F.relu(norm(h_conv)))

        pooled = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
        graph_emb = self.readout_proj(pooled)

        if return_attention:
            return graph_emb, node_attention
        return graph_emb


class SiameseMolecularGNN(nn.Module):
    """Order-invariant Siamese GNN predicting binary DDI probability and 3-class severity."""

    def __init__(
        self,
        backbone: BackboneType = "gin",
        atom_in_dim: int = ATOM_FEATURE_DIM,
        bond_in_dim: int = BOND_FEATURE_DIM,
        hidden_dim: int = 128,
        embed_dim: int = 128,
        num_layers: int = 3,
        heads: int = 4,
        dropout: float = 0.2,
        edge_dim: int | None = None,
        num_severity_classes: int = len(SEVERITY_LABELS),
    ) -> None:
        super().__init__()
        self.backbone: BackboneType = backbone
        self.num_severity_classes = int(num_severity_classes)
        self.checkpoint_metadata: dict[str, Any] = {}

        self.encoder = SharedMolecularEncoder(
            backbone=backbone,
            atom_in_dim=atom_in_dim,
            bond_in_dim=bond_in_dim,
            hidden_dim=hidden_dim,
            embed_dim=embed_dim,
            num_layers=num_layers,
            heads=heads,
            dropout=dropout,
            edge_dim=edge_dim,
        )

        self._config: dict[str, Any] = {
            "backbone": self.encoder.backbone,
            "atom_in_dim": self.encoder.atom_in_dim,
            "bond_in_dim": self.encoder.bond_in_dim,
            "hidden_dim": self.encoder.hidden_dim,
            "embed_dim": self.encoder.embed_dim,
            "num_layers": self.encoder.num_layers,
            "heads": self.encoder.heads,
            "dropout": self.encoder.dropout_p,
            "edge_dim": self.encoder.edge_dim,
            "num_severity_classes": self.num_severity_classes,
        }

        pair_dim = 3 * self.encoder.embed_dim
        self.ddi_head = nn.Sequential(
            nn.Linear(pair_dim, self.encoder.hidden_dim),
            nn.LayerNorm(self.encoder.hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=self.encoder.dropout_p),
            nn.Linear(self.encoder.hidden_dim, 1),
        )
        self.severity_head = nn.Sequential(
            nn.Linear(pair_dim, self.encoder.hidden_dim),
            nn.LayerNorm(self.encoder.hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=self.encoder.dropout_p),
            nn.Linear(self.encoder.hidden_dim, self.num_severity_classes),
        )

    @property
    def config(self) -> dict[str, Any]:
        """Return model architecture hyperparameters for deterministic serialization."""
        return dict(self._config)

    def score_embeddings(self, emb_a: Tensor, emb_b: Tensor) -> dict[str, Tensor]:
        """Compute strictly symmetric DDI and severity logits from cached drug embeddings."""
        z_ab = torch.cat([emb_a + emb_b, torch.abs(emb_a - emb_b), emb_a * emb_b], dim=-1)
        return {
            "ddi_logit": self.ddi_head(z_ab).squeeze(-1),
            "severity_logits": self.severity_head(z_ab),
        }

    def forward(
        self,
        batch_a: Batch | Data,
        batch_b: Batch | Data,
        return_attention: bool = False,
    ) -> dict[str, Tensor]:
        """Score paired molecular batches with strictly symmetric pair aggregation."""
        if return_attention:
            h_a, attn_a = self.encoder(batch_a, return_attention=True)
            h_b, attn_b = self.encoder(batch_b, return_attention=True)
        else:
            h_a = self.encoder(batch_a, return_attention=False)
            h_b = self.encoder(batch_b, return_attention=False)
            attn_a, attn_b = None, None

        output = self.score_embeddings(h_a, h_b)
        if return_attention and self.backbone == "gatv2" and attn_a is not None and attn_b is not None:
            output["attn_a"] = attn_a
            output["attn_b"] = attn_b
        return output

    def predict_pair_smiles(
        self,
        smiles_a: str,
        smiles_b: str,
        device: str | torch.device = "cpu",
        return_attention: bool = False,
    ) -> dict[str, Any]:
        """Convenience single-pair SMILES inference returning DDI probability, severity, and Risk Index."""
        target_device = torch.device(device)
        data_a = smiles_to_pyg_data(smiles_a)
        data_b = smiles_to_pyg_data(smiles_b)

        batch_a = Batch.from_data_list([data_a]).to(target_device)
        batch_b = Batch.from_data_list([data_b]).to(target_device)

        was_training = self.training
        current_param = next(self.parameters(), None)
        if current_param is not None and current_param.device != target_device:
            self.to(target_device)

        self.eval()
        try:
            with torch.no_grad():
                out = self.forward(batch_a, batch_b, return_attention=return_attention)
        finally:
            self.train(was_training)

        ddi_prob = float(torch.sigmoid(out["ddi_logit"]).squeeze().item())
        sev_probs_vec = (
            torch.softmax(out["severity_logits"], dim=-1).squeeze(0).detach().cpu().numpy()
        )
        severity_probs = {
            label: float(sev_probs_vec[idx]) for idx, label in enumerate(SEVERITY_LABELS)
        }
        severity_label = SEVERITY_LABELS[int(np.argmax(sev_probs_vec))]
        risk_index = compute_risk_index(ddi_prob, sev_probs_vec.tolist())

        result: dict[str, Any] = {
            "ddi_prob": ddi_prob,
            "severity_probs": severity_probs,
            "severity_label": severity_label,
            "risk_index": risk_index,
        }
        if return_attention and self.backbone == "gatv2" and "attn_a" in out and "attn_b" in out:
            result["atom_scores_a"] = out["attn_a"].detach().cpu().numpy().astype(np.float32)
            result["atom_scores_b"] = out["attn_b"].detach().cpu().numpy().astype(np.float32)
        return result


class MultiTaskDDILoss(nn.Module):
    """Combined binary BCEWithLogitsLoss and masked weighted/focal CrossEntropyLoss."""

    pos_weight: Tensor | None
    severity_class_weights: Tensor | None

    def __init__(
        self,
        pos_weight: float | Tensor | None = None,
        severity_class_weights: Sequence[float] | Tensor | None = None,
        severity_weight: float = 0.5,
        focal_gamma: float = 0.0,
    ) -> None:
        super().__init__()
        if severity_weight < 0.0:
            raise ValueError(f"severity_weight must be >= 0.0, got {severity_weight}.")
        if focal_gamma < 0.0:
            raise ValueError(f"focal_gamma must be >= 0.0, got {focal_gamma}.")

        self.severity_weight = float(severity_weight)
        self.focal_gamma = float(focal_gamma)

        if pos_weight is not None:
            pw_tensor = (
                pos_weight.detach().clone().to(dtype=torch.float32)
                if isinstance(pos_weight, Tensor)
                else torch.tensor([float(pos_weight)], dtype=torch.float32)
            )
            self.register_buffer("pos_weight", pw_tensor.reshape(1))
        else:
            self.register_buffer("pos_weight", None)

        if severity_class_weights is not None:
            cw_tensor = (
                severity_class_weights.detach().clone().to(dtype=torch.float32)
                if isinstance(severity_class_weights, Tensor)
                else torch.tensor(list(severity_class_weights), dtype=torch.float32)
            )
            self.register_buffer("severity_class_weights", cw_tensor)
        else:
            self.register_buffer("severity_class_weights", None)

    def compute_components(
        self,
        ddi_logit: Tensor,
        severity_logits: Tensor,
        y_bin: Tensor,
        y_sev: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return (total_loss, bce_loss, masked_severity_loss) tensors."""
        bce_loss = F.binary_cross_entropy_with_logits(
            ddi_logit.view(-1),
            y_bin.view(-1).to(dtype=ddi_logit.dtype),
            pos_weight=self.pos_weight,
        )

        pos_mask = y_sev.view(-1) >= 0
        if bool(pos_mask.any().item()):
            pos_logits = severity_logits[pos_mask]
            pos_targets = y_sev.view(-1)[pos_mask].long()
            ce_per_sample = F.cross_entropy(
                pos_logits,
                pos_targets,
                weight=self.severity_class_weights,
                reduction="none",
            )
            if self.focal_gamma > 0.0:
                unweighted_ce = F.cross_entropy(pos_logits, pos_targets, reduction="none")
                pt = torch.exp(-unweighted_ce)
                sev_loss = (((1.0 - pt) ** self.focal_gamma) * ce_per_sample).mean()
            else:
                sev_loss = ce_per_sample.mean()
        else:
            sev_loss = ddi_logit.new_zeros(())

        total_loss = bce_loss + self.severity_weight * sev_loss
        return total_loss, bce_loss, sev_loss

    def forward(
        self,
        ddi_logit: Tensor,
        severity_logits: Tensor,
        y_bin: Tensor,
        y_sev: Tensor,
    ) -> Tensor:
        """Compute scalar multi-task loss masking out negative rows (y_sev < 0)."""
        total_loss, _, _ = self.compute_components(ddi_logit, severity_logits, y_bin, y_sev)
        return total_loss


def _sanitize_metadata(obj: Any) -> Any:
    """Convert metadata to weights_only-safe Python primitives."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_metadata(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_metadata(v) for v in obj]
    return str(obj)


def save_gnn_checkpoint(
    model: SiameseMolecularGNN,
    path: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Deterministically serialize a SiameseMolecularGNN checkpoint with CPU tensors."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_config": _sanitize_metadata(model.config),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metadata": _sanitize_metadata(dict(metadata) if metadata is not None else {}),
    }
    torch.save(payload, out_path)
    return out_path


def load_gnn_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> SiameseMolecularGNN:
    """Load a saved SiameseMolecularGNN checkpoint onto device in eval mode."""
    target_device = torch.device(device)
    payload = torch.load(Path(path), map_location=target_device, weights_only=True)
    model = SiameseMolecularGNN(**payload["model_config"])
    model.load_state_dict(payload["state_dict"])
    model.checkpoint_metadata = dict(payload.get("metadata", {}))
    model.to(target_device)
    model.eval()
    return model


def predict_loader(
    model: SiameseMolecularGNN,
    loader: DataLoader[tuple[Data, Data, float, int]],
    device: str | torch.device = "cpu",
    use_amp: bool = False,
) -> dict[str, np.ndarray]:
    """Run batched inference over a DataLoader returning probabilities, Risk Index, and labels."""
    target_device = torch.device(device)
    amp_enabled = bool(use_amp) and target_device.type == "cuda"

    was_training = model.training
    model.to(target_device)
    model.eval()

    ddi_probs_list: list[np.ndarray] = []
    sev_probs_list: list[np.ndarray] = []
    y_bin_list: list[np.ndarray] = []
    y_sev_list: list[np.ndarray] = []

    try:
        with torch.no_grad():
            for batch_a, batch_b, y_bin, y_sev in loader:
                batch_a = batch_a.to(target_device, non_blocking=True)
                batch_b = batch_b.to(target_device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    out = model(batch_a, batch_b, return_attention=False)
                ddi_prob = torch.sigmoid(out["ddi_logit"]).detach().cpu().numpy().reshape(-1)
                sev_prob = torch.softmax(out["severity_logits"], dim=-1).detach().cpu().numpy()
                ddi_probs_list.append(ddi_prob.astype(np.float32, copy=False))
                sev_probs_list.append(sev_prob.astype(np.float32, copy=False))
                y_bin_list.append(y_bin.detach().cpu().numpy().astype(np.float32, copy=False))
                y_sev_list.append(y_sev.detach().cpu().numpy().astype(np.int64, copy=False))
    finally:
        model.train(was_training)

    if not ddi_probs_list:
        empty_f = np.empty((0,), dtype=np.float32)
        return {
            "ddi_probs": empty_f,
            "severity_probs": np.empty((0, model.num_severity_classes), dtype=np.float32),
            "risk_index": empty_f,
            "y_bin": empty_f,
            "y_sev": np.empty((0,), dtype=np.int64),
        }

    ddi_probs = np.concatenate(ddi_probs_list, axis=0)
    severity_probs = np.concatenate(sev_probs_list, axis=0)
    weights = np.asarray(SEVERITY_WEIGHTS, dtype=np.float32)
    risk_index = np.clip(ddi_probs * (severity_probs @ weights), 0.0, 1.0).astype(np.float32)

    return {
        "ddi_probs": ddi_probs,
        "severity_probs": severity_probs,
        "risk_index": risk_index,
        "y_bin": np.concatenate(y_bin_list, axis=0),
        "y_sev": np.concatenate(y_sev_list, axis=0),
    }


def _evaluate_epoch(
    model: SiameseMolecularGNN,
    loader: DataLoader[tuple[Data, Data, float, int]],
    criterion: MultiTaskDDILoss,
    device: torch.device,
    amp_enabled: bool,
) -> dict[str, float]:
    """Compute validation loss, AUPRC, AUROC, and positive severity macro-F1."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    ddi_probs_list: list[np.ndarray] = []
    sev_preds_list: list[np.ndarray] = []
    y_bin_list: list[np.ndarray] = []
    y_sev_list: list[np.ndarray] = []

    with torch.no_grad():
        for batch_a, batch_b, y_bin, y_sev in loader:
            batch_a = batch_a.to(device, non_blocking=True)
            batch_b = batch_b.to(device, non_blocking=True)
            y_bin_d = y_bin.to(device, non_blocking=True)
            y_sev_d = y_sev.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                out = model(batch_a, batch_b, return_attention=False)
                loss = criterion(out["ddi_logit"], out["severity_logits"], y_bin_d, y_sev_d)

            batch_size = int(y_bin.size(0))
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            ddi_probs_list.append(
                torch.sigmoid(out["ddi_logit"]).detach().cpu().numpy().reshape(-1)
            )
            sev_preds_list.append(
                torch.argmax(out["severity_logits"], dim=-1).detach().cpu().numpy().reshape(-1)
            )
            y_bin_list.append(y_bin.detach().cpu().numpy().reshape(-1))
            y_sev_list.append(y_sev.detach().cpu().numpy().reshape(-1))

    val_loss = total_loss / max(total_samples, 1)
    y_bin_all = np.concatenate(y_bin_list) if y_bin_list else np.empty((0,), dtype=np.float32)
    y_sev_all = np.concatenate(y_sev_list) if y_sev_list else np.empty((0,), dtype=np.int64)
    ddi_probs_all = (
        np.concatenate(ddi_probs_list) if ddi_probs_list else np.empty((0,), dtype=np.float32)
    )
    sev_preds_all = (
        np.concatenate(sev_preds_list) if sev_preds_list else np.empty((0,), dtype=np.int64)
    )

    has_both_classes = len(np.unique(y_bin_all)) >= 2
    val_auprc = (
        float(average_precision_score(y_bin_all, ddi_probs_all)) if has_both_classes else 0.0
    )
    val_auroc = float(roc_auc_score(y_bin_all, ddi_probs_all)) if has_both_classes else 0.0

    pos_mask = y_sev_all >= 0
    if np.any(pos_mask):
        val_sev_macro_f1 = float(
            f1_score(y_sev_all[pos_mask], sev_preds_all[pos_mask], average="macro", zero_division=0)
        )
    else:
        val_sev_macro_f1 = 0.0

    return {
        "val_loss": val_loss,
        "val_auprc": val_auprc,
        "val_auroc": val_auroc,
        "val_sev_macro_f1": val_sev_macro_f1,
    }


def train_siamese_gnn(
    model: SiameseMolecularGNN,
    train_dataset: PairGraphDataset,
    val_dataset: PairGraphDataset,
    *,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 5,
    max_grad_norm: float = 1.0,
    pos_weight: float | None = None,
    severity_class_weights: Sequence[float] | None = None,
    severity_weight: float = 0.5,
    focal_gamma: float = 0.0,
    use_amp: bool | None = None,
    device: str | torch.device | None = None,
    checkpoint_path: str | Path | None = None,
    num_workers: int = 0,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train SiameseMolecularGNN with AMP, AdamW, CosineAnnealingLR, grad clipping, and AUPRC early stopping."""
    set_global_seed(seed)

    target_device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )
    amp_enabled = (
        (target_device.type == "cuda")
        if use_amp is None
        else (bool(use_amp) and target_device.type == "cuda")
    )

    model.to(target_device)

    generator = torch.Generator()
    generator.manual_seed(seed)
    pin_memory = target_device.type == "cuda"

    train_loader: DataLoader[tuple[Data, Data, float, int]] = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_pair_graphs,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
    val_loader: DataLoader[tuple[Data, Data, float, int]] = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_pair_graphs,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    criterion = MultiTaskDDILoss(
        pos_weight=pos_weight,
        severity_class_weights=severity_class_weights,
        severity_weight=severity_weight,
        focal_gamma=focal_gamma,
    ).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_val_auprc = -1.0
    best_val_auroc = 0.0
    best_epoch = 0
    best_state_dict: dict[str, Tensor] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_bce = 0.0
        running_sev = 0.0
        seen_samples = 0

        for batch_a, batch_b, y_bin, y_sev in train_loader:
            batch_a = batch_a.to(target_device, non_blocking=True)
            batch_b = batch_b.to(target_device, non_blocking=True)
            y_bin_d = y_bin.to(target_device, non_blocking=True)
            y_sev_d = y_sev.to(target_device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                out = model(batch_a, batch_b, return_attention=False)
                loss, bce_loss, sev_loss = criterion.compute_components(
                    out["ddi_logit"],
                    out["severity_logits"],
                    y_bin_d,
                    y_sev_d,
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            n_batch = int(y_bin.size(0))
            running_loss += float(loss.item()) * n_batch
            running_bce += float(bce_loss.item()) * n_batch
            running_sev += float(sev_loss.item()) * n_batch
            seen_samples += n_batch

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        val_metrics = _evaluate_epoch(model, val_loader, criterion, target_device, amp_enabled)
        epoch_record: dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": running_loss / max(seen_samples, 1),
            "train_bce_loss": running_bce / max(seen_samples, 1),
            "train_sev_loss": running_sev / max(seen_samples, 1),
            "lr": current_lr,
            **val_metrics,
        }
        history.append(epoch_record)

        if val_metrics["val_auprc"] > best_val_auprc:
            best_val_auprc = val_metrics["val_auprc"]
            best_val_auroc = val_metrics["val_auroc"]
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
            if checkpoint_path is not None:
                save_gnn_checkpoint(
                    model,
                    checkpoint_path,
                    metadata={
                        "best_epoch": best_epoch,
                        "best_val_auprc": best_val_auprc,
                        "best_val_auroc": best_val_auroc,
                        "seed": seed,
                    },
                )
        else:
            epochs_without_improvement += 1
            if patience > 0 and epochs_without_improvement >= patience:
                break

    if best_state_dict is not None:
        model.load_state_dict({k: v.to(target_device) for k, v in best_state_dict.items()})
    model.eval()

    return {
        "best_epoch": best_epoch,
        "best_val_auprc": max(best_val_auprc, 0.0),
        "best_val_auroc": best_val_auroc,
        "history": history,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
    }


class HybridEnsembleScorer:
    """Calibrated convex probability combiner: alpha * p_xgb + (1 - alpha) * p_gnn."""

    def __init__(self, alpha: float = 0.5) -> None:
        if not (0.0 <= float(alpha) <= 1.0):
            raise ValueError(f"alpha must lie in [0.0, 1.0], got {alpha}.")
        self.alpha: float = float(alpha)
        self.best_val_auprc_: float | None = None

    def fit_alpha(
        self,
        val_p_xgb: Sequence[float] | np.ndarray,
        val_p_gnn: Sequence[float] | np.ndarray,
        val_y: Sequence[int] | np.ndarray,
        num_grid: int = 101,
    ) -> float:
        """Grid-search alpha in [0, 1] maximizing validation AUPRC."""
        if num_grid < 2:
            raise ValueError(f"num_grid must be >= 2, got {num_grid}.")

        p_xgb = np.asarray(val_p_xgb, dtype=np.float64).reshape(-1)
        p_gnn = np.asarray(val_p_gnn, dtype=np.float64).reshape(-1)
        y = np.asarray(val_y, dtype=np.int64).reshape(-1)

        if not (len(p_xgb) == len(p_gnn) == len(y)) or len(y) == 0:
            raise ValueError("val_p_xgb, val_p_gnn, and val_y must be non-empty equal-length arrays.")
        if len(np.unique(y)) < 2:
            raise ValueError("val_y must contain both positive and negative classes to fit alpha.")

        best_alpha = self.alpha
        best_score = -1.0
        best_brier = float("inf")
        for candidate in np.linspace(0.0, 1.0, num_grid):
            alpha_val = float(candidate)
            blended = alpha_val * p_xgb + (1.0 - alpha_val) * p_gnn
            score = float(average_precision_score(y, blended))
            brier = float(np.mean((y - blended) ** 2))
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12 and brier < best_brier
            ):
                best_score = score
                best_brier = brier
                best_alpha = alpha_val

        self.alpha = best_alpha
        self.best_val_auprc_ = best_score
        return self.alpha

    @overload
    def predict_proba(self, p_xgb: float, p_gnn: float) -> float: ...

    @overload
    def predict_proba(
        self,
        p_xgb: Sequence[float] | np.ndarray,
        p_gnn: Sequence[float] | np.ndarray,
    ) -> np.ndarray: ...

    def predict_proba(
        self,
        p_xgb: float | Sequence[float] | np.ndarray,
        p_gnn: float | Sequence[float] | np.ndarray,
    ) -> float | np.ndarray:
        """Blend XGBoost and GNN probabilities using the fitted alpha weight."""
        if np.isscalar(p_xgb) and np.isscalar(p_gnn):
            blended = self.alpha * float(p_xgb) + (1.0 - self.alpha) * float(p_gnn)  # type: ignore[arg-type]
            return float(np.clip(blended, 0.0, 1.0))

        arr_xgb = np.asarray(p_xgb, dtype=np.float64)
        arr_gnn = np.asarray(p_gnn, dtype=np.float64)
        if arr_xgb.shape != arr_gnn.shape:
            raise ValueError(
                f"Probability shapes must match, got {arr_xgb.shape} and {arr_gnn.shape}."
            )
        return np.clip(self.alpha * arr_xgb + (1.0 - self.alpha) * arr_gnn, 0.0, 1.0)

    def predict_severity_proba(
        self,
        sev_xgb: Sequence[Sequence[float]] | np.ndarray,
        sev_gnn: Sequence[Sequence[float]] | np.ndarray,
    ) -> np.ndarray:
        """Blend 3-class severity probability distributions and re-normalize rows to sum to 1."""
        arr_xgb = np.asarray(sev_xgb, dtype=np.float64)
        arr_gnn = np.asarray(sev_gnn, dtype=np.float64)
        if arr_xgb.shape != arr_gnn.shape:
            raise ValueError(
                f"Severity probability shapes must match, got {arr_xgb.shape} and {arr_gnn.shape}."
            )
        blended = np.clip(self.alpha * arr_xgb + (1.0 - self.alpha) * arr_gnn, 0.0, 1.0)
        row_sums = blended.sum(axis=-1, keepdims=True)
        return np.where(row_sums > 0.0, blended / np.where(row_sums > 0.0, row_sums, 1.0), 1.0 / 3.0)

    def predict_risk(
        self,
        p_xgb: Sequence[float] | np.ndarray,
        p_gnn: Sequence[float] | np.ndarray,
        sev_xgb: Sequence[Sequence[float]] | np.ndarray,
        sev_gnn: Sequence[Sequence[float]] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Expose calibrated DDI prob, 3-class severity distribution, and Risk Index per ADR-0002."""
        ddi_prob = np.asarray(self.predict_proba(p_xgb, p_gnn), dtype=np.float64)
        sev_probs = self.predict_severity_proba(sev_xgb, sev_gnn)
        risk_index = np.asarray(_compute_risk_index_core(ddi_prob, sev_probs), dtype=np.float64)
        return ddi_prob, sev_probs, risk_index

    def to_dict(self) -> dict[str, Any]:
        """Serialize ensemble parameters to a JSON-compatible dictionary."""
        return {
            "alpha": self.alpha,
            "best_val_auprc": self.best_val_auprc_,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HybridEnsembleScorer:
        """Restore a HybridEnsembleScorer from a serialized dictionary."""
        scorer = cls(alpha=float(payload["alpha"]))
        best_ap = payload.get("best_val_auprc")
        scorer.best_val_auprc_ = None if best_ap is None else float(best_ap)
        return scorer
