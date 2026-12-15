"""Unit and integration tests for Siamese GIN/GATv2 GNN models and hybrid scorer."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from rdkit import Chem
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from src import SEVERITY_LABELS, SEVERITY_WEIGHTS
from src.features import ATOM_FEATURE_DIM, BOND_FEATURE_DIM, smiles_to_pyg_data
from src.models_gnn import (
    HybridEnsembleScorer,
    MultiTaskDDILoss,
    PairGraphDataset,
    SharedMolecularEncoder,
    SiameseMolecularGNN,
    build_graph_cache,
    collate_pair_graphs,
    load_gnn_checkpoint,
    predict_loader,
    save_gnn_checkpoint,
    set_global_seed,
    train_siamese_gnn,
)

# Real clinical drug SMILES (salt-free canonical forms) for realistic graph tests
DRUG_SMILES: dict[str, str] = {
    "warfarin": "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "ibuprofen": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "acetaminophen": "CC(=O)Nc1ccc(O)cc1",
    "metformin": "CN(C)C(=N)NC(=N)N",
    "atorvastatin": "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O",
    "omeprazole": "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
    "clopidogrel": "COC(=O)C(c1ccccc1Cl)N1CCc2sccc2C1",
}


def test_set_global_seed_reproducibility() -> None:
    """Seeding with SEED=42 yields identical RNG streams and model outputs."""
    set_global_seed(42)
    r1 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    model1 = SiameseMolecularGNN(backbone="gin", hidden_dim=32, embed_dim=32, num_layers=2)
    out1 = model1.predict_pair_smiles(DRUG_SMILES["warfarin"], DRUG_SMILES["aspirin"])

    set_global_seed(42)
    r2 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    model2 = SiameseMolecularGNN(backbone="gin", hidden_dim=32, embed_dim=32, num_layers=2)
    out2 = model2.predict_pair_smiles(DRUG_SMILES["warfarin"], DRUG_SMILES["aspirin"])

    assert r1 == r2
    assert abs(out1["ddi_prob"] - out2["ddi_prob"]) < 1e-7
    assert abs(out1["risk_index"] - out2["risk_index"]) < 1e-7


def test_pair_graph_dataset_reuses_cache_and_collates_cleanly() -> None:
    """PairGraphDataset reuses cached PyG Data objects without rebuilding per pair."""
    cache = build_graph_cache(DRUG_SMILES)
    assert set(cache.keys()) == set(DRUG_SMILES.keys())
    for graph in cache.values():
        assert graph.x.shape[1] == ATOM_FEATURE_DIM
        assert graph.edge_attr.shape[1] == BOND_FEATURE_DIM

    pairs = [
        ("warfarin", "aspirin"),
        ("warfarin", "ibuprofen"),
        ("metformin", "acetaminophen"),
    ]
    y_bin = [1.0, 1.0, 0.0]
    y_sev = [2, 1, -1]
    ds = PairGraphDataset(pairs=pairs, graph_cache=cache, y_bin=y_bin, y_sev=y_sev)
    assert len(ds) == 3

    g_a0, g_b0, yb0, ys0 = ds[0]
    g_a1, _, _, _ = ds[1]
    assert g_a0 is cache["warfarin"]
    assert g_a1 is cache["warfarin"]
    assert g_b0 is cache["aspirin"]
    assert yb0 == 1.0
    assert ys0 == 2

    batch_a, batch_b, yb, ys = collate_pair_graphs([ds[0], ds[1], ds[2]])
    assert isinstance(batch_a, Batch)
    assert isinstance(batch_b, Batch)
    assert batch_a.num_graphs == 3
    assert batch_b.num_graphs == 3
    assert yb.shape == (3,) and yb.dtype == torch.float32
    assert ys.shape == (3,) and ys.dtype == torch.long
    assert ys.tolist() == [2, 1, -1]


def test_pair_graph_dataset_validates_inputs() -> None:
    """PairGraphDataset raises clear errors on missing cache keys or mismatched lengths."""
    cache = build_graph_cache({"warfarin": DRUG_SMILES["warfarin"]})
    with pytest.raises(KeyError):
        PairGraphDataset([("warfarin", "unknown_drug")], cache, [1.0], [2])

    with pytest.raises(ValueError):
        PairGraphDataset([("warfarin", "warfarin")], cache, [1.0, 0.0], [2])


@pytest.mark.parametrize("backbone", ["gin", "gatv2"])
def test_siamese_gnn_strict_order_invariance_batched_and_single(
    backbone: str,
) -> None:
    """Both GIN and GATv2 backbones enforce |f(A, B) - f(B, A)| < 1e-5 for all outputs."""
    set_global_seed(42)
    model = SiameseMolecularGNN(
        backbone=backbone,  # type: ignore[arg-type]
        hidden_dim=32,
        embed_dim=32,
        num_layers=3,
        heads=4,
        dropout=0.2,
    )
    model.eval()

    cache = build_graph_cache(DRUG_SMILES)
    pairs_ab = [
        ("warfarin", "aspirin"),
        ("clopidogrel", "omeprazole"),
        ("atorvastatin", "metformin"),
    ]
    batch_a = Batch.from_data_list([cache[a] for a, _ in pairs_ab])
    batch_b = Batch.from_data_list([cache[b] for _, b in pairs_ab])

    with torch.no_grad():
        out_ab = model(batch_a, batch_b)
        out_ba = model(batch_b, batch_a)

    assert out_ab["ddi_logit"].shape == (3,)
    assert out_ab["severity_logits"].shape == (3, 3)

    ddi_diff = torch.max(torch.abs(out_ab["ddi_logit"] - out_ba["ddi_logit"])).item()
    sev_diff = torch.max(torch.abs(out_ab["severity_logits"] - out_ba["severity_logits"])).item()
    assert ddi_diff < 1e-5
    assert sev_diff < 1e-5

    pred_ab = model.predict_pair_smiles(DRUG_SMILES["warfarin"], DRUG_SMILES["aspirin"])
    pred_ba = model.predict_pair_smiles(DRUG_SMILES["aspirin"], DRUG_SMILES["warfarin"])
    assert abs(pred_ab["ddi_prob"] - pred_ba["ddi_prob"]) < 1e-6
    assert abs(pred_ab["risk_index"] - pred_ba["risk_index"]) < 1e-6
    for label in SEVERITY_LABELS:
        assert abs(pred_ab["severity_probs"][label] - pred_ba["severity_probs"][label]) < 1e-6

    # Verify Risk Index matches GLOSSARY.md formula exactly
    expected_sev_weight = sum(
        w * pred_ab["severity_probs"][lbl]
        for w, lbl in zip(SEVERITY_WEIGHTS, SEVERITY_LABELS, strict=True)
    )
    expected_risk = pred_ab["ddi_prob"] * expected_sev_weight
    assert abs(pred_ab["risk_index"] - expected_risk) < 1e-6


@pytest.mark.parametrize("backbone", ["gin", "gatv2"])
def test_siamese_gnn_handles_zero_edge_single_atom_molecule(backbone: str) -> None:
    """Single-atom molecules (0 bonds) run cleanly with finite, symmetric predictions."""
    set_global_seed(42)
    model = SiameseMolecularGNN(
        backbone=backbone,  # type: ignore[arg-type]
        hidden_dim=32,
        embed_dim=32,
        num_layers=3,
        heads=4,
    )
    model.eval()

    pred_ab = model.predict_pair_smiles(
        "C",
        DRUG_SMILES["aspirin"],
        return_attention=(backbone == "gatv2"),
    )
    pred_ba = model.predict_pair_smiles(
        DRUG_SMILES["aspirin"],
        "C",
        return_attention=(backbone == "gatv2"),
    )

    assert np.isfinite(pred_ab["ddi_prob"])
    assert np.isfinite(pred_ab["risk_index"])
    assert abs(pred_ab["ddi_prob"] - pred_ba["ddi_prob"]) < 1e-6
    if backbone == "gatv2":
        assert pred_ab["atom_scores_a"].shape == (1,)
        assert np.allclose(pred_ab["atom_scores_a"], [1.0], atol=1e-5)


def test_gatv2_return_attention_matches_rdkit_atom_counts_and_swaps_cleanly() -> None:
    """GATv2 return_attention=True extracts per-node normalized weights aligned with RDKit atoms."""
    set_global_seed(42)
    model = SiameseMolecularGNN(
        backbone="gatv2",
        hidden_dim=32,
        embed_dim=32,
        num_layers=3,
        heads=4,
    )
    model.eval()

    smiles_a = DRUG_SMILES["warfarin"]
    smiles_b = DRUG_SMILES["aspirin"]
    n_atoms_a = Chem.MolFromSmiles(smiles_a).GetNumAtoms()
    n_atoms_b = Chem.MolFromSmiles(smiles_b).GetNumAtoms()

    batch_a = Batch.from_data_list([smiles_to_pyg_data(smiles_a)])
    batch_b = Batch.from_data_list([smiles_to_pyg_data(smiles_b)])

    with torch.no_grad():
        out_ab = model(batch_a, batch_b, return_attention=True)
        out_ba = model(batch_b, batch_a, return_attention=True)

    assert "attn_a" in out_ab and "attn_b" in out_ab
    assert out_ab["attn_a"].shape == (n_atoms_a,)
    assert out_ab["attn_b"].shape == (n_atoms_b,)
    assert torch.all(torch.isfinite(out_ab["attn_a"]))
    assert torch.all(out_ab["attn_a"] >= 0.0)
    assert abs(float(out_ab["attn_a"].sum().item()) - 1.0) < 1e-5
    assert abs(float(out_ab["attn_b"].sum().item()) - 1.0) < 1e-5

    # Swapping input order swaps attention maps identically
    assert torch.allclose(out_ab["attn_a"], out_ba["attn_b"], atol=1e-6)
    assert torch.allclose(out_ab["attn_b"], out_ba["attn_a"], atol=1e-6)

    # Attention scores across non-identical atoms in warfarin should carry non-trivial variation
    assert float(out_ab["attn_a"].std().item()) > 1e-5

    # Convenience inference API returns numpy arrays aligned with RDKit atom indices
    pred = model.predict_pair_smiles(smiles_a, smiles_b, return_attention=True)
    assert isinstance(pred["atom_scores_a"], np.ndarray)
    assert isinstance(pred["atom_scores_b"], np.ndarray)
    assert pred["atom_scores_a"].shape == (n_atoms_a,)
    assert pred["atom_scores_b"].shape == (n_atoms_b,)
    assert np.allclose(pred["atom_scores_a"], out_ab["attn_a"].numpy(), atol=1e-6)


def test_gatv2_batched_attention_normalizes_each_graph_independently() -> None:
    """In a multi-graph batch, each graph's GATv2 attention scores sum to 1 independently."""
    set_global_seed(42)
    encoder = SharedMolecularEncoder(backbone="gatv2", hidden_dim=32, embed_dim=32, heads=4)
    encoder.eval()

    g1 = smiles_to_pyg_data(DRUG_SMILES["warfarin"])
    g2 = smiles_to_pyg_data(DRUG_SMILES["aspirin"])
    batch = Batch.from_data_list([g1, g2])

    with torch.no_grad():
        emb, attn = encoder(batch, return_attention=True)
        _, attn_single_1 = encoder(Batch.from_data_list([g1]), return_attention=True)

    assert emb.shape == (2, 32)
    assert attn is not None and attn_single_1 is not None
    assert attn.shape == (g1.num_nodes + g2.num_nodes,)
    assert abs(float(attn[: g1.num_nodes].sum().item()) - 1.0) < 1e-5
    assert abs(float(attn[g1.num_nodes :].sum().item()) - 1.0) < 1e-5
    # Graph 1 attention in batch matches standalone Graph 1 (no cross-graph leakage!)
    assert torch.allclose(attn[: g1.num_nodes], attn_single_1, atol=1e-5)


def test_multitask_ddi_loss_masks_negative_rows_and_backpropagates() -> None:
    """MultiTaskDDILoss masks y_sev == -1 rows cleanly (even all-negative) and propagates grads."""
    set_global_seed(42)
    criterion = MultiTaskDDILoss(
        pos_weight=2.0,
        severity_class_weights=[1.5, 1.0, 2.0],
        severity_weight=0.5,
        focal_gamma=1.0,
    )

    # 1. Mixed batch: perturbing severity_logits on negative rows must not change loss
    ddi_logit = torch.tensor([0.5, -0.4, 1.2, -1.0], requires_grad=True)
    sev_logits = torch.tensor(
        [[0.2, 0.5, -0.1], [5.0, -5.0, 2.0], [-0.3, 0.1, 0.8], [-9.0, 9.0, 0.0]],
        requires_grad=True,
    )
    y_bin = torch.tensor([1.0, 0.0, 1.0, 0.0])
    y_sev = torch.tensor([2, -1, 0, -1], dtype=torch.long)

    loss_mixed = criterion(ddi_logit, sev_logits, y_bin, y_sev)
    assert torch.isfinite(loss_mixed)
    loss_mixed.backward()
    assert sev_logits.grad is not None
    # Negative rows (indices 1 and 3) receive strictly zero severity gradient
    assert torch.all(sev_logits.grad[1] == 0.0)
    assert torch.all(sev_logits.grad[3] == 0.0)
    # Positive rows (indices 0 and 2) receive non-zero severity gradient
    assert torch.any(sev_logits.grad[0] != 0.0)
    assert torch.any(sev_logits.grad[2] != 0.0)

    # 2. All-negative batch: zero NaNs and non-zero gradients into GNN encoder weights
    model = SiameseMolecularGNN(backbone="gin", hidden_dim=32, embed_dim=32, num_layers=2)
    model.train()
    cache = build_graph_cache(DRUG_SMILES)
    batch_a = Batch.from_data_list([cache["warfarin"], cache["ibuprofen"]])
    batch_b = Batch.from_data_list([cache["metformin"], cache["acetaminophen"]])

    out = model(batch_a, batch_b)
    all_neg_bin = torch.zeros(2, dtype=torch.float32)
    all_neg_sev = torch.full((2,), -1, dtype=torch.long)

    loss_neg = criterion(out["ddi_logit"], out["severity_logits"], all_neg_bin, all_neg_sev)
    assert torch.isfinite(loss_neg)
    loss_neg.backward()

    encoder_grad_norm = sum(
        float(p.grad.norm().item())
        for p in model.encoder.parameters()
        if p.grad is not None
    )
    assert encoder_grad_norm > 0.0


@pytest.mark.parametrize("backbone", ["gin", "gatv2"])
def test_train_siamese_gnn_and_checkpoint_roundtrip(backbone: str, tmp_path: Path) -> None:
    """2-epoch CPU training + checkpoint save/load round-trip produces identical predictions."""
    set_global_seed(42)
    cache = build_graph_cache(DRUG_SMILES)

    train_pairs = [
        ("warfarin", "aspirin"),
        ("warfarin", "ibuprofen"),
        ("clopidogrel", "omeprazole"),
        ("atorvastatin", "clopidogrel"),
        ("metformin", "acetaminophen"),
        ("metformin", "omeprazole"),
        ("acetaminophen", "atorvastatin"),
        ("ibuprofen", "metformin"),
    ]
    train_y_bin = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    train_y_sev = [2, 2, 1, 0, -1, -1, -1, -1]

    val_pairs = [
        ("warfarin", "clopidogrel"),
        ("aspirin", "ibuprofen"),
        ("metformin", "atorvastatin"),
        ("acetaminophen", "omeprazole"),
    ]
    val_y_bin = [1.0, 1.0, 0.0, 0.0]
    val_y_sev = [2, 1, -1, -1]

    train_ds = PairGraphDataset(train_pairs, cache, train_y_bin, train_y_sev)
    val_ds = PairGraphDataset(val_pairs, cache, val_y_bin, val_y_sev)

    model = SiameseMolecularGNN(
        backbone=backbone,  # type: ignore[arg-type]
        hidden_dim=32,
        embed_dim=32,
        num_layers=2,
        heads=4,
        dropout=0.1,
    )
    ckpt_path = tmp_path / f"siamese_{backbone}.pt"

    summary = train_siamese_gnn(
        model,
        train_ds,
        val_ds,
        epochs=2,
        batch_size=4,
        lr=1e-3,
        patience=5,
        device="cpu",
        use_amp=False,
        checkpoint_path=ckpt_path,
        seed=42,
    )

    assert len(summary["history"]) == 2
    assert 0.0 <= summary["best_val_auprc"] <= 1.0
    assert ckpt_path.exists()

    # Verify explicit save/load checkpoint round-trip matches in-memory best model exactly
    explicit_ckpt = tmp_path / f"explicit_{backbone}.pt"
    save_gnn_checkpoint(model, explicit_ckpt, metadata={"backbone": backbone, "test": True})
    loaded = load_gnn_checkpoint(explicit_ckpt, device="cpu")
    assert loaded.backbone == backbone
    assert loaded.checkpoint_metadata["test"] is True

    pred_orig = model.predict_pair_smiles(
        DRUG_SMILES["warfarin"],
        DRUG_SMILES["aspirin"],
        return_attention=(backbone == "gatv2"),
    )
    pred_loaded = loaded.predict_pair_smiles(
        DRUG_SMILES["warfarin"],
        DRUG_SMILES["aspirin"],
        return_attention=(backbone == "gatv2"),
    )
    assert abs(pred_orig["ddi_prob"] - pred_loaded["ddi_prob"]) < 1e-6
    assert abs(pred_orig["risk_index"] - pred_loaded["risk_index"]) < 1e-6
    for lbl in SEVERITY_LABELS:
        assert abs(pred_orig["severity_probs"][lbl] - pred_loaded["severity_probs"][lbl]) < 1e-6
    if backbone == "gatv2":
        assert np.allclose(pred_orig["atom_scores_a"], pred_loaded["atom_scores_a"], atol=1e-6)

    # Verify predict_loader helper returns calibrated arrays
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, collate_fn=collate_pair_graphs)
    preds = predict_loader(loaded, val_loader, device="cpu")
    assert preds["ddi_probs"].shape == (4,)
    assert preds["severity_probs"].shape == (4, 3)
    assert preds["risk_index"].shape == (4,)
    assert np.all((preds["ddi_probs"] >= 0.0) & (preds["ddi_probs"] <= 1.0))


def test_hybrid_ensemble_scorer_fits_optimal_alpha_and_blends() -> None:
    """HybridEnsembleScorer selects optimal alpha via validation AUPRC grid search."""
    y_val = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)

    # Case 1: XGB is strong, GNN is inverted/noisy -> alpha should favor XGB (> 0.7)
    p_xgb_strong = np.array([0.95, 0.85, 0.80, 0.75, 0.20, 0.15, 0.10, 0.05])
    p_gnn_noisy = np.array([0.10, 0.20, 0.30, 0.40, 0.90, 0.80, 0.70, 0.60])
    scorer_xgb = HybridEnsembleScorer()
    alpha_xgb = scorer_xgb.fit_alpha(p_xgb_strong, p_gnn_noisy, y_val)
    assert alpha_xgb >= 0.7

    # Case 2: GNN is strong, XGB is noisy -> alpha should favor GNN (< 0.3)
    scorer_gnn = HybridEnsembleScorer()
    alpha_gnn = scorer_gnn.fit_alpha(p_gnn_noisy, p_xgb_strong, y_val)
    assert alpha_gnn <= 0.3

    # Case 3: Complementary models where blend outperforms both individually
    p_xgb_comp = np.array([0.95, 0.90, 0.30, 0.25, 0.60, 0.10, 0.05, 0.02])
    p_gnn_comp = np.array([0.30, 0.25, 0.95, 0.90, 0.05, 0.60, 0.10, 0.02])
    ap_xgb = float(average_precision_score(y_val, p_xgb_comp))
    ap_gnn = float(average_precision_score(y_val, p_gnn_comp))

    scorer_blend = HybridEnsembleScorer()
    alpha_blend = scorer_blend.fit_alpha(p_xgb_comp, p_gnn_comp, y_val)
    blended = scorer_blend.predict_proba(p_xgb_comp, p_gnn_comp)
    assert isinstance(blended, np.ndarray)
    ap_blend = float(average_precision_score(y_val, blended))

    assert 0.1 <= alpha_blend <= 0.9
    assert ap_blend > max(ap_xgb, ap_gnn)
    assert scorer_blend.best_val_auprc_ is not None
    assert abs(scorer_blend.best_val_auprc_ - ap_blend) < 1e-6

    # Scalar prediction and dict serialization round-trip
    scalar_pred = scorer_blend.predict_proba(0.8, 0.4)
    assert isinstance(scalar_pred, float)
    assert abs(scalar_pred - (alpha_blend * 0.8 + (1.0 - alpha_blend) * 0.4)) < 1e-6

    restored = HybridEnsembleScorer.from_dict(scorer_blend.to_dict())
    assert abs(restored.alpha - scorer_blend.alpha) < 1e-12
