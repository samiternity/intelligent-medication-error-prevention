"""RDKit 2D substructure explainability for TreeSHAP and GATv2 attention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
import shap
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from src.features import (
    PAIR_FEATURE_DIM,
    DrugFeatures,
    combine_pair_features,
    compute_drug_features,
    feature_index_to_morgan_bit,
    sanitize_smiles,
)

# Soft clinical amber-to-crimson RGB endpoints for readable molecular highlighting
_COLOR_LOW_AMBER: tuple[float, float, float] = (0.99, 0.87, 0.58)
_COLOR_MID_AMBER: tuple[float, float, float] = (0.96, 0.62, 0.26)
_COLOR_HIGH_CRIMSON: tuple[float, float, float] = (0.88, 0.26, 0.28)

_SHAP_EXPLAINER_CACHE: WeakKeyDictionary[Any, shap.TreeExplainer] = WeakKeyDictionary()


@dataclass
class SubstructureAttribution:
    """Atom- and Morgan-bit-level attribution payload with rendered 2D SVG for one drug."""

    drug_name: str
    canonical_smiles: str
    atom_weights: dict[int, float]
    top_bits: list[tuple[int, float]]
    svg: str
    method: str


@dataclass
class PairExplanation:
    """Side-by-side substructure attribution explanation for an unordered Drug Pair."""

    drug_a: SubstructureAttribution
    drug_b: SubstructureAttribution
    method: str


def _weight_to_clinical_rgb(intensity: float) -> tuple[float, float, float]:
    """Map normalized positive intensity in [0, 1] to a soft clinical amber-to-crimson RGB."""
    t = float(min(1.0, max(0.0, intensity)))
    if t <= 0.5:
        local = t * 2.0
        start, end = _COLOR_LOW_AMBER, _COLOR_MID_AMBER
    else:
        local = (t - 0.5) * 2.0
        start, end = _COLOR_MID_AMBER, _COLOR_HIGH_CRIMSON
    return (
        start[0] + (end[0] - start[0]) * local,
        start[1] + (end[1] - start[1]) * local,
        start[2] + (end[2] - start[2]) * local,
    )


def _parse_canonical_mol(smiles: str) -> tuple[str, Chem.Mol]:
    """Sanitize a SMILES string and return `(canonical_smiles, rdkit_mol)` or raise ValueError."""
    canonical = sanitize_smiles(smiles)
    if canonical is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return canonical, mol


def render_highlighted_svg(
    smiles: str,
    atom_weights: dict[int, float],
    width: int = 420,
    height: int = 280,
    top_k_atoms: int = 12,
) -> str:
    """Render a 2D RDKit molecular SVG highlighting atoms and bonds by positive attribution.

    Args:
        smiles: Input molecular SMILES string.
        atom_weights: Mapping from atom index to attribution weight (positive values highlighted).
        width: SVG canvas width in pixels.
        height: SVG canvas height in pixels.
        top_k_atoms: Maximum number of highest-weight positive atoms to highlight.

    Returns:
        Crisp SVG XML string.

    Raises:
        ValueError: If `smiles` cannot be parsed by RDKit.
    """
    _, mol = _parse_canonical_mol(smiles)
    num_atoms = mol.GetNumAtoms()

    positive_items: list[tuple[int, float]] = [
        (int(atom_idx), float(weight))
        for atom_idx, weight in atom_weights.items()
        if 0 <= int(atom_idx) < num_atoms
        and np.isfinite(float(weight))
        and float(weight) > 0.0
    ]
    positive_items.sort(key=lambda item: (-item[1], item[0]))
    if top_k_atoms > 0:
        selected_items = positive_items[:top_k_atoms]
    else:
        selected_items = []

    drawer = rdMolDraw2D.MolDraw2DSVG(int(width), int(height))
    draw_opts = drawer.drawOptions()
    draw_opts.clearBackground = True
    draw_opts.bondLineWidth = 2.0
    draw_opts.padding = 0.08

    if not selected_items:
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
        drawer.FinishDrawing()
        return drawer.GetDrawingText()

    max_weight = max(weight for _, weight in selected_items)
    norm_by_atom: dict[int, float] = {
        atom_idx: weight / max_weight for atom_idx, weight in selected_items
    }

    highlight_atoms = sorted(norm_by_atom.keys())
    highlight_atom_colors: dict[int, tuple[float, float, float]] = {
        atom_idx: _weight_to_clinical_rgb(norm_by_atom[atom_idx])
        for atom_idx in highlight_atoms
    }
    highlight_atom_radii: dict[int, float] = {
        atom_idx: 0.34 + 0.16 * norm_by_atom[atom_idx] for atom_idx in highlight_atoms
    }

    highlight_bonds: list[int] = []
    highlight_bond_colors: dict[int, tuple[float, float, float]] = {}
    for bond in mol.GetBonds():
        begin_idx = bond.GetBeginAtomIdx()
        end_idx = bond.GetEndAtomIdx()
        if begin_idx in norm_by_atom and end_idx in norm_by_atom:
            bond_idx = bond.GetIdx()
            bond_intensity = 0.5 * (norm_by_atom[begin_idx] + norm_by_atom[end_idx])
            highlight_bonds.append(bond_idx)
            highlight_bond_colors[bond_idx] = _weight_to_clinical_rgb(bond_intensity)

    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=highlight_atoms,
        highlightBonds=highlight_bonds,
        highlightAtomColors=highlight_atom_colors,
        highlightBondColors=highlight_bond_colors,
        highlightAtomRadii=highlight_atom_radii,
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _expand_bit_atoms(mol: Chem.Mol, bit_envs: list[tuple[int, int]]) -> set[int]:
    """Expand `(center_atom, radius)` Morgan environments into full substructure atom sets."""
    atoms: set[int] = set()
    num_atoms = mol.GetNumAtoms()
    for center_atom, radius in bit_envs:
        if not (0 <= center_atom < num_atoms):
            continue
        atoms.add(center_atom)
        if radius > 0:
            bond_ids = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, center_atom)
            for bond_id in bond_ids:
                bond = mol.GetBondWithIdx(bond_id)
                atoms.add(bond.GetBeginAtomIdx())
                atoms.add(bond.GetEndAtomIdx())
    return atoms


def _accumulate_atoms_from_bits(
    mol: Chem.Mol,
    bit_info: dict[int, list[tuple[int, int]]],
    top_bits: list[tuple[int, float]],
) -> dict[int, float]:
    """Distribute positive top-bit attribution mass across expanded RDKit atom environments."""
    atom_scores: dict[int, float] = {}
    for bit_idx, bit_weight in top_bits:
        envs = bit_info.get(bit_idx)
        if not envs:
            continue
        env_atoms = _expand_bit_atoms(mol, envs)
        if not env_atoms:
            continue
        per_atom = bit_weight / float(len(env_atoms))
        for atom_idx in env_atoms:
            atom_scores[atom_idx] = atom_scores.get(atom_idx, 0.0) + per_atom
    return {atom_idx: float(atom_scores[atom_idx]) for atom_idx in sorted(atom_scores)}


def map_feature_attributions_to_atoms(
    feature_attributions: np.ndarray,
    feat_a: DrugFeatures,
    feat_b: DrugFeatures,
    top_k_bits: int = 15,
) -> tuple[
    dict[int, float],
    dict[int, float],
    list[tuple[int, float]],
    list[tuple[int, float]],
]:
    """Map symmetric pair feature attributions back to Drug A and Drug B atom environments.

    Strictly order-invariant: swapping `(feat_a, feat_b)` swaps `(atoms_a, atoms_b)` and
    `(top_bits_a, top_bits_b)` identically.

    Args:
        feature_attributions: 1D attribution vector aligned with `combine_pair_features`.
        feat_a: `DrugFeatures` for Drug A.
        feat_b: `DrugFeatures` for Drug B.
        top_k_bits: Number of highest-attribution Morgan bits to project per molecule.

    Returns:
        Tuple `(atoms_a, atoms_b, top_bits_a, top_bits_b)` containing positive atom weight
        maps and ranked `(bit_idx, attribution_score)` lists for both molecules.
    """
    attrs = np.asarray(feature_attributions, dtype=np.float64).reshape(-1)
    n_bits = int(len(feat_a.fingerprint))
    if len(feat_b.fingerprint) != n_bits:
        raise ValueError(
            f"Fingerprint lengths must match, got {n_bits} and {len(feat_b.fingerprint)}."
        )

    if top_k_bits <= 0 or attrs.size == 0:
        return ({}, {}, [], [])

    _, mol_a = _parse_canonical_mol(feat_a.canonical_smiles)
    _, mol_b = _parse_canonical_mol(feat_b.canonical_smiles)

    bit_scores_a: dict[int, float] = {}
    bit_scores_b: dict[int, float] = {}

    limit = min(int(attrs.size), 3 * n_bits)
    for feat_idx in range(limit):
        val = float(attrs[feat_idx])
        if not np.isfinite(val) or val <= 0.0:
            continue
        mapped = feature_index_to_morgan_bit(feat_idx, n_bits=n_bits)
        if mapped is None:
            continue
        bit_idx, block_name = mapped
        has_a = bool(feat_a.bit_info.get(bit_idx))
        has_b = bool(feat_b.bit_info.get(bit_idx))

        if block_name == "prod":
            if has_a and has_b:
                half = 0.5 * val
                bit_scores_a[bit_idx] = bit_scores_a.get(bit_idx, 0.0) + half
                bit_scores_b[bit_idx] = bit_scores_b.get(bit_idx, 0.0) + half
        else:
            # "sum" and "abs_diff" blocks: symmetric allocation to whichever drug(s) hold the bit
            if has_a and has_b:
                half = 0.5 * val
                bit_scores_a[bit_idx] = bit_scores_a.get(bit_idx, 0.0) + half
                bit_scores_b[bit_idx] = bit_scores_b.get(bit_idx, 0.0) + half
            elif has_a:
                bit_scores_a[bit_idx] = bit_scores_a.get(bit_idx, 0.0) + val
            elif has_b:
                bit_scores_b[bit_idx] = bit_scores_b.get(bit_idx, 0.0) + val

    top_bits_a = sorted(bit_scores_a.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k_bits]
    top_bits_b = sorted(bit_scores_b.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k_bits]

    atoms_a = _accumulate_atoms_from_bits(mol_a, feat_a.bit_info, top_bits_a)
    atoms_b = _accumulate_atoms_from_bits(mol_b, feat_b.bit_info, top_bits_b)
    return (atoms_a, atoms_b, top_bits_a, top_bits_b)


def _get_tree_explainer(xgb_model: Any) -> shap.TreeExplainer:
    """Return a cached `shap.TreeExplainer` for `xgb_model` when weak-referenceable."""
    try:
        cached = _SHAP_EXPLAINER_CACHE.get(xgb_model)
        if cached is not None:
            return cached
        explainer = shap.TreeExplainer(xgb_model)
        _SHAP_EXPLAINER_CACHE[xgb_model] = explainer
        return explainer
    except TypeError:
        return shap.TreeExplainer(xgb_model)


def _extract_shap_vector(xgb_model: Any, x_row: np.ndarray) -> np.ndarray:
    """Compute a 1D TreeSHAP vector for a single `(1, D)` pair feature row."""
    explainer = _get_tree_explainer(xgb_model)
    raw_shap = explainer.shap_values(x_row)

    if isinstance(raw_shap, list):
        if len(raw_shap) == 2:
            return np.asarray(raw_shap[1], dtype=np.float64).reshape(-1)
        class_idx = _select_target_class(xgb_model, x_row, num_classes=len(raw_shap))
        return np.asarray(raw_shap[class_idx], dtype=np.float64).reshape(-1)

    arr = np.asarray(raw_shap, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return arr[0]
    if arr.ndim == 3:
        num_classes = arr.shape[2]
        class_idx = 1 if num_classes == 2 else _select_target_class(xgb_model, x_row, num_classes)
        return arr[0, :, class_idx]
    raise ValueError(f"Unsupported SHAP output shape: {arr.shape}")


def _select_target_class(xgb_model: Any, x_row: np.ndarray, num_classes: int) -> int:
    """Select the predicted severity class index for multiclass SHAP outputs."""
    if hasattr(xgb_model, "predict_proba"):
        probs = np.asarray(xgb_model.predict_proba(x_row), dtype=np.float64)
        if probs.ndim == 2 and probs.shape[1] == num_classes:
            return int(np.argmax(probs[0]))
    return num_classes - 1


def explain_pair_shap(
    xgb_model: Any,
    drug_a_name: str,
    smiles_a: str,
    drug_b_name: str,
    smiles_b: str,
    top_k_bits: int = 15,
    width: int = 420,
    height: int = 280,
    pair_vec: np.ndarray | None = None,
) -> PairExplanation:
    """Compute exact TreeSHAP substructure attributions and highlighted SVGs for a Drug Pair.

    Args:
        xgb_model: Fitted tree-based model compatible with `shap.TreeExplainer`
            (e.g., `XGBClassifier` trained on 6155-dim or 6395-dim symmetric pair vectors).
        drug_a_name: Display name for Drug A.
        smiles_a: SMILES string for Drug A.
        drug_b_name: Display name for Drug B.
        smiles_b: SMILES string for Drug B.
        top_k_bits: Number of top positive Morgan bits mapped to atoms per molecule.
        width: Rendered SVG width in pixels.
        height: Rendered SVG height in pixels.
        pair_vec: Optional precomputed 1D/2D pair feature vector (e.g., 6395-dim enriched
            features). When omitted, computes 6155-dim `combine_pair_features(feat_a, feat_b)`.

    Returns:
        Order-invariant `PairExplanation` with `"TreeSHAP"` attributions and SVGs.
    """
    feat_a = compute_drug_features(smiles_a)
    feat_b = compute_drug_features(smiles_b)
    if pair_vec is not None:
        x_row = np.asarray(pair_vec, dtype=np.float32).reshape(1, -1)
    else:
        x_row = combine_pair_features(feat_a, feat_b).reshape(1, -1)

    shap_vec = _extract_shap_vector(xgb_model, x_row)
    atoms_a, atoms_b, top_bits_a, top_bits_b = map_feature_attributions_to_atoms(
        shap_vec,
        feat_a,
        feat_b,
        top_k_bits=top_k_bits,
    )

    svg_a = render_highlighted_svg(
        feat_a.canonical_smiles,
        atoms_a,
        width=width,
        height=height,
    )
    svg_b = render_highlighted_svg(
        feat_b.canonical_smiles,
        atoms_b,
        width=width,
        height=height,
    )

    method = "TreeSHAP"
    return PairExplanation(
        drug_a=SubstructureAttribution(
            drug_name=drug_a_name,
            canonical_smiles=feat_a.canonical_smiles,
            atom_weights=atoms_a,
            top_bits=top_bits_a,
            svg=svg_a,
            method=method,
        ),
        drug_b=SubstructureAttribution(
            drug_name=drug_b_name,
            canonical_smiles=feat_b.canonical_smiles,
            atom_weights=atoms_b,
            top_bits=top_bits_b,
            svg=svg_b,
            method=method,
        ),
        method=method,
    )


def _normalize_atom_attention(
    drug_name: str,
    mol: Chem.Mol,
    atom_scores: np.ndarray,
) -> dict[int, float]:
    """Validate and min-max normalize node-level GNN attention scores to [0.0, 1.0]."""
    num_atoms = mol.GetNumAtoms()
    scores = np.asarray(atom_scores, dtype=np.float64).reshape(-1)
    if scores.size != num_atoms:
        raise ValueError(
            f"Expected {num_atoms} atom scores for {drug_name!r}, got {scores.size}."
        )
    if num_atoms == 0:
        return {}

    cleaned = np.where(np.isfinite(scores), scores, 0.0)
    min_val = float(np.min(cleaned))
    max_val = float(np.max(cleaned))
    if max_val > min_val:
        normalized = (cleaned - min_val) / (max_val - min_val)
    elif max_val > 0.0:
        normalized = np.ones_like(cleaned, dtype=np.float64)
    else:
        normalized = np.zeros_like(cleaned, dtype=np.float64)

    return {idx: float(normalized[idx]) for idx in range(num_atoms)}


def explain_pair_gnn_attention(
    drug_a_name: str,
    smiles_a: str,
    atom_scores_a: np.ndarray,
    drug_b_name: str,
    smiles_b: str,
    atom_scores_b: np.ndarray,
    width: int = 420,
    height: int = 280,
) -> PairExplanation:
    """Normalize GATv2 node-level attention scores to [0, 1] and render 2D SVGs.

    Args:
        drug_a_name: Display name for Drug A.
        smiles_a: SMILES string for Drug A.
        atom_scores_a: 1D array of attention scores aligned with Drug A's RDKit atoms.
        drug_b_name: Display name for Drug B.
        smiles_b: SMILES string for Drug B.
        atom_scores_b: 1D array of attention scores aligned with Drug B's RDKit atoms.
        width: Rendered SVG width in pixels.
        height: Rendered SVG height in pixels.

    Returns:
        `PairExplanation` with normalized `[0, 1]` atom weights and `"GATv2-Attention"` SVGs.
    """
    canonical_a, mol_a = _parse_canonical_mol(smiles_a)
    canonical_b, mol_b = _parse_canonical_mol(smiles_b)

    weights_a = _normalize_atom_attention(drug_a_name, mol_a, atom_scores_a)
    weights_b = _normalize_atom_attention(drug_b_name, mol_b, atom_scores_b)

    svg_a = render_highlighted_svg(canonical_a, weights_a, width=width, height=height)
    svg_b = render_highlighted_svg(canonical_b, weights_b, width=width, height=height)

    method = "GATv2-Attention"
    return PairExplanation(
        drug_a=SubstructureAttribution(
            drug_name=drug_a_name,
            canonical_smiles=canonical_a,
            atom_weights=weights_a,
            top_bits=[],
            svg=svg_a,
            method=method,
        ),
        drug_b=SubstructureAttribution(
            drug_name=drug_b_name,
            canonical_smiles=canonical_b,
            atom_weights=weights_b,
            top_bits=[],
            svg=svg_b,
            method=method,
        ),
        method=method,
    )


def render_pair_explanation_svgs(
    drug_a_name: str,
    smiles_a: str,
    drug_b_name: str,
    smiles_b: str,
    xgb_model: Any | None = None,
    atom_scores_a: np.ndarray | None = None,
    atom_scores_b: np.ndarray | None = None,
    top_k_bits: int = 15,
    width: int = 420,
    height: int = 280,
    pair_vec: np.ndarray | None = None,
) -> PairExplanation:
    """Unified explanation entry point supporting GATv2 attention, TreeSHAP, or ECFP4 fallback.

    Dispatches to:
    1. `explain_pair_gnn_attention` when both `atom_scores_a` and `atom_scores_b` are supplied.
    2. `explain_pair_shap` when `xgb_model` is supplied.
    3. Symmetric ECFP4 substructure overlap highlighting (`"Fingerprint-Overlap"`) otherwise,
       ensuring the UI always receives valid 2D SVGs.
    """
    if atom_scores_a is not None and atom_scores_b is not None:
        return explain_pair_gnn_attention(
            drug_a_name=drug_a_name,
            smiles_a=smiles_a,
            atom_scores_a=atom_scores_a,
            drug_b_name=drug_b_name,
            smiles_b=smiles_b,
            atom_scores_b=atom_scores_b,
            width=width,
            height=height,
        )

    if xgb_model is not None:
        return explain_pair_shap(
            xgb_model=xgb_model,
            drug_a_name=drug_a_name,
            smiles_a=smiles_a,
            drug_b_name=drug_b_name,
            smiles_b=smiles_b,
            top_k_bits=top_k_bits,
            width=width,
            height=height,
            pair_vec=pair_vec,
        )

    feat_a = compute_drug_features(smiles_a)
    feat_b = compute_drug_features(smiles_b)
    n_bits = len(feat_a.fingerprint)

    fallback_attrs = np.zeros((PAIR_FEATURE_DIM,), dtype=np.float32)
    shared_bits = feat_a.fingerprint * feat_b.fingerprint
    if float(np.sum(shared_bits)) > 0.0:
        fallback_attrs[2 * n_bits : 3 * n_bits] = shared_bits
    else:
        fallback_attrs[:n_bits] = 0.5 * (feat_a.fingerprint + feat_b.fingerprint)

    atoms_a, atoms_b, top_bits_a, top_bits_b = map_feature_attributions_to_atoms(
        fallback_attrs,
        feat_a,
        feat_b,
        top_k_bits=top_k_bits,
    )
    svg_a = render_highlighted_svg(feat_a.canonical_smiles, atoms_a, width=width, height=height)
    svg_b = render_highlighted_svg(feat_b.canonical_smiles, atoms_b, width=width, height=height)

    method = "Fingerprint-Overlap"
    return PairExplanation(
        drug_a=SubstructureAttribution(
            drug_name=drug_a_name,
            canonical_smiles=feat_a.canonical_smiles,
            atom_weights=atoms_a,
            top_bits=top_bits_a,
            svg=svg_a,
            method=method,
        ),
        drug_b=SubstructureAttribution(
            drug_name=drug_b_name,
            canonical_smiles=feat_b.canonical_smiles,
            atom_weights=atoms_b,
            top_bits=top_bits_b,
            svg=svg_b,
            method=method,
        ),
        method=method,
    )
