"""Symmetric ECFP4 molecular features, physicochemical descriptors, and PyG graphs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Final

import numpy as np
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, Descriptors, Lipinski
from torch_geometric.data import Data

try:
    from rdkit.Chem import rdFingerprintGenerator
except ImportError:  # pragma: no cover - fallback for older RDKit builds
    rdFingerprintGenerator = None  # type: ignore[assignment]

MORGAN_RADIUS: Final[int] = 2
MORGAN_NBITS: Final[int] = 2048
DESCRIPTOR_NAMES: Final[tuple[str, ...]] = ("MW", "LogP", "TPSA", "HBD", "HBA")
ATOM_FEATURE_DIM: Final[int] = 31
BOND_FEATURE_DIM: Final[int] = 6
PAIR_FEATURE_DIM: Final[int] = MORGAN_NBITS * 3 + 1 + len(DESCRIPTOR_NAMES) * 2

_ATOMIC_NUMBERS: Final[tuple[int, ...]] = (6, 7, 8, 9, 15, 16, 17, 35, 53)
_DEGREES: Final[tuple[int, ...]] = (0, 1, 2, 3, 4, 5)
_HYBRIDIZATIONS: Final[tuple[Chem.rdchem.HybridizationType, ...]] = (
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
)
_CHIRAL_TAGS: Final[tuple[Chem.rdchem.ChiralType, ...]] = (
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
)
_BOND_TYPES: Final[tuple[Chem.rdchem.BondType, ...]] = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)


@dataclass
class DrugFeatures:
    """Canonical molecular representation for tabular pair featurization and explainability."""

    canonical_smiles: str
    fingerprint: np.ndarray
    descriptors: np.ndarray
    bit_info: dict[int, list[tuple[int, int]]]


def sanitize_smiles(smiles: str) -> str | None:
    """Validate, strip salt/counterion fragments, and canonicalize a SMILES string.

    Returns ``None`` on invalid or empty SMILES without raising.
    """
    if not isinstance(smiles, str):
        return None
    cleaned = smiles.strip()
    if not cleaned:
        return None
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(cleaned)
            if mol is None or mol.GetNumAtoms() == 0:
                return None
            frags = Chem.GetMolFrags(mol, asMols=True)
            if len(frags) > 1:
                mol = max(
                    frags,
                    key=lambda frag: (
                        frag.GetNumHeavyAtoms(),
                        frag.GetNumAtoms(),
                        Chem.MolToSmiles(frag, canonical=True),
                    ),
                )
            return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


@lru_cache(maxsize=8)
def _get_morgan_generator(radius: int, n_bits: int) -> object | None:
    """Return a cached RDKit MorganGenerator when available."""
    if rdFingerprintGenerator is None:
        return None
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def _compute_morgan_fingerprint(
    mol: Chem.Mol,
    radius: int,
    n_bits: int,
) -> tuple[np.ndarray, dict[int, list[tuple[int, int]]]]:
    """Compute binary Morgan ECFP fingerprint and normalized bitInfo map."""
    generator = _get_morgan_generator(radius, n_bits)
    if generator is not None and rdFingerprintGenerator is not None:
        additional_output = rdFingerprintGenerator.AdditionalOutput()
        additional_output.CollectBitInfoMap()
        fp_uint8 = generator.GetFingerprintAsNumPy(mol, additionalOutput=additional_output)
        fp = np.asarray(fp_uint8, dtype=np.float32)
        raw_bit_info = additional_output.GetBitInfoMap()
    else:  # pragma: no cover - fallback for older RDKit builds
        raw_bit_info = {}
        bit_vect = AllChem.GetMorganFingerprintAsBitVect(
            mol,
            radius,
            nBits=n_bits,
            bitInfo=raw_bit_info,
        )
        fp = np.zeros((n_bits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(bit_vect, fp)

    bit_info: dict[int, list[tuple[int, int]]] = {
        int(bit): [(int(atom_idx), int(rad)) for atom_idx, rad in pairs]
        for bit, pairs in raw_bit_info.items()
    }
    return fp, bit_info


def _compute_descriptors(mol: Chem.Mol) -> np.ndarray:
    """Compute the 5 physicochemical RDKit descriptors matching DESCRIPTOR_NAMES."""
    return np.array(
        [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Lipinski.NumHDonors(mol),
            Lipinski.NumHAcceptors(mol),
        ],
        dtype=np.float32,
    )


def compute_drug_features(
    smiles: str,
    radius: int = MORGAN_RADIUS,
    n_bits: int = MORGAN_NBITS,
) -> DrugFeatures:
    """Compute Morgan ECFP fingerprint, bit provenance, and 5 descriptors for a SMILES string."""
    canonical = sanitize_smiles(smiles)
    if canonical is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    fingerprint, bit_info = _compute_morgan_fingerprint(mol, radius=radius, n_bits=n_bits)
    descriptors = _compute_descriptors(mol)
    return DrugFeatures(
        canonical_smiles=canonical,
        fingerprint=fingerprint,
        descriptors=descriptors,
        bit_info=bit_info,
    )


def tanimoto_similarity(fp_a: np.ndarray, fp_b: np.ndarray) -> float:
    """Compute exact symmetric Tanimoto similarity in [0.0, 1.0] (0.0 if both zero)."""
    arr_a = np.asarray(fp_a)
    arr_b = np.asarray(fp_b)
    if arr_a.shape != arr_b.shape:
        raise ValueError(
            f"Fingerprint shapes must match, got {arr_a.shape} and {arr_b.shape}."
        )
    bits_a = arr_a > 0
    bits_b = arr_b > 0
    union = int(np.count_nonzero(bits_a | bits_b))
    if union == 0:
        return 0.0
    intersection = int(np.count_nonzero(bits_a & bits_b))
    return float(intersection / union)


def combine_pair_features(feat_a: DrugFeatures, feat_b: DrugFeatures) -> np.ndarray:
    """Combine two DrugFeatures into a strictly order-invariant (6155,) float32 vector."""
    fp_a = np.asarray(feat_a.fingerprint, dtype=np.float32)
    fp_b = np.asarray(feat_b.fingerprint, dtype=np.float32)
    desc_a = np.asarray(feat_a.descriptors, dtype=np.float32)
    desc_b = np.asarray(feat_b.descriptors, dtype=np.float32)

    if fp_a.shape != fp_b.shape:
        raise ValueError(
            f"Fingerprint shapes must match, got {fp_a.shape} and {fp_b.shape}."
        )
    if desc_a.shape != desc_b.shape:
        raise ValueError(
            f"Descriptor shapes must match, got {desc_a.shape} and {desc_b.shape}."
        )

    tanimoto = np.array([tanimoto_similarity(fp_a, fp_b)], dtype=np.float32)
    return np.concatenate(
        (
            fp_a + fp_b,
            np.abs(fp_a - fp_b),
            fp_a * fp_b,
            tanimoto,
            desc_a + desc_b,
            np.abs(desc_a - desc_b),
        )
    ).astype(np.float32, copy=False)


def feature_index_to_morgan_bit(
    feature_idx: int,
    n_bits: int = MORGAN_NBITS,
) -> tuple[int, str] | None:
    """Map a pair feature index in [0, 3*n_bits) back to (bit_idx, block_name)."""
    if feature_idx < 0 or feature_idx >= 3 * n_bits:
        return None
    if feature_idx < n_bits:
        return (feature_idx, "sum")
    if feature_idx < 2 * n_bits:
        return (feature_idx - n_bits, "abs_diff")
    return (feature_idx - 2 * n_bits, "prod")


def featurize_pair(smiles_a: str, smiles_b: str) -> np.ndarray:
    """Featurize an unordered pair of SMILES into a strictly symmetric (6155,) float32 vector."""
    feat_a = compute_drug_features(smiles_a)
    feat_b = compute_drug_features(smiles_b)
    return combine_pair_features(feat_a, feat_b)


def featurize_pairs_batch(
    pairs: list[tuple[str, str]],
    feature_cache: dict[str, DrugFeatures] | None = None,
) -> np.ndarray:
    """Featurize a batch of SMILES pairs into an (N, 6155) float32 matrix using caching."""
    if not pairs:
        return np.empty((0, PAIR_FEATURE_DIM), dtype=np.float32)

    cache = feature_cache if feature_cache is not None else {}

    def _get_or_compute(smiles: str) -> DrugFeatures:
        cached = cache.get(smiles)
        if cached is not None:
            return cached
        feat = compute_drug_features(smiles)
        cache[smiles] = feat
        if feat.canonical_smiles != smiles:
            cache.setdefault(feat.canonical_smiles, feat)
        return feat

    first_a, first_b = pairs[0]
    first_vec = combine_pair_features(_get_or_compute(first_a), _get_or_compute(first_b))
    out = np.empty((len(pairs), first_vec.shape[0]), dtype=np.float32)
    out[0] = first_vec

    for idx in range(1, len(pairs)):
        smiles_a, smiles_b = pairs[idx]
        out[idx] = combine_pair_features(_get_or_compute(smiles_a), _get_or_compute(smiles_b))

    return out


def _one_hot_with_other(value: object, choices: tuple[object, ...]) -> list[float]:
    vec = [0.0] * (len(choices) + 1)
    try:
        idx = choices.index(value)
    except ValueError:
        idx = len(choices)
    vec[idx] = 1.0
    return vec


def _one_hot_exact(value: object, choices: tuple[object, ...]) -> list[float]:
    return [1.0 if value == choice else 0.0 for choice in choices]


def _atom_features(atom: Chem.Atom) -> list[float]:
    return (
        _one_hot_with_other(atom.GetAtomicNum(), _ATOMIC_NUMBERS)
        + _one_hot_with_other(atom.GetDegree(), _DEGREES)
        + [float(atom.GetFormalCharge())]
        + _one_hot_with_other(atom.GetHybridization(), _HYBRIDIZATIONS)
        + [1.0 if atom.GetIsAromatic() else 0.0]
        + _one_hot_with_other(atom.GetChiralTag(), _CHIRAL_TAGS)
        + [float(atom.GetTotalNumHs())]
        + [1.0 if atom.IsInRing() else 0.0]
    )


def _bond_features(bond: Chem.Bond) -> list[float]:
    return (
        _one_hot_exact(bond.GetBondType(), _BOND_TYPES)
        + [1.0 if bond.GetIsConjugated() else 0.0]
        + [1.0 if bond.IsInRing() else 0.0]
    )


def smiles_to_pyg_data(smiles: str) -> Data:
    """Convert a SMILES string into an undirected PyTorch Geometric molecular graph."""
    canonical = sanitize_smiles(smiles)
    if canonical is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")

    node_feats = [_atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(node_feats, dtype=torch.float32)

    edges: list[tuple[int, int]] = []
    edge_feats: list[list[float]] = []
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        feat = _bond_features(bond)
        edges.append((u, v))
        edge_feats.append(feat)
        edges.append((v, u))
        edge_feats.append(feat)

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_feats, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, BOND_FEATURE_DIM), dtype=torch.float32)

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        num_nodes=mol.GetNumAtoms(),
    )
