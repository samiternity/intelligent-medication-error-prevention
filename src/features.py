"""Symmetric ECFP4 molecular features, physicochemical descriptors, and PyG graphs."""

from __future__ import annotations

from collections.abc import Sequence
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
ATC_LEVEL1_LETTERS: Final[tuple[str, ...]] = (
    "A",
    "B",
    "C",
    "D",
    "G",
    "H",
    "J",
    "L",
    "M",
    "N",
    "P",
    "R",
    "S",
    "V",
)
_ATC_LEVEL1_INDEX: Final[dict[str, int]] = {
    letter: idx for idx, letter in enumerate(ATC_LEVEL1_LETTERS)
}
ATC_PAIR_FEATURE_DIM: Final[int] = len(ATC_LEVEL1_LETTERS) * 3 + 5
CHEMBERTA_PCA_DIM: Final[int] = 64
CHEMBERTA_PAIR_FEATURE_DIM: Final[int] = CHEMBERTA_PCA_DIM * 3 + 1
ENRICHED_PAIR_FEATURE_DIM: Final[int] = (
    PAIR_FEATURE_DIM + ATC_PAIR_FEATURE_DIM + CHEMBERTA_PAIR_FEATURE_DIM
)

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
    atc_codes: tuple[str, ...] = ()
    chemberta_emb: np.ndarray | None = None


_METAL_ATOMIC_NUMBERS: Final[frozenset[int]] = frozenset(
    {3, 11, 12, 13, 19, 20, 25, 26, 29, 30, 38, 47, 56, 78, 83}
)
_POLYVALENT_CATION_SYMBOLS: Final[dict[int, str]] = {
    12: "Mg2+",
    13: "Al3+",
    20: "Ca2+",
    26: "Fe2+/Fe3+",
    30: "Zn2+",
}


def is_inorganic_salt_or_metal(smiles: str) -> bool:
    """Return True if a SMILES represents an inorganic salt, electrolyte, or metal-ion therapy.

    Exempts multi-fragment ionic compounds containing a metal atom and no organic
    carbon skeleton (>=2 carbon atoms in any fragment), such as calcium carbonate
    (``[Ca+2].O=C([O-])[O-]``), magnesium hydroxide, or ferrous sulfate.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return False
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles.strip())
            if mol is None or mol.GetNumAtoms() == 0:
                return False
            has_metal = any(atom.GetAtomicNum() in _METAL_ATOMIC_NUMBERS for atom in mol.GetAtoms())
            if not has_metal:
                return False
            frags = Chem.GetMolFrags(mol, asMols=True)
            max_carbons = max(
                (sum(1 for a in frag.GetAtoms() if a.GetAtomicNum() == 6) for frag in frags),
                default=0,
            )
            return max_carbons <= 1
    except Exception:
        return False


def extract_polyvalent_cations(smiles: str) -> tuple[str, ...]:
    """Return sorted divalent/trivalent metal cation labels present in a SMILES string."""
    if not isinstance(smiles, str) or not smiles.strip():
        return ()
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles.strip())
            if mol is None:
                return ()
            cations = {
                _POLYVALENT_CATION_SYMBOLS[atom.GetAtomicNum()]
                for atom in mol.GetAtoms()
                if atom.GetAtomicNum() in _POLYVALENT_CATION_SYMBOLS
            }
            return tuple(sorted(cations))
    except Exception:
        return ()


def sanitize_smiles(smiles: str) -> str | None:
    """Validate, strip organic counterion salts, and canonicalize a SMILES string.

    Inorganic salts, electrolytes, and metal-ion therapies (e.g., calcium carbonate
    ``[Ca+2].O=C([O-])[O-]``) are exempted from largest-fragment salt-stripping so
    clinically active metal cations are preserved.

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
                has_metal = any(
                    atom.GetAtomicNum() in _METAL_ATOMIC_NUMBERS for atom in mol.GetAtoms()
                )
                max_carbons = max(
                    sum(1 for a in frag.GetAtoms() if a.GetAtomicNum() == 6) for frag in frags
                )
                if not (has_metal and max_carbons <= 1):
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


def encode_atc_level1(atc_codes: Sequence[str]) -> np.ndarray:
    """Encode a drug's ATC codes as a 14-dim float32 multi-hot vector over Level-1 letters."""
    vec = np.zeros((len(ATC_LEVEL1_LETTERS),), dtype=np.float32)
    for code in atc_codes:
        cleaned = code.strip().upper()
        if not cleaned:
            continue
        idx = _ATC_LEVEL1_INDEX.get(cleaned[0])
        if idx is not None:
            vec[idx] = 1.0
    return vec


def _atc_prefix_set(codes: Sequence[str], prefix_len: int) -> set[str]:
    return {
        cleaned[:prefix_len]
        for code in codes
        if len(cleaned := code.strip().upper()) >= prefix_len
    }


def _jaccard_sets(set_a: set[str], set_b: set[str]) -> float:
    union = set_a | set_b
    if not union:
        return 0.0
    return float(len(set_a & set_b) / len(union))


def combine_atc_pair_features(
    codes_a: Sequence[str],
    codes_b: Sequence[str],
) -> np.ndarray:
    """Combine ATC code sets into a strictly symmetric 47-dim float32 feature vector."""
    l1_a = encode_atc_level1(codes_a)
    l1_b = encode_atc_level1(codes_b)

    l1_jaccard = _jaccard_sets(_atc_prefix_set(codes_a, 1), _atc_prefix_set(codes_b, 1))
    l2_jaccard = _jaccard_sets(_atc_prefix_set(codes_a, 3), _atc_prefix_set(codes_b, 3))
    l3_jaccard = _jaccard_sets(_atc_prefix_set(codes_a, 4), _atc_prefix_set(codes_b, 4))
    l4_jaccard = _jaccard_sets(_atc_prefix_set(codes_a, 5), _atc_prefix_set(codes_b, 5))

    has_a = any(code.strip() for code in codes_a)
    has_b = any(code.strip() for code in codes_b)
    both_have_atc = 1.0 if (has_a and has_b) else 0.0

    scalars = np.array(
        [l1_jaccard, l2_jaccard, l3_jaccard, l4_jaccard, both_have_atc],
        dtype=np.float32,
    )
    return np.concatenate(
        (
            l1_a + l1_b,
            np.abs(l1_a - l1_b),
            l1_a * l1_b,
            scalars,
        )
    ).astype(np.float32, copy=False)


def combine_embedding_pair_features(
    emb_a: np.ndarray | None,
    emb_b: np.ndarray | None,
    dim: int = CHEMBERTA_PCA_DIM,
) -> np.ndarray:
    """Combine two dense embeddings into a strictly symmetric (3*dim + 1,) float32 vector."""
    if emb_a is None or emb_b is None:
        return np.zeros((dim * 3 + 1,), dtype=np.float32)

    arr_a = np.asarray(emb_a, dtype=np.float32).ravel()
    arr_b = np.asarray(emb_b, dtype=np.float32).ravel()
    if arr_a.shape != (dim,) or arr_b.shape != (dim,):
        raise ValueError(
            f"Expected embeddings of shape ({dim},), got {arr_a.shape} and {arr_b.shape}."
        )

    a64 = arr_a.astype(np.float64, copy=False)
    b64 = arr_b.astype(np.float64, copy=False)
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    cosine_sim = float(np.dot(a64, b64) / denom) if denom > 0.0 else 0.0

    return np.concatenate(
        (
            arr_a + arr_b,
            np.abs(arr_a - arr_b),
            arr_a * arr_b,
            np.array([cosine_sim], dtype=np.float32),
        )
    ).astype(np.float32, copy=False)


def combine_enriched_pair_features(
    feat_a: DrugFeatures,
    feat_b: DrugFeatures,
    chemberta_dim: int = CHEMBERTA_PCA_DIM,
) -> np.ndarray:
    """Combine base, ATC, and ChemBERTa pair features into a symmetric (6395,) float32 vector."""
    base = combine_pair_features(feat_a, feat_b)
    atc = combine_atc_pair_features(feat_a.atc_codes, feat_b.atc_codes)
    emb = combine_embedding_pair_features(
        feat_a.chemberta_emb,
        feat_b.chemberta_emb,
        dim=chemberta_dim,
    )
    return np.concatenate((base, atc, emb)).astype(np.float32, copy=False)


def nearest_train_tanimoto(fp: np.ndarray, train_fps: np.ndarray) -> tuple[float, int]:
    """Compute maximum Tanimoto similarity and index against a matrix of training fingerprints."""
    train_arr = np.asarray(train_fps)
    if train_arr.ndim != 2 or train_arr.shape[0] == 0:
        return (0.0, -1)

    query_bits = np.asarray(fp).ravel() > 0
    if train_arr.shape[1] != query_bits.shape[0]:
        raise ValueError(
            f"Fingerprint width mismatch: query ({query_bits.shape[0]}) vs train ({train_arr.shape[1]})."
        )

    train_bits = train_arr > 0
    inter = np.count_nonzero(train_bits & query_bits, axis=1)
    union = np.count_nonzero(train_bits | query_bits, axis=1)
    sims = np.divide(
        inter,
        union,
        out=np.zeros((train_arr.shape[0],), dtype=np.float64),
        where=union > 0,
    )
    best_idx = int(np.argmax(sims))
    return (float(sims[best_idx]), best_idx)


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
