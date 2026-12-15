"""End-to-end Kaggle GPU training & benchmarking pipeline for IMEP.

STRICT GPU GUARD: Never executes on CPU. Aborts immediately if CUDA is unavailable.
Trains all classical baselines (Degree, LR, RF, XGBoost GPU), custom PyG Siamese
GIN & GATv2, Hybrid Ensemble, Platt/Temperature calibration, PU negative-sampling
ablations (Uniform 1:1, Uniform 1:3, Degree-Matched 1:1), 10-case S1/S2 error
analysis, and secondary PyTDC DrugBank DDI benchmark.
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import quote

# ---------------------------------------------------------------------------
# 1. HARD GPU GUARD — MUST EXECUTE BEFORE ANY WORK
# ---------------------------------------------------------------------------
import torch

assert torch.cuda.is_available(), (
    "ABORTING: Kaggle GPU is required for pipeline training; CPU execution is forbidden."
)
print(
    f"[GPU VERIFIED] Device: {torch.cuda.get_device_name(0)} | "
    f"CUDA count: {torch.cuda.device_count()} | PyTorch: {torch.__version__}",
    flush=True,
)


def install_packages() -> None:
    """Install required modern packages using Kaggle internet access."""
    pkgs = [
        "torch-geometric>=2.5",
        "rdkit>=2023.09",
        "shap>=0.45",
        "rapidfuzz>=3.6",
        "metaphone>=0.6",
        "xgboost>=2.0",
    ]
    try:
        import transformers  # noqa: F401
    except ImportError:
        pkgs.append("transformers>=4.40")
    print("[SETUP] Installing dependencies...", flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", *pkgs],
    )


install_packages()

# Locate bundled src/ dataset on Kaggle
SRC_CANDIDATES = [
    Path("/kaggle/input/imep-src-code"),
    Path("/kaggle/input/datasets/samiternity/imep-src-code"),
    Path.cwd(),
]
SRC_ROOT = next((p for p in SRC_CANDIDATES if (p / "src").exists()), None)
if SRC_ROOT is None:
    # Check recursive under /kaggle/input
    for p in Path("/kaggle/input").rglob("catalog.py"):
        SRC_ROOT = p.parent.parent
        break
assert SRC_ROOT is not None, f"Could not locate imep-src-code in /kaggle/input: {list(Path('/kaggle/input').iterdir())}"
sys.path.insert(0, str(SRC_ROOT))
print(f"[SETUP] Using SRC_ROOT={SRC_ROOT}", flush=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src import SEED, SEVERITY_LABELS  # noqa: E402
from src.catalog import (  # noqa: E402
    BUILTIN_CLINICAL_DRUGS,
    build_drug_catalog,
    load_atc_class_descriptions,
    load_ddinter_csvs,
    load_who_atc_csv,
    normalize_drug_name,
)
from src.dataset import (  # noqa: E402
    assemble_split_dataset,
    build_cold_splits,
    canonicalize_pair,
    sample_negatives,
    save_splits,
)
from src.evaluate import (  # noqa: E402
    PlattCalibrator,
    RegimeCalibrator,
    TemperatureCalibrator,
    evaluate_regime,
    extract_error_cases,
)
from src.features import (  # noqa: E402
    ENRICHED_PAIR_FEATURE_DIM,
    PAIR_FEATURE_DIM,
    DrugFeatures,
    combine_enriched_pair_features,
    combine_pair_features,
    compute_drug_features,
    sanitize_smiles,
    tanimoto_similarity,
)
from src.models_classical import (  # noqa: E402
    DrugDegreeBaseline,
    LogisticRegressionDDI,
    RandomForestDDI,
    XGBoostDDI,
)
from src.models_gnn import (  # noqa: E402
    HybridEnsembleScorer,
    PairGraphDataset,
    SiameseMolecularGNN,
    build_graph_cache,
    collate_pair_graphs,
    predict_loader,
    save_gnn_checkpoint,
    set_global_seed,
    train_siamese_gnn,
)

set_global_seed(SEED)
OUT_DIR = Path("/kaggle/working")
MODELS_DIR = OUT_DIR / "models"
SPLITS_DIR = OUT_DIR / "splits"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
SPLITS_DIR.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def find_ddinter_dir() -> Path:
    for cand in [
        Path("/kaggle/input/drug-drug-interactions-database-ddinter"),
        Path("/kaggle/input/datasets/montassarba/drug-drug-interactions-database-ddinter"),
    ]:
        if cand.exists() and list(cand.glob("ddinter_downloads_code_*.csv")):
            return cand
    for p in Path("/kaggle/input").rglob("ddinter_downloads_code_A.csv"):
        return p.parent
    raise FileNotFoundError("DDInter CSV folder not found under /kaggle/input")


def download_who_atc(dest: Path) -> Path:
    urls = [
        "https://raw.githubusercontent.com/fabkury/atcd/master/WHO%20ATC-DDD%202026-04-25.csv",
        "https://raw.githubusercontent.com/fabkury/atcd/master/WHO%20ATC-DDD%202025-06-14.csv",
        "https://raw.githubusercontent.com/fabkury/atcd/master/WHO%20ATC-DDD%202024-07-31.csv",
    ]
    for url in urls:
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200 and len(resp.text) > 10_000:
                dest.write_text(resp.text, encoding="utf-8")
                log(f"Downloaded WHO ATC CSV from {url} ({len(resp.text):,} bytes)")
                return dest
        except Exception as exc:
            log(f"ATC URL failed ({url}): {exc}")
    raise RuntimeError("Failed to download WHO ATC CSV")


def resolve_smiles_and_atc_chembl(
    drug_names: list[str],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Batch-resolve canonical SMILES and ATC codes via ChEMBL REST API (50 names/call)."""
    smiles_out: dict[str, str] = {}
    atc_out: dict[str, list[str]] = {}
    norm_to_orig: dict[str, list[str]] = {}
    for name in drug_names:
        norm = normalize_drug_name(name)
        if norm:
            norm_to_orig.setdefault(norm, []).append(name)

    unique_upper = sorted({k.upper() for k in norm_to_orig})
    session = requests.Session()
    batch_size = 40

    def fetch_batch(chunk: list[str]) -> list[dict[str, Any]]:
        joined = ",".join(chunk)
        url = (
            "https://www.ebi.ac.uk/chembl/api/data/molecule.json"
            f"?pref_name__in={quote(joined, safe=',')}&limit=200"
        )
        for attempt in range(2):
            try:
                resp = session.get(url, timeout=20)
                if resp.status_code == 200:
                    return resp.json().get("molecules", [])
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        return []

    chunks = [unique_upper[i : i + batch_size] for i in range(0, len(unique_upper), batch_size)]
    with ThreadPoolExecutor(max_workers=6) as ex:
        for mols in ex.map(fetch_batch, chunks):
            for m in mols:
                pname = str(m.get("pref_name") or "").strip().lower()
                if not pname:
                    continue
                structs = m.get("molecule_structures") or {}
                raw_smi = structs.get("canonical_smiles")
                can_smi = sanitize_smiles(raw_smi) if raw_smi else None
                atcs = m.get("atc_classifications") or []
                norm_p = normalize_drug_name(pname)
                targets = norm_to_orig.get(norm_p, []) + norm_to_orig.get(pname, [])
                for orig in set(targets):
                    if can_smi and orig not in smiles_out:
                        smiles_out[orig] = can_smi
                    if atcs:
                        atc_out.setdefault(norm_p, [])
                        for code in atcs:
                            c = str(code).strip().upper()
                            if c and c not in atc_out[norm_p]:
                                atc_out[norm_p].append(c)
    return smiles_out, atc_out


def resolve_smiles_pubchem_fast(drug_names: list[str], max_queries: int = 850) -> dict[str, str]:
    """Polite concurrent PubChem fallback for names missed by ChEMBL."""
    resolved: dict[str, str] = {}
    targets = drug_names[:max_queries]
    session = requests.Session()

    def query_one(name: str) -> tuple[str, str | None]:
        candidates = [name]
        norm = normalize_drug_name(name)
        if norm and norm != name.lower():
            candidates.append(norm)
        for cand in candidates:
            url = (
                "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
                f"{quote(cand, safe='')}/property/CanonicalSMILES,ConnectivitySMILES/JSON"
            )
            try:
                r = session.get(url, timeout=8)
                if r.status_code == 200:
                    props = r.json().get("PropertyTable", {}).get("Properties", [])
                    if props:
                        smi = props[0].get("CanonicalSMILES") or props[0].get("ConnectivitySMILES")
                        if smi:
                            can = sanitize_smiles(smi)
                            if can:
                                return name, can
            except Exception:
                pass
        return name, None

    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(query_one, n) for n in targets]
        for fut in as_completed(futs):
            name, can = fut.result()
            if can:
                resolved[name] = can
    return resolved


def compute_chemberta_pca_embeddings(
    drug_to_smiles: dict[str, str],
    train_drugs: set[str],
    device: str,
    n_components: int = 64,
    seed: int = SEED,
) -> dict[str, np.ndarray]:
    """Encode canonical SMILES with ChemBERTa-77M-MTR and fit PCA strictly on train_drugs."""
    drug_names = sorted(drug_to_smiles.keys())
    n_drugs = len(drug_names)
    train_mask = np.array([d in train_drugs for d in drug_names], dtype=bool)
    out_npz = OUT_DIR / "chemberta_embeddings.npz"

    if n_drugs == 0:
        np.savez_compressed(
            out_npz,
            drug_names=np.array([], dtype=str),
            embeddings=np.zeros((0, n_components), dtype=np.float32),
            train_mask=np.array([], dtype=bool),
        )
        return {}

    try:
        from transformers import AutoModel, AutoTokenizer

        model_name = "DeepChem/ChemBERTa-77M-MTR"
        log(f"Loading {model_name} on {device} for {n_drugs} drugs...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        encoder = AutoModel.from_pretrained(model_name).to(device).eval()

        smiles_list = [drug_to_smiles[d] for d in drug_names]
        batch_size = 64
        raw_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, n_drugs, batch_size):
                batch_smiles = smiles_list[i : i + batch_size]
                enc = tokenizer(
                    batch_smiles,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                outputs = encoder(**enc)
                token_emb = outputs.last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                raw_chunks.append(pooled.cpu().numpy().astype(np.float32))

        raw_embs = np.vstack(raw_chunks)
        del encoder, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

        train_embs = raw_embs[train_mask]
        if len(train_embs) < 2:
            log("[WARN] Fewer than 2 train_drugs for ChemBERTa PCA; falling back to zeros.")
            reduced = np.zeros((n_drugs, n_components), dtype=np.float32)
        else:
            effective_k = min(n_components, train_embs.shape[0], train_embs.shape[1])
            pca = PCA(n_components=effective_k, random_state=seed)
            pca.fit(train_embs)
            proj = pca.transform(raw_embs).astype(np.float32)
            if effective_k < n_components:
                reduced = np.zeros((n_drugs, n_components), dtype=np.float32)
                reduced[:, :effective_k] = proj
            else:
                reduced = proj
            explained = float(np.sum(pca.explained_variance_ratio_))
            log(
                f"ChemBERTa-77M-MTR PCA-{n_components} fitted on {len(train_embs)} train drugs "
                f"(explained variance={explained:.3f})."
            )
    except Exception as exc:
        log(f"[WARN] ChemBERTa embedding extraction failed ({exc}); falling back to zero vectors.")
        reduced = np.zeros((n_drugs, n_components), dtype=np.float32)

    np.savez_compressed(
        out_npz,
        drug_names=np.array(drug_names, dtype=str),
        embeddings=reduced,
        train_mask=train_mask,
    )
    return {d: reduced[i] for i, d in enumerate(drug_names)}


def build_feature_matrix(
    df: pd.DataFrame,
    drug_to_feat: dict[str, DrugFeatures],
    enriched: bool = True,
) -> np.ndarray:
    """Fast vectorized assembly of symmetric pair matrices."""
    n = len(df)
    dim = ENRICHED_PAIR_FEATURE_DIM if enriched else PAIR_FEATURE_DIM
    X = np.empty((n, dim), dtype=np.float32)
    a_list = df["drug_a"].tolist()
    b_list = df["drug_b"].tolist()
    combiner = combine_enriched_pair_features if enriched else combine_pair_features
    for i, (da, db) in enumerate(zip(a_list, b_list)):
        X[i] = combiner(drug_to_feat[da], drug_to_feat[db])
    return X


def stratified_train_val_split(
    df: pd.DataFrame,
    val_frac: float = 0.10,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically carve a stratified warm-validation slice strictly from train_df."""
    fit_df, warm_val_df = train_test_split(
        df,
        test_size=val_frac,
        stratify=df["label"],
        random_state=seed,
    )
    return fit_df.reset_index(drop=True), warm_val_df.reset_index(drop=True)


def subsample_df(df: pd.DataFrame, max_rows: int, seed: int = SEED) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df.reset_index(drop=True)
    # Stratified subsample preserving binary label ratio
    rng = np.random.default_rng(seed)
    pos = df[df["label"] == 1]
    neg = df[df["label"] == 0]
    frac = max_rows / len(df)
    n_pos = max(1, int(round(len(pos) * frac)))
    n_neg = max(1, max_rows - n_pos)
    pos_idx = rng.choice(len(pos), size=min(n_pos, len(pos)), replace=False)
    neg_idx = rng.choice(len(neg), size=min(n_neg, len(neg)), replace=False)
    sub = pd.concat([pos.iloc[pos_idx], neg.iloc[neg_idx]], ignore_index=True)
    perm = rng.permutation(len(sub))
    return sub.iloc[perm].reset_index(drop=True)


def run_pytdc_secondary_benchmark(device: str) -> dict[str, Any]:
    """Option A: concise secondary S0/S1/S2 benchmark on PyTDC DrugBank DDI (Dataverse 4139573)."""
    log("Starting Option A secondary benchmark: PyTDC DrugBank DDI...")
    try:
        # Official PyTDC tdc.multi_pred.DDI(name='DrugBank') tab file from Harvard Dataverse
        dataverse_url = "https://dataverse.harvard.edu/api/access/datafile/4139573"
        tab_path = OUT_DIR / "pytdc_drugbank_ddi.tab"
        resp = requests.get(dataverse_url, timeout=60)
        resp.raise_for_status()
        tab_path.write_bytes(resp.content)
        raw_df = pd.read_csv(tab_path, sep="\t")
        tab_path.unlink(missing_ok=True)  # Keep /kaggle/working compact
        # Columns: ID1, ID2, Y (1..86), Map, X1 (SMILES), X2 (SMILES)
        smi_map: dict[str, str] = {}
        for id_col, smi_col in [("ID1", "X1"), ("ID2", "X2")]:
            for did, smi in zip(raw_df[id_col].astype(str), raw_df[smi_col].astype(str)):
                if did not in smi_map:
                    can = sanitize_smiles(smi)
                    if can:
                        smi_map[did] = can
        valid = raw_df[
            raw_df["ID1"].astype(str).isin(smi_map)
            & raw_df["ID2"].astype(str).isin(smi_map)
        ].copy()
        pairs = [
            canonicalize_pair(a, b)
            for a, b in zip(valid["ID1"].astype(str), valid["ID2"].astype(str))
        ]
        ddi_sec = pd.DataFrame(
            {
                "drug_a": [p[0] for p in pairs],
                "drug_b": [p[1] for p in pairs],
                "severity_idx": 1,  # binary DDI benchmark (no Minor/Moderate/Major in DrugBank)
                "severity_label": "Moderate",
            }
        )
        ddi_sec = ddi_sec[ddi_sec["drug_a"] != ddi_sec["drug_b"]].drop_duplicates(
            subset=["drug_a", "drug_b"]
        ).reset_index(drop=True)

        bundle = build_cold_splits(ddi_sec, seed=SEED)
        known_pos = set(zip(ddi_sec["drug_a"], ddi_sec["drug_b"]))
        tr_drugs = sorted(bundle.train_drugs)
        va_drugs = sorted(bundle.val_drugs)
        te_drugs = sorted(bundle.test_drugs)

        tr_neg = sample_negatives(bundle.train_pos, tr_drugs, tr_drugs, known_pos, ratio=1, seed=SEED)
        va_neg = sample_negatives(bundle.val_pos, va_drugs, sorted(bundle.train_drugs | bundle.val_drugs), known_pos, ratio=1, seed=SEED + 1)
        s0_neg = sample_negatives(bundle.s0_pos, tr_drugs, tr_drugs, known_pos, ratio=1, seed=SEED + 2)
        s1_neg = sample_negatives(bundle.s1_pos, tr_drugs, te_drugs, known_pos, ratio=1, seed=SEED + 3)
        s2_neg = sample_negatives(bundle.s2_pos, te_drugs, te_drugs, known_pos, ratio=1, seed=SEED + 4)

        tr_df = subsample_df(assemble_split_dataset(bundle.train_pos, tr_neg), 70_000, seed=SEED)
        va_df = subsample_df(assemble_split_dataset(bundle.val_pos, va_neg), 20_000, seed=SEED)
        s0_df = subsample_df(assemble_split_dataset(bundle.s0_pos, s0_neg), 20_000, seed=SEED)
        s1_df = subsample_df(assemble_split_dataset(bundle.s1_pos, s1_neg), 20_000, seed=SEED)
        s2_df = assemble_split_dataset(bundle.s2_pos, s2_neg)

        feat_cache = {d: compute_drug_features(s) for d, s in smi_map.items()}
        X_tr = build_feature_matrix(tr_df, feat_cache, enriched=False)
        X_va = build_feature_matrix(va_df, feat_cache, enriched=False)
        X_s0 = build_feature_matrix(s0_df, feat_cache, enriched=False)
        X_s1 = build_feature_matrix(s1_df, feat_cache, enriched=False)
        X_s2 = build_feature_matrix(s2_df, feat_cache, enriched=False)

        # 1. Drug-Degree Baseline
        deg_model = DrugDegreeBaseline(seed=SEED)
        deg_model.fit(
            list(zip(tr_df["drug_a"], tr_df["drug_b"])),
            tr_df["label"].to_numpy(),
            tr_df["severity_idx"].to_numpy(),
            bundle.train_degrees,
        )
        # 2. XGBoost GPU
        xgb_sec = XGBoostDDI(
            n_estimators=250,
            max_depth=7,
            learning_rate=0.07,
            use_gpu=True,
            early_stopping_rounds=25,
            seed=SEED,
        )
        # Fit binary directly (all positive severities are dummy 1 so fit binary+sev cleanly)
        y_sev_dummy = tr_df["severity_idx"].to_numpy().copy()
        pos_mask = y_sev_dummy >= 0
        # Ensure 3 classes exist for XGBoostDDI helper contract (binary head is unaffected)
        pos_idx = np.where(pos_mask)[0]
        if len(pos_idx) >= 3:
            y_sev_dummy[pos_idx[0]] = 0
            y_sev_dummy[pos_idx[1]] = 1
            y_sev_dummy[pos_idx[2]] = 2
        xgb_sec.fit(X_tr, tr_df["label"].to_numpy(), y_sev_dummy, X_val=X_va, y_bin_val=va_df["label"].to_numpy())
        xgb_sec.fit_calibrator(X_va, va_df["label"].to_numpy(), method="platt")

        # 3. Siamese GIN GPU
        gcache = build_graph_cache(smi_map)
        gnn_sec = SiameseMolecularGNN(backbone="gin", hidden_dim=128, embed_dim=128, dropout=0.2)
        ds_tr = PairGraphDataset(list(zip(tr_df["drug_a"], tr_df["drug_b"])), gcache, tr_df["label"].to_numpy(), np.full(len(tr_df), -1))
        ds_va = PairGraphDataset(list(zip(va_df["drug_a"], va_df["drug_b"])), gcache, va_df["label"].to_numpy(), np.full(len(va_df), -1))
        train_siamese_gnn(
            gnn_sec, ds_tr, ds_va, epochs=10, batch_size=512, lr=1e-3, patience=4,
            severity_weight=0.0, use_amp=True, device=device, seed=SEED,
        )

        def eval_sec_gnn(model_gnn: SiameseMolecularGNN, df_eval: pd.DataFrame) -> np.ndarray:
            ds_e = PairGraphDataset(list(zip(df_eval["drug_a"], df_eval["drug_b"])), gcache, df_eval["label"].to_numpy(), np.full(len(df_eval), -1))
            ld = DataLoader(ds_e, batch_size=512, shuffle=False, collate_fn=collate_pair_graphs)
            return predict_loader(model_gnn, ld, device=device, use_amp=True)["ddi_probs"]

        results: dict[str, Any] = {
            "dataset": "PyTDC DrugBank DDI (tdc.multi_pred.DDI)",
            "n_drugs": len(smi_map),
            "n_positive_pairs": len(ddi_sec),
            "split_counts": {
                "train": len(tr_df), "val": len(va_df),
                "S0": len(s0_df), "S1": len(s1_df), "S2": len(s2_df),
            },
            "models": {},
        }
        eval_sets = [("S0", s0_df, X_s0), ("S1", s1_df, X_s1), ("S2", s2_df, X_s2)]
        for mname in ["DrugDegreeBaseline", "XGBoost_GPU", "SiameseGIN_GPU"]:
            results["models"][mname] = {}
            for rname, df_e, X_e in eval_sets:
                if mname == "DrugDegreeBaseline":
                    probs = deg_model.predict_proba(list(zip(df_e["drug_a"], df_e["drug_b"])))
                elif mname == "XGBoost_GPU":
                    probs = xgb_sec.predict_proba(X_e)
                else:
                    probs = eval_sec_gnn(gnn_sec, df_e)
                m = evaluate_regime(df_e["label"].to_numpy(), probs, regime_name=rname)
                results["models"][mname][rname] = {
                    k: m[k] for k in ["auprc", "auroc", "recall_at_5_fpr", "recall_at_10_fpr", "ece", "brier_score"]
                }
        del X_tr, X_va, X_s0, X_s1, X_s2, gnn_sec, xgb_sec
        gc.collect()
        torch.cuda.empty_cache()
        log("PyTDC DrugBank DDI secondary benchmark complete.")
        return results
    except Exception as exc:
        log(f"[WARN] PyTDC secondary benchmark failed: {exc}")
        return {"status": "failed", "error": str(exc)}


def main() -> None:
    device = "cuda"
    ddinter_dir = find_ddinter_dir()
    log(f"Loading DDInter CSVs from {ddinter_dir}...")
    ddi_raw = load_ddinter_csvs(ddinter_dir)
    log(f"Loaded {len(ddi_raw):,} canonical DDInter pairs across {len(set(ddi_raw['drug_a']) | set(ddi_raw['drug_b'])):,} unique drugs.")

    atc_csv = download_who_atc(OUT_DIR / "who_atc_ddd.csv")
    atc_map = load_who_atc_csv(atc_csv)
    atc_desc = load_atc_class_descriptions(atc_csv)
    (OUT_DIR / "atc_class_descriptions.json").write_text(json.dumps(atc_desc, indent=2), encoding="utf-8")

    # Resolve SMILES & additional ATC codes via ChEMBL batch + PubChem fallback + Built-in clinical drugs
    all_drug_names = sorted(set(ddi_raw["drug_a"]) | set(ddi_raw["drug_b"]))
    log(f"Batch-resolving SMILES & ATC via ChEMBL for {len(all_drug_names)} drugs...")
    smiles_map, chembl_atc = resolve_smiles_and_atc_chembl(all_drug_names)
    for k, codes in chembl_atc.items():
        atc_map.setdefault(k, [])
        for c in codes:
            if c not in atc_map[k]:
                atc_map[k].append(c)
    log(f"ChEMBL resolved {len(smiles_map)} / {len(all_drug_names)} SMILES.")

    # Inject guaranteed clinical preset drugs first
    norm_builtin = {normalize_drug_name(k): v for k, v in BUILTIN_CLINICAL_DRUGS.items()}
    for name in all_drug_names:
        if name not in smiles_map:
            b = norm_builtin.get(normalize_drug_name(name))
            if b:
                can = sanitize_smiles(b["smiles"])
                if can:
                    smiles_map[name] = can

    unresolved = [n for n in all_drug_names if n not in smiles_map]
    log(f"Querying PubChem fallback for {len(unresolved)} remaining drugs...")
    pubchem_smiles = resolve_smiles_pubchem_fast(unresolved, max_queries=900)
    smiles_map.update(pubchem_smiles)
    log(f"Total SMILES coverage: {len(smiles_map)} / {len(all_drug_names)} ({100*len(smiles_map)/len(all_drug_names):.1f}%)")

    # Build catalog & filter DDInter to drugs with valid canonical SMILES
    catalog_df = build_drug_catalog(ddi_raw, smiles_map, atc_map)
    # Also ensure all 24 BUILTIN_CLINICAL_DRUGS exist in catalog even if a name variant wasn't in DDInter
    existing_norm = set(catalog_df["normalized_name"])
    extra_rows = []
    for bname, binfo in BUILTIN_CLINICAL_DRUGS.items():
        bnorm = normalize_drug_name(bname)
        if bnorm not in existing_norm:
            can = sanitize_smiles(binfo["smiles"])
            codes = sorted(set(binfo["atc_codes"]))
            extra_rows.append(
                {
                    "drug_name": bname,
                    "normalized_name": bnorm,
                    "ddinter_id": f"CLINICAL_{bnorm.upper()}",
                    "smiles": can,
                    "atc_codes": "|".join(codes),
                    "atc_l3": "|".join(sorted({c[:4] for c in codes if len(c) >= 4})),
                    "atc_l4": "|".join(sorted({c[:5] for c in codes if len(c) >= 5})),
                    "degree": 0,
                }
            )
    if extra_rows:
        catalog_df = pd.concat([catalog_df, pd.DataFrame(extra_rows)], ignore_index=True)

    valid_drugs = set(catalog_df.loc[catalog_df["smiles"].notna() & (catalog_df["smiles"] != ""), "drug_name"])
    ddi_df = ddi_raw[ddi_raw["drug_a"].isin(valid_drugs) & ddi_raw["drug_b"].isin(valid_drugs)].reset_index(drop=True)
    log(f"Filtered DDInter with valid SMILES: {len(ddi_df):,} pairs across {len(set(ddi_df['drug_a']) | set(ddi_df['drug_b'])):,} drugs.")

    # Compute EDA diagnostics (severity distribution, degree power-law, Bemis-Murcko scaffolds)
    scaffolds = set()
    for smi in catalog_df["smiles"].dropna():
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            scaffolds.add(MurckoScaffold.MurckoScaffoldSmiles(mol=mol))
    deg_series = catalog_df["degree"].to_numpy()
    eda_stats = {
        "raw_ddinter_pairs": int(len(ddi_raw)),
        "raw_unique_drugs": int(len(all_drug_names)),
        "smiles_resolved_drugs": int(len(smiles_map)),
        "smiles_coverage_pct": round(100.0 * len(smiles_map) / max(1, len(all_drug_names)), 2),
        "atc_mapped_drugs": int((catalog_df["atc_codes"].fillna("") != "").sum()),
        "filtered_pairs": int(len(ddi_df)),
        "filtered_unique_drugs": int(len(set(ddi_df["drug_a"]) | set(ddi_df["drug_b"]))),
        "unique_murcko_scaffolds": int(len(scaffolds)),
        "severity_counts": ddi_df["severity_label"].value_counts().to_dict(),
        "degree_summary": {
            "min": int(deg_series.min()),
            "median": float(np.median(deg_series)),
            "mean": float(np.mean(deg_series)),
            "p90": float(np.percentile(deg_series, 90)),
            "max": int(deg_series.max()),
        },
        "top_hub_drugs": catalog_df.nlargest(15, "degree")[["drug_name", "degree", "atc_l4"]].to_dict(orient="records"),
    }
    (OUT_DIR / "eda_stats.json").write_text(json.dumps(eda_stats, indent=2), encoding="utf-8")

    # Leakage-free S0 / S1 / S2 drug splits (seed=42)
    bundle = build_cold_splits(ddi_df, train_ratio=0.70, val_ratio=0.15, s0_holdout_ratio=0.15, seed=SEED)
    save_splits(bundle, SPLITS_DIR)
    # Tag catalog with split membership & train-only degree (for UI S0/S1/S2 badges!)
    def split_tag(d: str) -> str:
        if d in bundle.train_drugs:
            return "train"
        if d in bundle.val_drugs:
            return "val"
        if d in bundle.test_drugs:
            return "test"
        return "unseen"

    catalog_df["split"] = catalog_df["drug_name"].map(split_tag)
    catalog_df["train_degree"] = catalog_df["drug_name"].map(lambda d: int(bundle.train_degrees.get(d, 0)))
    catalog_df.to_parquet(OUT_DIR / "drug_catalog.parquet", index=False)
    ddi_df[["drug_a", "drug_b", "severity_label", "severity_idx"]].to_parquet(
        OUT_DIR / "known_ddi_lookup.parquet", index=False
    )

    known_pos = set(zip(ddi_df["drug_a"], ddi_df["drug_b"]))
    tr_drugs = sorted(bundle.train_drugs)
    va_drugs = sorted(bundle.val_drugs)
    te_drugs = sorted(bundle.test_drugs)

    # Sample Uniform 1:1 negatives for main benchmark
    tr_neg_u1 = sample_negatives(bundle.train_pos, tr_drugs, tr_drugs, known_pos, ratio=1, strategy="uniform", seed=SEED)
    va_neg_u1 = sample_negatives(bundle.val_pos, va_drugs, sorted(bundle.train_drugs | bundle.val_drugs), known_pos, ratio=1, strategy="uniform", seed=SEED + 1)
    s0_neg_u1 = sample_negatives(bundle.s0_pos, tr_drugs, tr_drugs, known_pos, ratio=1, strategy="uniform", seed=SEED + 2)
    s1_neg_u1 = sample_negatives(bundle.s1_pos, tr_drugs, te_drugs, known_pos, ratio=1, strategy="uniform", seed=SEED + 3)
    s2_neg_u1 = sample_negatives(bundle.s2_pos, te_drugs, te_drugs, known_pos, ratio=1, strategy="uniform", seed=SEED + 4)

    train_df = assemble_split_dataset(bundle.train_pos, tr_neg_u1)
    val_df = assemble_split_dataset(bundle.val_pos, va_neg_u1)
    s0_df = assemble_split_dataset(bundle.s0_pos, s0_neg_u1)
    s1_df = assemble_split_dataset(bundle.s1_pos, s1_neg_u1)
    s2_df = assemble_split_dataset(bundle.s2_pos, s2_neg_u1)

    splits_summary = {
        "n_train_drugs": len(tr_drugs),
        "n_val_drugs": len(va_drugs),
        "n_test_drugs": len(te_drugs),
        "train_pos": len(bundle.train_pos),
        "val_pos": len(bundle.val_pos),
        "s0_pos": len(bundle.s0_pos),
        "s1_pos": len(bundle.s1_pos),
        "s2_pos": len(bundle.s2_pos),
        "train_total_u1": len(train_df),
        "val_total_u1": len(val_df),
        "s0_total_u1": len(s0_df),
        "s1_total_u1": len(s1_df),
        "s2_total_u1": len(s2_df),
    }
    (OUT_DIR / "splits_summary.json").write_text(json.dumps(splits_summary, indent=2), encoding="utf-8")
    log(f"Splits built: {splits_summary}")

    # Precompute molecular features, ChemBERTa PCA-64 embeddings, ATC codes & PyG graphs once per unique drug
    drug_to_smiles = dict(zip(catalog_df["drug_name"], catalog_df["smiles"]))
    drug_to_atc: dict[str, list[str]] = {}
    for dname, raw_atcs in zip(catalog_df["drug_name"], catalog_df["atc_codes"].fillna("")):
        codes = [c.strip() for c in str(raw_atcs).split("|") if c.strip()]
        drug_to_atc[str(dname)] = codes

    used_drugs = sorted(set(ddi_df["drug_a"]) | set(ddi_df["drug_b"]))
    chemberta_embs = compute_chemberta_pca_embeddings(
        {d: drug_to_smiles[d] for d in used_drugs},
        train_drugs=set(bundle.train_drugs),
        device=device,
        n_components=64,
        seed=SEED,
    )
    drug_to_feat: dict[str, DrugFeatures] = {}
    for d in used_drugs:
        feat = compute_drug_features(drug_to_smiles[d])
        feat.atc_codes = drug_to_atc.get(d, [])
        feat.chemberta_emb = chemberta_embs.get(d)
        drug_to_feat[d] = feat
    graph_cache = build_graph_cache({d: drug_to_smiles[d] for d in used_drugs})
    log(
        f"Precomputed ECFP4 + descriptors + ATC + ChemBERTa-PCA64 ({ENRICHED_PAIR_FEATURE_DIM}D) "
        f"+ PyG graphs for {len(used_drugs)} drugs."
    )

    # Leakage-free 10% warm-validation slice carved strictly from train_df (never touching S0/S1/S2!)
    train_fit_df, warm_val_df = stratified_train_val_split(train_df, val_frac=0.10, seed=SEED)
    log(
        f"Carved leakage-free warm-val split from train_df: "
        f"train_fit={len(train_fit_df):,}, warm_val={len(warm_val_df):,}."
    )

    # Memory-safe matrix caps for classical models (while keeping test splits full/representative)
    tr_cls_df = subsample_df(train_fit_df, 110_000, seed=SEED)
    warm_val_cls_df = subsample_df(warm_val_df, 25_000, seed=SEED)
    va_cls_df = subsample_df(val_df, 35_000, seed=SEED)
    s0_eval_df = subsample_df(s0_df, 35_000, seed=SEED)
    s1_eval_df = subsample_df(s1_df, 40_000, seed=SEED)
    s2_eval_df = s2_df.reset_index(drop=True)

    log("Building enriched symmetric tabular matrices for classical models...")
    X_tr = build_feature_matrix(tr_cls_df, drug_to_feat)
    X_warm_val = build_feature_matrix(warm_val_cls_df, drug_to_feat)
    X_va = build_feature_matrix(va_cls_df, drug_to_feat)
    X_s0 = build_feature_matrix(s0_eval_df, drug_to_feat)
    X_s1 = build_feature_matrix(s1_eval_df, drug_to_feat)
    X_s2 = build_feature_matrix(s2_eval_df, drug_to_feat)
    y_tr_bin, y_tr_sev = tr_cls_df["label"].to_numpy(), tr_cls_df["severity_idx"].to_numpy()
    y_warm_val = warm_val_cls_df["label"].to_numpy()
    y_va_bin = va_cls_df["label"].to_numpy()

    benchmark_results: dict[str, dict[str, Any]] = {}
    calibration_audit: dict[str, Any] = {}
    eval_splits = [
        ("S0", s0_eval_df, X_s0),
        ("S1", s1_eval_df, X_s1),
        ("S2", s2_eval_df, X_s2),
    ]

    def record_eval(
        model_name: str,
        raw_probs_by_split: dict[str, np.ndarray],
        cal_probs_by_split: dict[str, np.ndarray],
        sev_probs_by_split: dict[str, np.ndarray],
        calibrator_info: dict[str, Any],
    ) -> None:
        benchmark_results[model_name] = {}
        calibration_audit[model_name] = {"calibrator": calibrator_info, "splits": {}}
        for rname, df_e, _ in eval_splits:
            yb = df_e["label"].to_numpy()
            ys = df_e["severity_idx"].to_numpy()
            m_raw = evaluate_regime(yb, raw_probs_by_split[rname], ys, sev_probs_by_split[rname], regime_name=rname)
            m_cal = evaluate_regime(yb, cal_probs_by_split[rname], ys, sev_probs_by_split[rname], regime_name=rname)
            benchmark_results[model_name][rname] = {
                "auprc": m_cal["auprc"],
                "auroc": m_cal["auroc"],
                "recall_at_5_fpr": m_cal["recall_at_5_fpr"],
                "recall_at_10_fpr": m_cal["recall_at_10_fpr"],
                "macro_f1": m_cal["severity"]["macro_f1"],
                "major_recall": m_cal["severity"]["major_recall"],
                "ece_raw": m_raw["ece"],
                "ece_cal": m_cal["ece"],
                "brier_raw": m_raw["brier_score"],
                "brier_cal": m_cal["brier_score"],
            }
            calibration_audit[model_name]["splits"][rname] = {
                "ece_raw": m_raw["ece"],
                "ece_cal": m_cal["ece"],
                "brier_raw": m_raw["brier_score"],
                "brier_cal": m_cal["brier_score"],
                "reliability_raw": m_raw["reliability_bins"],
                "reliability_cal": m_cal["reliability_bins"],
            }
        log(
            f"[{model_name}] S0 AUPRC={benchmark_results[model_name]['S0']['auprc']:.4f} | "
            f"S1 AUPRC={benchmark_results[model_name]['S1']['auprc']:.4f} | "
            f"S2 AUPRC={benchmark_results[model_name]['S2']['auprc']:.4f}"
        )

    # --- Model 1: Drug-Degree Baseline ---
    log("Training Model 1/6: DrugDegreeBaseline...")
    deg_model = DrugDegreeBaseline(seed=SEED)
    deg_model.fit(list(zip(tr_cls_df["drug_a"], tr_cls_df["drug_b"])), y_tr_bin, y_tr_sev, bundle.train_degrees)
    deg_raw = {r: deg_model.predict_proba(list(zip(d["drug_a"], d["drug_b"]))) for r, d, _ in eval_splits}
    deg_sev = {r: deg_model.predict_severity_proba(list(zip(d["drug_a"], d["drug_b"]))) for r, d, _ in eval_splits}
    deg_cal_obj = deg_model.fit_calibrator(list(zip(va_cls_df["drug_a"], va_cls_df["drug_b"])), y_va_bin, method="platt")
    deg_cal = {r: deg_model.predict_proba(list(zip(d["drug_a"], d["drug_b"]))) for r, d, _ in eval_splits}
    record_eval("DrugDegreeBaseline", deg_raw, deg_cal, deg_sev, deg_cal_obj.to_dict())
    deg_model.save(MODELS_DIR / "degree_baseline.joblib")

    # --- Model 2: Logistic Regression (L2) ---
    log("Training Model 2/6: LogisticRegressionDDI...")
    lr_sub_df = subsample_df(tr_cls_df, 45_000, seed=SEED)
    X_tr_lr = build_feature_matrix(lr_sub_df, drug_to_feat)
    lr_model = LogisticRegressionDDI(C=0.5, max_iter=200, seed=SEED)
    lr_model.fit(X_tr_lr, lr_sub_df["label"].to_numpy(), lr_sub_df["severity_idx"].to_numpy())
    lr_raw = {r: lr_model.predict_proba(X) for r, _, X in eval_splits}
    lr_sev = {r: lr_model.predict_severity_proba(X) for r, _, X in eval_splits}
    lr_warm_raw = lr_model.predict_proba(X_warm_val)
    lr_cold_raw = lr_model.predict_proba(X_va)
    lr_reg_cal = RegimeCalibrator().fit(lr_warm_raw, y_warm_val, lr_cold_raw, y_va_bin, method="platt")
    lr_cal = {r: lr_reg_cal.transform(lr_raw[r], regime=r) for r, _, _ in eval_splits}
    record_eval("LogisticRegression", lr_raw, lr_cal, lr_sev, lr_reg_cal.to_dict())
    del X_tr_lr, lr_model
    gc.collect()

    # --- Model 3: Random Forest ---
    log("Training Model 3/6: RandomForestDDI...")
    rf_sub_df = subsample_df(tr_cls_df, 65_000, seed=SEED)
    X_tr_rf = build_feature_matrix(rf_sub_df, drug_to_feat)
    rf_model = RandomForestDDI(
        n_estimators=160,
        max_depth=24,
        min_samples_leaf=2,
        major_class_boost=2.0,
        n_jobs=-1,
        seed=SEED,
    )
    rf_model.fit(X_tr_rf, rf_sub_df["label"].to_numpy(), rf_sub_df["severity_idx"].to_numpy())
    rf_raw = {r: rf_model.predict_proba(X) for r, _, X in eval_splits}
    rf_sev = {r: rf_model.predict_severity_proba(X) for r, _, X in eval_splits}
    rf_warm_raw = rf_model.predict_proba(X_warm_val)
    rf_cold_raw = rf_model.predict_proba(X_va)
    rf_reg_cal = RegimeCalibrator().fit(rf_warm_raw, y_warm_val, rf_cold_raw, y_va_bin, method="platt")
    rf_cal = {r: rf_reg_cal.transform(rf_raw[r], regime=r) for r, _, _ in eval_splits}
    record_eval("RandomForest", rf_raw, rf_cal, rf_sev, rf_reg_cal.to_dict())
    del X_tr_rf, rf_model
    gc.collect()

    # --- Model 4: XGBoost (CUDA GPU) ---
    log("Training Model 4/6: XGBoostDDI (CUDA GPU)...")
    xgb_model = XGBoostDDI(
        n_estimators=350,
        max_depth=7,
        learning_rate=0.06,
        subsample=0.8,
        colsample_bytree=0.7,
        major_class_boost=2.0,
        use_gpu=True,
        early_stopping_rounds=30,
        seed=SEED,
    )
    xgb_model.fit(X_tr, y_tr_bin, y_tr_sev, X_val=X_va, y_bin_val=y_va_bin)
    xgb_raw = {r: xgb_model.predict_proba(X) for r, _, X in eval_splits}
    xgb_sev = {r: xgb_model.predict_severity_proba(X) for r, _, X in eval_splits}
    xgb_val_raw = xgb_model.predict_proba(X_va)
    # Compare Platt vs Temperature vs RegimeCalibrator; persist regime_calibrator on xgb_ddi.joblib
    temp_cal = TemperatureCalibrator().fit(xgb_val_raw, y_va_bin)
    xgb_cal_obj = xgb_model.fit_calibrator(X_va, y_va_bin, method="platt")
    xgb_reg_cal = xgb_model.fit_regime_calibrator(X_warm_val, y_warm_val, X_va, y_va_bin, method="platt")
    xgb_cal = {r: xgb_reg_cal.transform(xgb_raw[r], regime=r) for r, _, _ in eval_splits}
    xgb_val_cal = xgb_reg_cal.transform(xgb_val_raw, regime="S1")
    record_eval("XGBoost", xgb_raw, xgb_cal, xgb_sev, {
        "platt": xgb_cal_obj.to_dict(),
        "temperature": temp_cal.to_dict(),
        "regime_calibrator": xgb_reg_cal.to_dict(),
        "temperature_splits": {
            rname: {
                "ece": evaluate_regime(df_e["label"].to_numpy(), temp_cal.transform(xgb_raw[rname]), regime_name=rname)["ece"],
                "brier_score": evaluate_regime(df_e["label"].to_numpy(), temp_cal.transform(xgb_raw[rname]), regime_name=rname)["brier_score"],
            }
            for rname, df_e, _ in eval_splits
        },
    })
    xgb_model.save(MODELS_DIR / "xgb_ddi.joblib")
    # Re-save with zlib compression so artifact stays compact for Git & fast CPU loading
    import joblib
    joblib.dump(xgb_model, MODELS_DIR / "xgb_ddi.joblib", compress=3)

    # Extract 10-case error analysis (5 FP + 5 FN) on S1 and S2 using calibrated XGBoost
    def enrich_error_cases(df_e: pd.DataFrame, probs: np.ndarray) -> dict[str, Any]:
        cases = extract_error_cases(df_e, probs, top_k_fp=5, top_k_fn=5, threshold=0.5)
        for bucket in ("false_positives", "false_negatives"):
            for item in cases[bucket]:
                da, db = item["drug_a"], item["drug_b"]
                fa, fb = drug_to_feat[da], drug_to_feat[db]
                item["smiles_a"] = fa.canonical_smiles
                item["smiles_b"] = fb.canonical_smiles
                item["tanimoto"] = round(float(tanimoto_similarity(fa.fingerprint, fb.fingerprint)), 4)
                item["train_deg_a"] = int(bundle.train_degrees.get(da, 0))
                item["train_deg_b"] = int(bundle.train_degrees.get(db, 0))
        return cases

    error_analysis = {
        "model": "XGBoost (Calibrated)",
        "S1": enrich_error_cases(s1_eval_df, xgb_cal["S1"]),
        "S2": enrich_error_cases(s2_eval_df, xgb_cal["S2"]),
    }
    (OUT_DIR / "error_analysis_s1_s2.json").write_text(json.dumps(error_analysis, indent=2), encoding="utf-8")

    # Free huge classical matrices before PyG GNN training
    del X_tr, X_warm_val, X_va, X_s0, X_s1, X_s2
    gc.collect()
    torch.cuda.empty_cache()

    # --- Models 5 & 6: Custom PyG Siamese GIN & Siamese GATv2 (CUDA GPU AMP) ---
    gnn_tr_df = subsample_df(train_fit_df, 130_000, seed=SEED)
    ds_tr = PairGraphDataset(list(zip(gnn_tr_df["drug_a"], gnn_tr_df["drug_b"])), graph_cache, gnn_tr_df["label"].to_numpy(), gnn_tr_df["severity_idx"].to_numpy())
    ds_warm_va = PairGraphDataset(list(zip(warm_val_cls_df["drug_a"], warm_val_cls_df["drug_b"])), graph_cache, warm_val_cls_df["label"].to_numpy(), warm_val_cls_df["severity_idx"].to_numpy())
    ds_va = PairGraphDataset(list(zip(va_cls_df["drug_a"], va_cls_df["drug_b"])), graph_cache, va_cls_df["label"].to_numpy(), va_cls_df["severity_idx"].to_numpy())
    eval_loaders = {
        rname: DataLoader(
            PairGraphDataset(list(zip(df_e["drug_a"], df_e["drug_b"])), graph_cache, df_e["label"].to_numpy(), df_e["severity_idx"].to_numpy()),
            batch_size=512,
            shuffle=False,
            collate_fn=collate_pair_graphs,
        )
        for rname, df_e, _ in eval_splits
    }
    warm_val_loader = DataLoader(ds_warm_va, batch_size=512, shuffle=False, collate_fn=collate_pair_graphs)
    val_loader = DataLoader(ds_va, batch_size=512, shuffle=False, collate_fn=collate_pair_graphs)

    # Class weights for imbalanced Minor/Moderate/Major severities (with 2.0x Major boost)
    pos_sevs = gnn_tr_df.loc[gnn_tr_df["severity_idx"] >= 0, "severity_idx"].to_numpy()
    counts = np.bincount(pos_sevs, minlength=3).astype(np.float64)
    sev_weights = (counts.sum() / np.maximum(counts * 3.0, 1.0)).tolist()
    sev_weights[2] *= 2.0

    gnn_preds_cal: dict[str, dict[str, np.ndarray]] = {}
    gnn_val_cal: dict[str, np.ndarray] = {}
    gnn_sev_preds: dict[str, dict[str, np.ndarray]] = {}
    gnn_calibrators_out: dict[str, Any] = {}

    for backbone, label_name, ckpt_name in [
        ("gin", "SiameseGIN", "siamese_gin.pt"),
        ("gatv2", "SiameseGATv2", "siamese_gatv2.pt"),
    ]:
        log(f"Training {label_name} (CUDA GPU AMP)...")
        gnn = SiameseMolecularGNN(backbone=backbone, hidden_dim=128, embed_dim=128, num_layers=3, heads=4, dropout=0.2)
        hist = train_siamese_gnn(
            gnn,
            ds_tr,
            ds_va,
            epochs=16,
            batch_size=512,
            lr=1e-3,
            weight_decay=1e-4,
            patience=5,
            severity_class_weights=sev_weights,
            severity_weight=0.5,
            focal_gamma=2.0,
            use_amp=True,
            device=device,
            checkpoint_path=MODELS_DIR / ckpt_name,
            seed=SEED,
        )
        log(f"{label_name} best val AUPRC={hist['best_val_auprc']:.4f} at epoch {hist['best_epoch']}")
        warm_val_out = predict_loader(gnn, warm_val_loader, device=device, use_amp=True)
        val_out = predict_loader(gnn, val_loader, device=device, use_amp=True)
        platt = PlattCalibrator().fit(val_out["ddi_probs"], y_va_bin)
        temp = TemperatureCalibrator().fit(val_out["ddi_probs"], y_va_bin)
        reg_cal = RegimeCalibrator().fit(
            warm_val_out["ddi_probs"],
            y_warm_val,
            val_out["ddi_probs"],
            y_va_bin,
            method="platt",
        )
        gnn_val_cal[label_name] = reg_cal.transform(val_out["ddi_probs"], regime="S1")

        raw_d, cal_d, sev_d = {}, {}, {}
        temp_splits_info: dict[str, dict[str, float]] = {}
        for rname, df_e, _ in eval_splits:
            out = predict_loader(gnn, eval_loaders[rname], device=device, use_amp=True)
            raw_d[rname] = out["ddi_probs"]
            cal_d[rname] = reg_cal.transform(out["ddi_probs"], regime=rname)
            sev_d[rname] = out["severity_probs"]
            m_temp = evaluate_regime(df_e["label"].to_numpy(), temp.transform(out["ddi_probs"]), regime_name=rname)
            temp_splits_info[rname] = {"ece": m_temp["ece"], "brier_score": m_temp["brier_score"]}
        gnn_calibrators_out[label_name] = {
            "platt": platt.to_dict(),
            "temperature": temp.to_dict(),
            "regime_calibrator": reg_cal.to_dict(),
            "temperature_splits": temp_splits_info,
        }
        gnn_preds_cal[label_name] = cal_d
        gnn_sev_preds[label_name] = sev_d
        record_eval(label_name, raw_d, cal_d, sev_d, gnn_calibrators_out[label_name])
        save_gnn_checkpoint(gnn, MODELS_DIR / ckpt_name, metadata={"best_val_auprc": hist["best_val_auprc"]})
        del gnn
        gc.collect()
        torch.cuda.empty_cache()

    (MODELS_DIR / "gnn_calibrators.json").write_text(json.dumps(gnn_calibrators_out, indent=2), encoding="utf-8")

    # --- Model 7: Hybrid Ensemble (Calibrated XGBoost + Siamese GATv2) ---
    log("Fitting HybridEnsembleScorer (XGBoost + SiameseGATv2) on validation...")
    hybrid = HybridEnsembleScorer()
    best_alpha = hybrid.fit_alpha(xgb_val_cal, gnn_val_cal["SiameseGATv2"], y_va_bin)
    log(f"HybridEnsemble optimal alpha (XGBoost weight) = {best_alpha:.2f}")
    hyb_cal = {}
    hyb_sev = {}
    for r in ("S0", "S1", "S2"):
        p_h, s_h, _ = hybrid.predict_risk(
            xgb_cal[r], gnn_preds_cal["SiameseGATv2"][r], xgb_sev[r], gnn_sev_preds["SiameseGATv2"][r]
        )
        hyb_cal[r] = p_h
        hyb_sev[r] = s_h
    record_eval("HybridEnsemble", hyb_cal, hyb_cal, hyb_sev, hybrid.to_dict())
    (MODELS_DIR / "hybrid_ensemble.json").write_text(json.dumps(hybrid.to_dict(), indent=2), encoding="utf-8")

    # Save master benchmark JSON & CSV
    (OUT_DIR / "benchmark_results.json").write_text(json.dumps(benchmark_results, indent=2), encoding="utf-8")
    (OUT_DIR / "calibration_audit.json").write_text(json.dumps(calibration_audit, indent=2), encoding="utf-8")
    rows = []
    for mname, rdict in benchmark_results.items():
        for rname, metrics in rdict.items():
            rows.append({"model": mname, "regime": rname, **metrics})
    pd.DataFrame(rows).to_csv(OUT_DIR / "benchmark_table.csv", index=False)

    # --- PU Negative Sampling Ablation: Uniform vs Degree-Matched at 1:1 & 1:3 ---
    log("Running PU negative sampling ablation (Uniform & Degree-Matched at 1:1 & 1:3)...")
    ablation_out: dict[str, Any] = {}
    ablation_configs = [
        ("uniform_1to1", 1, "uniform"),
        ("uniform_1to3", 3, "uniform"),
        ("degree_matched_1to1", 1, "degree_matched"),
        ("degree_matched_1to3", 3, "degree_matched"),
    ]
    for cfg_name, ratio, strat in ablation_configs:
        neg_tr = sample_negatives(bundle.train_pos, tr_drugs, tr_drugs, known_pos, ratio=ratio, strategy=strat, drug_degrees=bundle.train_degrees, seed=SEED)
        neg_va = sample_negatives(bundle.val_pos, va_drugs, sorted(bundle.train_drugs | bundle.val_drugs), known_pos, ratio=ratio, strategy=strat, drug_degrees=None, seed=SEED + 10)
        neg_s0 = sample_negatives(bundle.s0_pos, tr_drugs, tr_drugs, known_pos, ratio=ratio, strategy=strat, drug_degrees=bundle.train_degrees, seed=SEED + 20)
        neg_s1 = sample_negatives(bundle.s1_pos, tr_drugs, te_drugs, known_pos, ratio=ratio, strategy=strat, drug_degrees=None, seed=SEED + 30)
        neg_s2 = sample_negatives(bundle.s2_pos, te_drugs, te_drugs, known_pos, ratio=ratio, strategy=strat, drug_degrees=None, seed=SEED + 40)

        a_tr = subsample_df(assemble_split_dataset(bundle.train_pos, neg_tr), 90_000, seed=SEED)
        a_va = subsample_df(assemble_split_dataset(bundle.val_pos, neg_va), 25_000, seed=SEED)
        a_s0 = subsample_df(assemble_split_dataset(bundle.s0_pos, neg_s0), 25_000, seed=SEED)
        a_s1 = subsample_df(assemble_split_dataset(bundle.s1_pos, neg_s1), 25_000, seed=SEED)
        a_s2 = assemble_split_dataset(bundle.s2_pos, neg_s2)

        deg_a = DrugDegreeBaseline(seed=SEED)
        deg_a.fit(list(zip(a_tr["drug_a"], a_tr["drug_b"])), a_tr["label"].to_numpy(), a_tr["severity_idx"].to_numpy(), bundle.train_degrees)

        X_a_tr = build_feature_matrix(a_tr, drug_to_feat)
        X_a_va = build_feature_matrix(a_va, drug_to_feat)
        xgb_a = XGBoostDDI(n_estimators=220, max_depth=7, learning_rate=0.07, use_gpu=True, early_stopping_rounds=25, seed=SEED)
        xgb_a.fit(X_a_tr, a_tr["label"].to_numpy(), a_tr["severity_idx"].to_numpy(), X_val=X_a_va, y_bin_val=a_va["label"].to_numpy())
        xgb_a.fit_calibrator(X_a_va, a_va["label"].to_numpy(), method="platt")

        ablation_out[cfg_name] = {"DrugDegreeBaseline": {}, "XGBoost": {}}
        for rname, df_e in [("S0", a_s0), ("S1", a_s1), ("S2", a_s2)]:
            p_deg = deg_a.predict_proba(list(zip(df_e["drug_a"], df_e["drug_b"])))
            X_e = build_feature_matrix(df_e, drug_to_feat)
            p_xgb = xgb_a.predict_proba(X_e)
            ablation_out[cfg_name]["DrugDegreeBaseline"][rname] = {
                k: evaluate_regime(df_e["label"].to_numpy(), p_deg, regime_name=rname)[k]
                for k in ("auprc", "auroc", "recall_at_5_fpr")
            }
            ablation_out[cfg_name]["XGBoost"][rname] = {
                k: evaluate_regime(df_e["label"].to_numpy(), p_xgb, regime_name=rname)[k]
                for k in ("auprc", "auroc", "recall_at_5_fpr")
            }
            del X_e
        del X_a_tr, X_a_va, xgb_a, deg_a
        gc.collect()
        torch.cuda.empty_cache()
        log(f"Ablation {cfg_name} done.")

    (OUT_DIR / "ablation_neg_sampling.json").write_text(json.dumps(ablation_out, indent=2), encoding="utf-8")

    # --- Option A: Secondary PyTDC DrugBank DDI Benchmark ---
    pytdc_res = run_pytdc_secondary_benchmark(device=device)
    (OUT_DIR / "pytdc_secondary_benchmark.json").write_text(json.dumps(pytdc_res, indent=2), encoding="utf-8")

    # Report output artifact sizes
    total_mb = 0.0
    for f in sorted(OUT_DIR.rglob("*")):
        if f.is_file():
            sz = f.stat().st_size / (1024 * 1024)
            total_mb += sz
            print(f"  [ARTIFACT] {f.relative_to(OUT_DIR)}: {sz:.2f} MB", flush=True)
    log(f"ALL PIPELINE STAGES COMPLETE! Total artifacts: {total_mb:.2f} MB. Severity labels={SEVERITY_LABELS}")


if __name__ == "__main__":
    main()
