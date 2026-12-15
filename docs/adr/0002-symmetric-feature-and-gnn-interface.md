# ADR-0002: Symmetric Feature and Siamese GNN Interface

- **Status:** Accepted
- **Date:** 2026-12-15

## Context

Drug-Drug Interactions are inherently unordered relationships: evaluating `(Warfarin, Aspirin)` must yield identical probability, severity, risk index, and explanations as `(Aspirin, Warfarin)`. Legacy wrapper libraries (`chemicalx`) hide representation details and cause modern Python/PyTorch dependency conflicts.

## Decision

1. Classical tabular pair representations use strictly symmetric aggregations over 2048-bit Morgan ECFP4 fingerprints ($v_A, v_B$, radius 2 with `bitInfo` provenance) and 5 RDKit descriptors ($d_A, d_B$: MW, LogP, TPSA, HBD, HBA):
   `[v_A + v_B || |v_A - v_B| || v_A * v_B || Tanimoto(v_A, v_B) || d_A + d_B || |d_A - d_B|]`.
2. Deep learning models are implemented natively in PyTorch 2.x + PyTorch Geometric (`SiameseMolecularGNN`) supporting `gin` (`GINEConv`/`GINConv`) and `gatv2` (`GATv2Conv`) shared encoders, global mean+max pooling, and symmetric pair readout `[h_A + h_B || |h_A - h_B| || h_A * h_B]`.
3. Every model exposes separate calibrated binary DDI probability, 3-class Severity Tier distribution (`Minor`, `Moderate`, `Major`), and composite Risk Index.
