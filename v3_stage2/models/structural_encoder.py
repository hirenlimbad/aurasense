"""
Molecular Structural Backbone Featurizer and Encoder:
Extracts intrinsic steric, topological, and pharmacophoric features from 
molecular structures (SMILES) and projects them into a continuous embedding 
h_struct in R^128.

Components:
  - 217 Continuous RDKit Physicochemical Descriptors (molecular surface area,
    polar surface area, flexibility, shape indices, hydrogen bonding donors/acceptors)
  - 512-bit Morgan Extended Connectivity Fingerprints (ECFP4 radius=2) for localized
    functional group motifs.
  - Learnable Structural Projection MLP with LayerNorm and SiLU activation.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

logger = logging.getLogger("StructuralEncoder")


class MolecularStructuralFeaturizer:
    """
    Deterministic structural featurizer converting SMILES to fixed-size numpy feature vectors.
    Total Raw Features: 217 (RDKit Descriptors) + 512 (Morgan ECFP4) = 729 Dimensions.
    """
    def __init__(self, morgan_nbits: int = 512, morgan_radius: int = 2):
        self.morgan_nbits = morgan_nbits
        self.morgan_radius = morgan_radius
        self.desc_names = [name for name, _ in Descriptors._descList]
        self.num_descriptors = len(self.desc_names)
        self.total_raw_dim = self.num_descriptors + self.morgan_nbits
        self._cache = {}

    def featurize_smiles(self, smiles: str) -> np.ndarray:
        if smiles in self._cache:
            return self._cache[smiles]

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            # Fallback zero vector if invalid
            feat = np.zeros(self.total_raw_dim, dtype=np.float32)
            self._cache[smiles] = feat
            return feat

        # 1. 217 RDKit continuous descriptors
        desc_vals = []
        for name, func in Descriptors._descList:
            try:
                v = func(mol)
                if np.isnan(v) or np.isinf(v):
                    v = 0.0
                desc_vals.append(v)
            except Exception:
                desc_vals.append(0.0)

        # 2. 512-bit Morgan fingerprint
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, self.morgan_radius, nBits=self.morgan_nbits)
        fp_vals = np.zeros((self.morgan_nbits,), dtype=np.float32)
        for bit in fp.GetOnBits():
            fp_vals[bit] = 1.0

        raw_feat = np.concatenate([np.array(desc_vals, dtype=np.float32), fp_vals], axis=0)
        self._cache[smiles] = raw_feat
        return raw_feat

    def featurize_batch(self, smiles_list: List[str]) -> np.ndarray:
        return np.stack([self.featurize_smiles(s) for s in smiles_list], axis=0)


_ATOM_NUMS = [6, 7, 8, 16, 9, 17, 35, 53, 15, 5, 14]
_DEGREES = [0, 1, 2, 3, 4, 5]
_FORMAL_CHARGES = [-2, -1, 0, 1, 2]
_HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
_NUM_HS = [0, 1, 2, 3, 4]
_CHIRAL_TAGS = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
]
_BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
_BOND_STEREOS = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOANY,
]

ATOM_FEAT_DIM = (
    (len(_ATOM_NUMS) + 1)
    + (len(_DEGREES) + 1)
    + (len(_FORMAL_CHARGES) + 1)
    + (len(_HYBRIDIZATIONS) + 1)
    + (len(_NUM_HS) + 1)
    + 2
    + (len(_CHIRAL_TAGS) + 1)
    + 2
)  # 45
BOND_FEAT_DIM = (len(_BOND_TYPES) + 1) + 2 + (len(_BOND_STEREOS) + 1)  # 12

_GRAPH_CACHE: Dict[str, Data] = {}


def _one_hot(val, choices: Sequence) -> List[float]:
    vec = [0.0] * (len(choices) + 1)
    try:
        idx = choices.index(val)
    except ValueError:
        idx = len(choices)
    vec[idx] = 1.0
    return vec


def _atom_features(atom: Chem.Atom) -> List[float]:
    return (
        _one_hot(atom.GetAtomicNum(), _ATOM_NUMS)
        + _one_hot(atom.GetTotalDegree(), _DEGREES)
        + _one_hot(atom.GetFormalCharge(), _FORMAL_CHARGES)
        + _one_hot(atom.GetHybridization(), _HYBRIDIZATIONS)
        + _one_hot(atom.GetTotalNumHs(), _NUM_HS)
        + [float(atom.GetIsAromatic()), float(atom.IsInRing())]
        + _one_hot(atom.GetChiralTag(), _CHIRAL_TAGS)
        + [atom.GetMass() * 0.01, float(atom.GetTotalValence()) * 0.1]
    )


def _bond_features(bond: Chem.Bond) -> List[float]:
    return (
        _one_hot(bond.GetBondType(), _BOND_TYPES)
        + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
        + _one_hot(bond.GetStereo(), _BOND_STEREOS)
    )


def smiles_to_pyg_data(smiles: str) -> Data:
    """Convert a SMILES string to a cached PyG Data graph with atom & bond features."""
    key = smiles or ""
    cached = _GRAPH_CACHE.get(key)
    if cached is not None:
        return cached

    mol = Chem.MolFromSmiles(key) if key else None
    if mol is None or mol.GetNumAtoms() == 0:
        data = Data(
            x=torch.zeros((1, ATOM_FEAT_DIM), dtype=torch.float32),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0, BOND_FEAT_DIM), dtype=torch.float32),
        )
        _GRAPH_CACHE[key] = data
        return data

    x = torch.tensor([_atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float32)
    edges: List[List[int]] = []
    edge_attrs: List[List[float]] = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bf = _bond_features(bond)
        edges.append([i, j])
        edges.append([j, i])
        edge_attrs.append(bf)
        edge_attrs.append(bf)

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_FEAT_DIM), dtype=torch.float32)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    _GRAPH_CACHE[key] = data
    return data


def batch_smiles_to_pyg(
    smiles_list: Sequence[Optional[str]],
    device: Optional[torch.device] = None,
) -> Batch:
    """Build a PyG Batch from a sequence of SMILES strings using the in-memory graph cache."""
    graphs = [smiles_to_pyg_data(s or "") for s in smiles_list]
    batch = Batch.from_data_list(graphs)
    if device is not None:
        batch = batch.to(device)
    return batch


class MolecularGraphBackbone(nn.Module):
    """4-layer GINEConv message-passing network with Mean+Max global pooling."""

    def __init__(
        self,
        atom_dim: int = ATOM_FEAT_DIM,
        edge_dim: int = BOND_FEAT_DIM,
        gnn_dim: int = 128,
        out_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.atom_proj = nn.Sequential(
            nn.Linear(atom_dim, gnn_dim),
            nn.LayerNorm(gnn_dim),
            nn.SiLU(),
        )
        self.edge_proj = nn.Linear(edge_dim, gnn_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(gnn_dim, gnn_dim * 2),
                nn.SiLU(),
                nn.Linear(gnn_dim * 2, gnn_dim),
            )
            self.convs.append(GINEConv(nn=mlp, edge_dim=gnn_dim, train_eps=True))
            self.norms.append(nn.LayerNorm(gnn_dim))
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Sequential(
            nn.Linear(gnn_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, graph_batch: Batch) -> torch.Tensor:
        h = self.atom_proj(graph_batch.x)
        edge_attr = self.edge_proj(graph_batch.edge_attr)
        for conv, norm in zip(self.convs, self.norms):
            h_res = conv(h, graph_batch.edge_index, edge_attr)
            h = h + self.dropout(torch.nn.functional.silu(norm(h_res)))
        pooled = torch.cat(
            [
                global_mean_pool(h, graph_batch.batch),
                global_max_pool(h, graph_batch.batch),
            ],
            dim=-1,
        )
        return self.readout(pooled)


class MolecularStructuralEncoder(nn.Module):
    """
    Hybrid Molecular Structural Backbone projecting 729-D RDKit/Morgan descriptors
    fused with a 4-layer GINEConv molecular graph encoder into h_struct in R^128.
    """
    def __init__(
        self,
        raw_dim: int = 729,
        struct_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.10,
        use_gnn: bool = True,
        gnn_dim: int = 128,
        gnn_layers: int = 4,
    ):
        super().__init__()
        self.raw_dim = raw_dim
        self.struct_dim = struct_dim
        self.use_gnn = use_gnn

        # Input Normalization and Multi-Layer Projection for tabular RDKit + Morgan
        self.net = nn.Sequential(
            nn.BatchNorm1d(raw_dim),
            nn.Linear(raw_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, struct_dim),
            nn.LayerNorm(struct_dim)
        )

        if self.use_gnn:
            self.gnn = MolecularGraphBackbone(
                atom_dim=ATOM_FEAT_DIM,
                edge_dim=BOND_FEAT_DIM,
                gnn_dim=gnn_dim,
                out_dim=struct_dim,
                num_layers=gnn_layers,
                dropout=dropout,
            )
            self.fusion_gate = nn.Linear(struct_dim * 2, struct_dim)
            self.fusion_norm = nn.LayerNorm(struct_dim)

    def forward(
        self,
        x_raw: torch.Tensor,
        smiles: Optional[Sequence[Optional[str]]] = None,
        graph_batch: Optional[Batch] = None,
    ) -> torch.Tensor:
        """
        Args:
          x_raw: Tensor of shape (..., raw_dim)
          smiles: Optional flat sequence of SMILES matching leading batch size
          graph_batch: Optional pre-batched PyG Batch matching leading batch size
        Returns:
          h_struct: Tensor of shape (..., struct_dim)
        """
        orig_shape = x_raw.shape[:-1]
        flat_x = torch.nan_to_num(x_raw.reshape(-1, self.raw_dim), nan=0.0, posinf=1e6, neginf=-1e6)
        # Smooth signed log1p compression on continuous RDKit descriptors (first 217 dims)
        # prevents extreme topological indices (e.g. Ipc ~ 1e5+) from distorting BatchNorm variance
        # while keeping the trailing binary Morgan fingerprint bits unchanged.
        if self.raw_dim > 217:
            cont = flat_x[:, :217]
            bits = flat_x[:, 217:]
            cont_compressed = torch.sign(cont) * torch.log1p(torch.abs(cont))
            if self.training:
                # Decision 5: Stochastic Morgan ECFP bit-block dropout (p=0.50)
                # Forces the encoder to rely on scaffold-invariant continuous descriptors + GNN.
                keep_mask = (torch.rand((bits.size(0), 1), device=bits.device) >= 0.50).float()
                bits = bits * keep_mask * 2.0
            flat_x = torch.cat([cont_compressed, bits], dim=-1)
        h_tab = self.net(flat_x)

        if self.use_gnn and (graph_batch is not None or smiles is not None):
            if graph_batch is None:
                graph_batch = batch_smiles_to_pyg(smiles, device=flat_x.device)
            else:
                graph_batch = graph_batch.to(flat_x.device)
            h_gnn = self.gnn(graph_batch)
            gate = torch.sigmoid(self.fusion_gate(torch.cat([h_tab, h_gnn], dim=-1)))
            h_flat = self.fusion_norm(gate * h_gnn + (1.0 - gate) * h_tab)
        else:
            h_flat = h_tab

        return h_flat.reshape(*orig_shape, self.struct_dim)
