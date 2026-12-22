#!/usr/bin/env python3
"""
Pillar 2 (v4): Expanded Perfumery Semantic Classifier (~4,500+ Molecules)
=========================================================================
Trains a multi-label L2-regularized LogisticRegression semantic head over the
fused representation:
    F_v4(mol) = [ Z_w (64-D Stage 2 whitened manifold) || F_struct (290-D RDKit + SMARTS + Morgan) ]

Trained on the union of `stage2_semantic_dataset.pt` (3,927 molecules, 118 descriptors)
and `pyrfume` Leffingwell (3,522 molecules, 113 descriptors), evaluated on a held-out
20% validation split, and exported to:
    v3_stage3/data/v4_semantic_classifier.joblib
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any

import joblib
import numpy as np
import pyrfume
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.calibrate_expanded_vocabulary import PERFUMER_CATEGORIES
from v3_stage3.models.semantic_features import featurize_semantic_extra
from v3_stage3.models.train_odt_predictor import featurize_odt_smiles
from v3_stage3.models.user_semantic_engine import UserSemanticEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BuildV4SemanticClassifier")

EXCLUDED_DESCRIPTORS = {"odorless", "chemical", "bland", "weak", "mild", "neutral"}

# Expanded keyword mapping for the 16 perfumery coarse families
V4_COARSE_KEYWORDS: Dict[str, List[str]] = {
    "Citrus Top Note": ["citrus", "lemon", "lime", "grapefruit", "orange", "bergamot", "mandarin", "tangerine", "citronella", "lemongrass", "verbena", "petitgrain"],
    "Fruity Fresh Note": ["fruity", "apple", "berry", "pineapple", "banana", "pear", "peach", "apricot", "melon", "plum", "strawberry", "tropical", "tropical-fruit", "cherry", "grape", "raspberry", "blackcurrant", "black currant", "mango", "blueberry", "kiwi", "juicy"],
    "Green / Herbal Note": ["green", "herbal", "grassy", "mint", "minty", "menthol", "peppermint", "cooling", "leafy", "camphoreous", "camphoraceous", "pine", "tea", "cucumber", "eucalyptus", "galbanum", "sage", "foliage", "juniper", "bayleaf", "tarragon", "artemisia", "celery", "bell pepper", "terpenic"],
    "Floral Heart Note": ["floral", "jasmine", "jasmin", "violet", "chamomile", "orris", "neroli", "muguet", "lavender", "hyacinth", "ylang", "lily", "powdery", "tuberose", "cyclamen", "gardenia", "magnolia", "cherry-blossom", "narcissus", "sweet-pea", "osmanthus", "hawthorn", "linden", "indolic"],
    "Rose / Rosy Note": ["rose", "rosy", "geranium"],
    "Spicy Warm Note": ["spicy", "cinnamon", "warm", "aromatic", "anisic", "pungent", "clove", "peppery", "nutmeg", "cumin", "coriander", "saffron", "licorice"],
    "Woody Base Note": ["woody", "dry", "cedar", "cedarwood", "sandalwood", "vetiver", "oak", "rooty"],
    "Earthy / Patchouli Note": ["earthy", "musty", "mushroom", "patchouli", "mossy", "fungal"],
    "Balsamic / Amber Note": ["balsamic", "amber", "ambergris", "benzoin", "resinous"],
    "Tonka / Coumarin Note": ["coumarinic", "coumarin", "tonka", "hay", "almond"],
    "Gourmand / Sweet Note": ["caramellic", "caramel", "gourmand", "vanilla", "honey", "maple", "chocolate", "cocoa", "coconut", "milky", "creamy", "buttery", "dairy", "lactonic", "butterscotch"],
    "Musky / Animalic Note": ["musk", "musk like", "animal", "animal like", "powdery_clean", "cashmere", "clean"],
    "Aldehydic / Sparkling Note": ["aldehydic", "ethereal", "fresh", "fatty", "soapy"],
    "Marine / Aquatic Note": ["marine", "ozone", "ozonic", "aquatic", "watery", "melon", "cucumber", "seaweed", "honeydew"],
    "Nutty / Pyrazine Note": ["nutty", "roasted", "bread", "coffee", "hazelnut", "popcorn", "malty", "burnt", "peanut"],
    "Leather / Smoky Note": ["leathery", "smoky", "tobacco", "tobacco like", "phenolic", "medicinal", "rubbery"],
}

MALODOR_KEYWORDS: Dict[str, List[str]] = {
    "Rancid / Sweaty Off-Note": ["cheesy", "sweaty", "rancid", "fecal", "vomit", "putrid", "butyric", "sour"],
    "Sulfurous / Thiol Off-Note": ["sulfurous", "onion", "garlic", "cabbage", "catty"],
}

# Step 1: Curated Two-Tier Taxonomy (Coarse Family -> Specific Specialist Sub-Notes)
# Generic parent mirrors and non-specific modifiers are excluded from specialist sub-note targets.
COARSE_MIRROR_STOPWORDS = {
    "citrus", "fruity", "green", "herbal", "floral", "rose", "rosy",
    "spicy", "woody", "earthy", "balsamic", "gourmand",
    "sweet", "fresh", "dry", "warm", "oily", "fatty", "waxy",
    "pungent", "sharp", "mild", "odorless", "chemical", "bland", "weak", "neutral",
}

COARSE_SPECIALIST_TAXONOMY: Dict[str, Dict[str, Dict[str, Any]]] = {
    "Citrus Top Note": {
        "Orange / Mandarin": {
            "keywords": ["orange", "mandarin", "tangerine"],
            "exemplars": ["CC1=CC[C@@H](CC1)C(=C)C", "CCCCCCCC=O", "CCCCCCCCCC=O"],
        },
        "Grapefruit": {
            "keywords": ["grapefruit"],
            "exemplars": ["CC1=CCC(CC1)C(C)(C)S", "CC1=CC(=O)CC(C1)C(=C)C"],
        },
        "Lemon / Verbena": {
            "keywords": ["lemon", "lime", "verbena", "lemongrass", "citronella"],
            "exemplars": ["CC(=CCC/C(=C/C=O)/C)C", "CC(CCC=C(C)C)CC=O"],
        },
        "Bergamot / Petitgrain": {
            "keywords": ["bergamot", "petitgrain"],
            "exemplars": ["CC(=CCCC(C)(C=C)OC(=O)C)C", "CC(=CCC[C@@](C)(C=C)O)C"],
        },
    },
    "Fruity Fresh Note": {
        "Apple / Pear": {
            "keywords": ["apple", "pear"],
            "exemplars": ["CCCCCCOC(=O)C", "CC1(OCCO1)CC(=O)OCC", "CCCC(=O)OCC"],
        },
        "Peach / Apricot": {
            "keywords": ["peach", "apricot", "plum"],
            "exemplars": ["CCCCCCCC1CCC(=O)O1", "CCCCCCC1CCC(=O)O1"],
        },
        "Tropical / Pineapple": {
            "keywords": ["tropical", "tropical-fruit", "pineapple", "banana", "mango", "kiwi"],
            "exemplars": ["CC(=O)OCCC(C)C", "CCCCCC(=O)OCC", "CCCC(=O)OCC=C"],
        },
        "Berry / Blackcurrant": {
            "keywords": ["berry", "strawberry", "raspberry", "black currant", "blackcurrant", "blueberry"],
            "exemplars": ["CC(=O)CCc1ccc(O)cc1", "CCOC(=O)C1(C)OC1(C)c2ccccc2"],
        },
        "Cherry / Grape": {
            "keywords": ["cherry", "grape"],
            "exemplars": ["COC(=O)c1ccccc1N", "Cc1ccc(C=O)cc1"],
        },
        "Melon": {
            "keywords": ["melon", "juicy"],
            "exemplars": ["CC(CCCC=C(C)C)CC=O"],
        },
    },
    "Green / Herbal Note": {
        "Mint / Cooling": {
            "keywords": ["mint", "minty", "menthol", "peppermint", "cooling"],
            "exemplars": ["CC1CCC(C(C1)O)C(C)C", "CC1=CC[C@H](CC1=O)C(=C)C"],
        },
        "Camphor / Eucalyptus": {
            "keywords": ["camphoreous", "camphoraceous", "eucalyptus", "sage"],
            "exemplars": ["CC1(C2CCC(O1)(CC2)C)C", "CC1(C2CCC1(C(=O)C2)C)C"],
        },
        "Cut Grass / Leafy": {
            "keywords": ["leafy", "grassy", "foliage", "galbanum", "cucumber", "celery", "bell pepper"],
            "exemplars": ["CC/C=C\\CCO", "CCC(C)C(=NO)CC"],
        },
        "Pine / Conifer": {
            "keywords": ["pine", "terpenic", "juniper"],
            "exemplars": ["CC1=CCC2CC1C2(C)C", "CC(=O)OC1CC2CCC1(C2(C)C)C"],
        },
        "Tea / Aromatic Herb": {
            "keywords": ["tea", "tarragon", "artemisia", "bayleaf"],
            "exemplars": ["COc1ccc(CC=C)cc1", "CC(=CCCC(C)(C=C)O)C"],
        },
    },
    "Floral Heart Note": {
        "Jasmine / White Floral": {
            "keywords": ["jasmine", "jasmin", "tuberose", "gardenia", "ylang", "magnolia", "narcissus", "indolic"],
            "exemplars": ["CCCCCC1C(CC(=O)1)CC(=O)OC", "CC(=O)OCC1=CC=CC=C1", "c1ccc2[nH]ccc2c1"],
        },
        "Violet / Orris": {
            "keywords": ["violet", "orris"],
            "exemplars": ["CC1=CCCC(C1/C=C/C(=O)C)(C)C", "CC1=C(C(CCC1)(C)C)/C=C/C(=O)C"],
        },
        "Orange Blossom / Neroli": {
            "keywords": ["neroli", "petitgrain", "orange"],
            "exemplars": ["COC(=O)c1ccccc1N", "CC(=CCCC(C)(C=C)O)C"],
        },
        "Muguet / Lily": {
            "keywords": ["muguet", "lily", "cyclamen", "hyacinth", "linden", "sweet-pea"],
            "exemplars": ["CC(CCCC(C)(C)O)CC=O", "CC(Cc1ccc(C(C)(C)C)cc1)C=O"],
        },
        "Lavender / Chamomile": {
            "keywords": ["lavender", "chamomile"],
            "exemplars": ["CC(=CCCC(C)(C=C)OC(=O)C)C", "CC(=CCC[C@@](C)(C=C)O)C"],
        },
        "Powdery Heliotrope": {
            "keywords": ["powdery", "hawthorn", "cherry-blossom", "osmanthus"],
            "exemplars": ["COc1ccc(CO)cc1", "O=Cc1ccc2OCOc2c1"],
        },
    },
    "Rose / Rosy Note": {
        "Damask Rose": {
            "keywords": ["honey", "balsamic", "floral"],
            "exemplars": ["c1ccccc1CCO", "CC(C)=CCCC(C)=CCO"],
        },
        "Fresh Geranium Rose": {
            "keywords": ["geranium", "green", "leafy", "mint", "herbal"],
            "exemplars": ["CC(CCC=C(C)C)CCO", "CC(=CCC/C(=C\\CO)/C)C"],
        },
        "Fruity Tea Rose": {
            "keywords": ["fruity", "apple", "apricot", "plum", "citrus"],
            "exemplars": ["CC(=CCC/C(=C/COC(=O)C)/C)C", "CC(=O)OCCc1ccccc1"],
        },
    },
    "Spicy Warm Note": {
        "Clove": {
            "keywords": ["clove", "phenolic", "medicinal"],
            "exemplars": ["COC1=C(C=CC(=C1)CC=C)O", "C/C=C/c1ccc(O)c(OC)c1"],
        },
        "Cinnamon / Cassia": {
            "keywords": ["cinnamon"],
            "exemplars": ["O=C/C=C/c1ccccc1", "CC(=O)OCC=Cc1ccccc1"],
        },
        "Anise / Licorice": {
            "keywords": ["anisic", "licorice"],
            "exemplars": ["COc1ccc(C=O)cc1", "COc1ccc(/C=C/C)cc1"],
        },
        "Cardamom / Warm Spice": {
            "keywords": ["aromatic", "peppery", "nutmeg", "cumin", "coriander", "saffron"],
            "exemplars": ["CC(=O)OC(C)(C)C1CCC(=CC1)C", "CC1=C(C(=O)CC1(C)C)C=O"],
        },
    },
    "Woody Base Note": {
        "Cedarwood / Dry Wood": {
            "keywords": ["cedarwood", "cedar", "camphoreous", "dry"],
            "exemplars": ["CC1CCC2C13CCC(C2(C)C)(CC3)O", "CC1=CCC2C1(C3(CCC2C3)C)C"],
        },
        "Sandalwood / Creamy Wood": {
            "keywords": ["sandalwood", "creamy", "milky", "balsamic"],
            "exemplars": ["CC(=CCCC1(C)C2CCC(C2)C1=C)CO", "CC(C=CC1C(C)CCCC1(C)C)CO"],
        },
        "Vetiver / Orris Root": {
            "keywords": ["vetiver", "orris", "earthy", "rooty", "oak"],
            "exemplars": ["CC1=CCCC(C1/C=C/C(=O)C)(C)C", "CC1=C2CC(C)CCC2C(C)(C)C1=O"],
        },
        "Pine / Cypress Wood": {
            "keywords": ["pine", "terpenic"],
            "exemplars": ["CC(=O)OC1CC2CCC1(C2(C)C)C", "CC1=CCC2CC1C2(C)C"],
        },
        "Amberwood / Cashmere": {
            "keywords": ["amber", "musk", "violet"],
            "exemplars": ["CC1=CCCC(C1C(=O)C)(C)C", "CC1(CCCC2(C1CCC3(C2CCC(O3)(C)C)C)C)C"],
        },
    },
    "Earthy / Patchouli Note": {
        "Patchouli": {
            "keywords": ["patchouli", "camphoreous", "woody", "balsamic"],
            "exemplars": ["CC1CCC2(C(C1)C3(CCC2C3(C)C)O)C"],
        },
        "Mossy / Forest Floor": {
            "keywords": ["mushroom", "mossy", "fungal", "green"],
            "exemplars": ["CCCCCC(O)C=C"],
        },
        "Damp Soil / Petrichor": {
            "keywords": ["musty"],
            "exemplars": ["CC1CCCC2(C1(CCCC2)O)C"],
        },
    },
    "Balsamic / Amber Note": {
        "Amber / Ambergris": {
            "keywords": ["amber", "ambergris", "woody", "musk"],
            "exemplars": ["CC1(CCCC2(C1CCC3(C2CCC(O3)(C)C)C)C)C"],
        },
        "Benzoin / Vanilla Resin": {
            "keywords": ["vanilla", "honey", "creamy", "cinnamon", "benzoin"],
            "exemplars": ["O=C(OCc1ccccc1)c2ccccc2O", "O=C(OCc1ccccc1)c2ccccc2"],
        },
        "Incense / Resinous": {
            "keywords": ["pine", "phenolic", "smoky", "earthy", "resinous"],
            "exemplars": ["CC1=CCC2CC1C2(C)C", "COc1cc(C=O)ccc1O"],
        },
    },
    "Tonka / Coumarin Note": {
        "Bitter Almond / Cherry": {
            "keywords": ["almond", "cherry"],
            "exemplars": ["O=Cc1ccccc1", "Cc1ccc(C=O)cc1"],
        },
        "Tonka Bean / Coumarin": {
            "keywords": ["coumarinic", "coumarin", "tonka"],
            "exemplars": ["O=C1OC2=CC=CC=C2C=C1", "O=C1CCc2ccccc2O1"],
        },
        "Sweet Hay": {
            "keywords": ["hay", "herbal", "tobacco"],
            "exemplars": ["O=C1OC2=CC=CC=C2C=C1"],
        },
    },
    "Gourmand / Sweet Note": {
        "Vanilla": {
            "keywords": ["vanilla"],
            "exemplars": ["COC1=C(C=CC(=C1)C=O)O", "CCOc1cc(C=O)ccc1O"],
        },
        "Caramel / Cotton Candy": {
            "keywords": ["caramellic", "caramel", "butterscotch", "maple"],
            "exemplars": ["CCc1occc(=O)c1O", "CC1=C(O)C(=O)C=CO1", "CC1=C(C(=O)OC1C)O"],
        },
        "Coconut / Milky Lactonic": {
            "keywords": ["coconut", "milky", "creamy", "dairy", "buttery", "lactonic"],
            "exemplars": ["CCCCCC1CCC(=O)O1", "CCCCC1CCC(=O)O1"],
        },
        "Cocoa / Dark Chocolate": {
            "keywords": ["cocoa", "chocolate"],
            "exemplars": ["CC(C)CC(=O)c1ccccc1", "Cc1cnc(C)c(C)n1"],
        },
        "Honey": {
            "keywords": ["honey"],
            "exemplars": ["O=C(O)Cc1ccccc1", "CC(=O)OCCc1ccccc1"],
        },
    },
    "Musky / Animalic Note": {
        "Clean White Musk": {
            "keywords": ["musk", "musk like", "powdery_clean", "clean", "cashmere"],
            "exemplars": ["O=C1CCCCCCCCCCC(=O)OCCO1", "CC1COc2cc3c(cc21)C(C(C3(C)C)C)(C)C", "O=C1CCCCCCCCCCCCCCO1"],
        },
        "Animalic / Civet-Indolic": {
            "keywords": ["animal", "animal like", "leathery", "phenolic", "indolic"],
            "exemplars": ["O=C1CCCCCCC/C=C\\CCCCCCC1", "Cc1c[nH]c2ccccc12", "c1ccc2[nH]ccc2c1"],
        },
    },
    "Aldehydic / Sparkling Note": {
        "Sparkling Citrus Aldehyde": {
            "keywords": ["aldehydic", "citrus", "orange", "soapy"],
            "exemplars": ["CCCCCCCC=O", "CCCCCCCCCC=O", "CCCCCCCCCCCC=O"],
        },
        "Ethereal / Sparkling Lift": {
            "keywords": ["ethereal", "fruity"],
            "exemplars": ["CCOC(C)=O", "CC(=O)OCCC(C)C"],
        },
        "Waxy / Fatty Aldehyde": {
            "keywords": ["fatty", "waxy"],
            "exemplars": ["CCCCCCCCCCC=O", "CCCCCCCCCCCC=O"],
        },
    },
    "Marine / Aquatic Note": {
        "Ozonic / Sea Breeze": {
            "keywords": ["ozone", "ozonic", "marine", "watery"],
            "exemplars": ["CC1=CC2=C(CC1=O)OCC(=O)C2", "CC(Cc1ccc2c(c1)OCO2)C=O"],
        },
        "Cucumber / Melon": {
            "keywords": ["melon", "cucumber", "honeydew"],
            "exemplars": ["CC/C=C\\CCCCC=O", "CC(CCCC=C(C)C)CC=O"],
        },
    },
    "Nutty / Pyrazine Note": {
        "Roasted Coffee / Espresso": {
            "keywords": ["coffee", "roasted", "burnt"],
            "exemplars": ["SCc1ccco1", "CCc1nc(C)cnc1C"],
        },
        "Hazelnut / Praline": {
            "keywords": ["hazelnut", "nutty", "peanut"],
            "exemplars": ["Cc1nccnc1C", "CCC(=O)C1=C(O)C(C)=CO1"],
        },
        "Toasted Bread / Popcorn": {
            "keywords": ["popcorn", "bread", "malty"],
            "exemplars": ["CC(=O)c1nccnc1", "CC(=O)c1cccnc1"],
        },
    },
    "Leather / Smoky Note": {
        "Birch Tar / Smoked Wood": {
            "keywords": ["smoky", "phenolic", "medicinal"],
            "exemplars": ["COc1ccccc1O", "Cc1ccc(O)c(OC)c1"],
        },
        "Suede / Leather": {
            "keywords": ["leathery", "rubbery"],
            "exemplars": ["CC(C)Cc1ccc2ncccc2c1", "CC(C)(C)c1ccc(O)cc1"],
        },
        "Tobacco Leaf": {
            "keywords": ["tobacco", "tobacco like"],
            "exemplars": ["CC1=C(C(=O)CC1(C)C)C=O", "O=C1OC2=CC=CC=C2C=C1"],
        },
    },
}


def _multilabel_pairwise_ranking_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 1.5,
    margin: float = 0.5,
) -> torch.Tensor:
    """
    Prior-free joint multi-label pairwise ranking loss (Circle / ZLPR-style softplus margin).
    For each molecule, pushes all active descriptors' logits above all inactive descriptors'
    logits on one shared logit scale, independent of catalog class priors.
    """
    pos_mask = targets > 0.5
    neg_mask = ~pos_mask
    valid_pair = pos_mask.unsqueeze(2) & neg_mask.unsqueeze(1)
    if int(valid_pair.sum().item()) == 0:
        return (logits.sum() * 0.0)
    diff = gamma * (logits.unsqueeze(1) - logits.unsqueeze(2) + margin)
    pair_loss = F.softplus(diff)
    rank_loss = (pair_loss * valid_pair.float()).sum() / valid_pair.sum().clamp(min=1)
    center_reg = 1e-3 * (logits.mean(dim=-1) ** 2).mean()
    return rank_loss + center_reg


def _train_multitask_mlp(
    X_tr: np.ndarray,
    Y_coarse: np.ndarray,
    Y_fine: np.ndarray,
    seed: int = 42,
    scaf_tr: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Trains a shared Residual + LayerNorm MLP jointly on coarse + fine olfactory descriptors
    using a scaffold-grouped 12% early-stopping split of X_tr (zero val leakage) and
    a prior-free joint multi-label pairwise ranking loss.
    Architecture: in_dim -> 256 (+ ResBlock 256->256) -> 128 -> [coarse, fine].
    Returns plain NumPy weights for zero-dependency inference.
    """
    torch.manual_seed(seed)
    n = X_tr.shape[0]
    if scaf_tr is not None and len(set(scaf_tr)) >= 10:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.12, random_state=seed)
        tr_idx, va_idx = next(gss.split(X_tr, groups=scaf_tr))
    else:
        rng = np.random.RandomState(seed)
        perm = rng.permutation(n)
        n_subval = max(64, int(0.12 * n))
        va_idx, tr_idx = perm[:n_subval], perm[n_subval:]

    x_t = torch.from_numpy(X_tr[tr_idx]).float()
    yc_t = torch.from_numpy(Y_coarse[tr_idx]).float()
    yf_t = torch.from_numpy(Y_fine[tr_idx]).float()
    x_v = torch.from_numpy(X_tr[va_idx]).float()
    yc_v = torch.from_numpy(Y_coarse[va_idx]).float()

    in_dim = X_tr.shape[1]
    n_c = Y_coarse.shape[1]
    n_f = Y_fine.shape[1]

    class ResidualMultiTaskMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(in_dim, 256)
            self.ln1 = nn.LayerNorm(256)
            self.fc_res = nn.Linear(256, 256)
            self.ln_res = nn.LayerNorm(256)
            self.fc2 = nn.Linear(256, 128)
            self.ln2 = nn.LayerNorm(128)
            self.drop_in = nn.Dropout(0.20)
            self.drop = nn.Dropout(0.35)
            self.act = nn.GELU()
            self.head_c = nn.Linear(128, n_c)
            self.head_f = nn.Linear(128, n_f)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            h0 = self.drop(self.act(self.ln1(self.fc1(self.drop_in(x)))))
            h1 = h0 + self.drop(self.act(self.ln_res(self.fc_res(h0))))
            h2 = self.drop(self.act(self.ln2(self.fc2(h1))))
            return self.head_c(h2), self.head_f(h2)

    model = ResidualMultiTaskMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=55)

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    batch_size = 128

    for epoch in range(55):
        model.train()
        order = torch.randperm(x_t.shape[0])
        for start in range(0, x_t.shape[0], batch_size):
            b = order[start : start + batch_size]
            lc, lf = model(x_t[b])
            loss_c = _multilabel_pairwise_ranking_loss(lc, yc_t[b], gamma=1.5, margin=0.5)
            loss_f = _multilabel_pairwise_ranking_loss(lf, yf_t[b], gamma=1.5, margin=0.5)
            loss = loss_c + 0.40 * loss_f
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vc, _ = model(x_v)
            vloss = float(_multilabel_pairwise_ranking_loss(vc, yc_v, gamma=1.5, margin=0.5).item())
            if vloss < best_loss:
                best_loss = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return {
        "fc1_w": model.fc1.weight.detach().numpy().astype(np.float32),
        "fc1_b": model.fc1.bias.detach().numpy().astype(np.float32),
        "ln1_w": model.ln1.weight.detach().numpy().astype(np.float32),
        "ln1_b": model.ln1.bias.detach().numpy().astype(np.float32),
        "fc_res_w": model.fc_res.weight.detach().numpy().astype(np.float32),
        "fc_res_b": model.fc_res.bias.detach().numpy().astype(np.float32),
        "ln_res_w": model.ln_res.weight.detach().numpy().astype(np.float32),
        "ln_res_b": model.ln_res.bias.detach().numpy().astype(np.float32),
        "fc2_w": model.fc2.weight.detach().numpy().astype(np.float32),
        "fc2_b": model.fc2.bias.detach().numpy().astype(np.float32),
        "ln2_w": model.ln2.weight.detach().numpy().astype(np.float32),
        "ln2_b": model.ln2.bias.detach().numpy().astype(np.float32),
        "head_c_w": model.head_c.weight.detach().numpy().astype(np.float32),
        "head_c_b": model.head_c.bias.detach().numpy().astype(np.float32),
        "head_f_w": model.head_f.weight.detach().numpy().astype(np.float32),
        "head_f_b": model.head_f.bias.detach().numpy().astype(np.float32),
    }


def _mlp_forward_logits(w: Dict[str, Any], X: np.ndarray, return_fine: bool = False):
    """Pure NumPy/PyTorch-identical inference for Residual/LayerNorm MLP logits."""
    def ln(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> np.ndarray:
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        return ((x - mu) / np.sqrt(var + 1e-5)) * gamma + beta

    def gelu(x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))

    h0 = gelu(ln(X @ w["fc1_w"].T + w["fc1_b"], w["ln1_w"], w["ln1_b"]))
    if "fc_res_w" in w:
        h1 = h0 + gelu(ln(h0 @ w["fc_res_w"].T + w["fc_res_b"], w["ln_res_w"], w["ln_res_b"]))
    else:
        h1 = h0
    h2 = gelu(ln(h1 @ w["fc2_w"].T + w["fc2_b"], w["ln2_w"], w["ln2_b"]))
    lc = h2 @ w["head_c_w"].T + w["head_c_b"]
    if return_fine and "head_f_w" in w:
        return lc, h2 @ w["head_f_w"].T + w["head_f_b"]
    return lc


def main() -> None:
    dataset_path = PROJECT_ROOT / "v3_stage2" / "data" / "stage2_semantic_dataset.pt"
    out_path = PROJECT_ROOT / "v3_stage3" / "data" / "v4_semantic_classifier.joblib"

    logger.info(f"Loading Stage 2 semantic dataset from {dataset_path}")
    ds = torch.load(dataset_path, map_location="cpu", weights_only=False)
    s2_descs: List[str] = [d.lower() for d in ds["descriptor_names"]]
    s2_samples: List[Dict[str, Any]] = ds["samples"]

    # Unified descriptor vocabulary
    mol_records: Dict[str, Dict[str, Any]] = {}
    for s in s2_samples:
        mol = Chem.MolFromSmiles(s["smiles"])
        if mol is None:
            continue
        can = Chem.MolToSmiles(mol, isomericSmiles=False)
        active = {s2_descs[i] for i, v in enumerate(s["y_semantic"]) if float(v) > 0.5}
        if can not in mol_records:
            mol_records[can] = {"smiles": s["smiles"], "descs": set(), "split": s.get("split", "train")}
        mol_records[can]["descs"].update(active)

    # Merge Leffingwell from pyrfume
    mol_l = pyrfume.load_data("leffingwell/molecules.csv")
    beh_l = pyrfume.load_data("leffingwell/behavior.csv")
    lf_cols = [c.lower() for c in beh_l.columns]
    for cid, row in mol_l.iterrows():
        smi = row.get("IsomericSMILES")
        if not isinstance(smi, str) or cid not in beh_l.index:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        can = Chem.MolToSmiles(mol, isomericSmiles=False)
        active = {lf_cols[i] for i, v in enumerate(beh_l.loc[cid].values) if float(v) > 0.5}
        if can not in mol_records:
            mol_records[can] = {"smiles": smi, "descs": set(), "split": "train"}
        mol_records[can]["descs"].update(active)

    # Merge GoodScents (4,565 molecules) & IFRA 2019 (1,060 molecules) from pyrfume
    for ds_name in ["goodscents", "ifra_2019"]:
        try:
            mol_g = pyrfume.load_data(f"{ds_name}/molecules.csv")
            beh_g = pyrfume.load_data(f"{ds_name}/behavior.csv")
            for cid, row in mol_g.iterrows():
                smi = row.get("IsomericSMILES") or row.get("SMILES")
                if not isinstance(smi, str) or cid not in beh_g.index:
                    continue
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue
                can = Chem.MolToSmiles(mol, isomericSmiles=False)
                b_row = beh_g.loc[cid]
                if hasattr(b_row, "iloc") and b_row.ndim > 1:
                    b_row = b_row.iloc[0]
                active = set()
                if "Descriptors" in beh_g.columns:
                    raw_d = str(b_row.get("Descriptors", ""))
                    for tok in raw_d.split(";"):
                        tok = tok.strip().lower()
                        if tok:
                            active.add(tok)
                else:
                    for col in beh_g.columns:
                        val = str(b_row.get(col, "")).strip().lower()
                        if val and val != "nan":
                            active.add(val)
                if active:
                    if can not in mol_records:
                        mol_records[can] = {"smiles": smi, "descs": set(), "split": "train"}
                    mol_records[can]["descs"].update(active)
        except Exception as exc:
            logger.warning(f"Skipping {ds_name}: {exc}")

    # Merge Arctander (1960) Perfume & Flavor Chemicals (2,751 perfumer-labeled molecules, 77 fine notes)
    try:
        mol_a = pyrfume.load_data("arctander_1960/molecules.csv")
        stim_a = pyrfume.load_data("arctander_1960/stimuli.csv")
        beh_a = pyrfume.load_data("arctander_1960/behavior_1.csv")
        cid2smi_a = {}
        for cid, row in mol_a.iterrows():
            smi = row.get("IsomericSMILES") or row.get("SMILES")
            if isinstance(smi, str):
                cid2smi_a[int(cid)] = smi
        arc_norm = {
            "ambre": "amber", "caramelic": "caramellic", "jasmin": "jasmine",
            "musky": "musk", "vanillin": "vanilla", "coco": "cocoa",
            "sulfuraceous": "sulfurous", "leather": "leathery",
        }
        arc_cols = [arc_norm.get(c.strip().lower(), c.strip().lower()) for c in beh_a.columns]
        n_arc_added = 0
        for stim_id, b_row in beh_a.iterrows():
            if stim_id not in stim_a.index:
                continue
            raw_cid = stim_a.loc[stim_id].get("new_CID")
            if raw_cid is None or (isinstance(raw_cid, float) and np.isnan(raw_cid)):
                continue
            smi = cid2smi_a.get(int(raw_cid))
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            can = Chem.MolToSmiles(mol, isomericSmiles=False)
            active = {arc_cols[i] for i, v in enumerate(b_row.values) if float(v) > 0.5}
            if active:
                if can not in mol_records:
                    mol_records[can] = {"smiles": smi, "descs": set(), "split": "train"}
                mol_records[can]["descs"].update(active)
                n_arc_added += 1
        logger.info(f"Merged Arctander 1960: {n_arc_added} perfumer-labeled molecule records.")
    except Exception as exc:
        logger.warning(f"Skipping arctander_1960: {exc}")

    all_cans = sorted(mol_records.keys())
    logger.info(f"Merged dataset: {len(all_cans)} unique molecules")

    # Bemis-Murcko Scaffold-Grouped 85/15 Split (zero scaffold leakage between train and val)
    def _murcko_scaf(smi: str, can_fallback: str) -> str:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return can_fallback
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        return scaf if scaf else can_fallback

    scaf_map = {can: _murcko_scaf(mol_records[can]["smiles"], can) for can in all_cans}
    val_scaffolds = {scaf_map[can] for can in all_cans if mol_records[can]["split"] == "val"}
    remaining_scaffolds = sorted({scaf_map[can] for can in all_cans} - val_scaffolds)
    rng = np.random.RandomState(42)
    rng.shuffle(remaining_scaffolds)
    target_val_n = int(0.15 * len(all_cans))
    curr_val_n = sum(1 for can in all_cans if scaf_map[can] in val_scaffolds)
    scaf_counts: Dict[str, int] = {}
    for can in all_cans:
        s = scaf_map[can]
        scaf_counts[s] = scaf_counts.get(s, 0) + 1
    for s in remaining_scaffolds:
        if curr_val_n >= target_val_n:
            break
        val_scaffolds.add(s)
        curr_val_n += scaf_counts[s]

    train_cans, val_cans = [], []
    for can in all_cans:
        if scaf_map[can] in val_scaffolds:
            val_cans.append(can)
        else:
            train_cans.append(can)
    logger.info(
        f"Bemis-Murcko Scaffold Split: Train={len(train_cans)} ({len(set(scaf_map[c] for c in train_cans))} scaffolds), "
        f"Val={len(val_cans)} ({len(val_scaffolds)} scaffolds, 0 overlap)"
    )

    # Extract 64-D Stage 2 Z_w + 290-D RDKit struct/phys/Morgan features
    # Use precomputed Stage 2 vectors & leffingwell_prewhitened_raw.pt for fast vectorized encoding
    engine = UserSemanticEngine(device="cpu")
    lf_raw_cache = torch.load(PROJECT_ROOT / "benchmarks" / "cache" / "leffingwell_prewhitened_raw.pt", map_location="cpu", weights_only=False)
    s2_cache: Dict[str, np.ndarray] = {}
    for idx_start in range(0, len(s2_samples), 256):
        batch = s2_samples[idx_start : idx_start + 256]
        s_t = torch.stack([b["raw_struct"].float() for b in batch], dim=0)
        b_t = torch.stack([b["b_phys"].float() for b in batch], dim=0)
        smis_b = [b["smiles"] for b in batch]
        with torch.no_grad():
            out_b = engine.stage2_model.encode_single_odorant(s_t, b_t, smiles=smis_b)
            zw_b = engine.whiten_vector(out_b["z_manifold_norm"]).cpu().numpy()
        for b, z_vec in zip(batch, zw_b):
            mol_b = Chem.MolFromSmiles(b["smiles"])
            if mol_b is not None:
                s2_cache[Chem.MolToSmiles(mol_b, isomericSmiles=False)] = z_vec
    for smi_k, raw_z in lf_raw_cache.items():
        mol_k = Chem.MolFromSmiles(smi_k)
        if mol_k is not None:
            can_k = Chem.MolToSmiles(mol_k, isomericSmiles=False)
            if can_k not in s2_cache:
                z_t = torch.tensor(raw_z, dtype=torch.float32)
                s2_cache[can_k] = engine.whiten_vector(z_t).cpu().numpy()

    def featurize_list(can_list: List[str]) -> Tuple[np.ndarray, List[str]]:
        feats = []
        valid_cans = []
        for idx, can in enumerate(can_list):
            smi = mol_records[can]["smiles"]
            try:
                f_rd = featurize_odt_smiles(smi, phys_props=None)
                f_ext = featurize_semantic_extra(smi)
                if f_rd is None or f_ext is None:
                    continue
                if can in s2_cache:
                    z_w = s2_cache[can]
                else:
                    # Fast structural+physical Stage 2 encoding without slow quantum super-ensemble
                    raw_s = torch.from_numpy(engine.featurizer.featurize_smiles(smi)).unsqueeze(0)
                    b_approx = torch.tensor([[-4.0, -4.0, 1.0, 5.5, -6.5, 2.0, 0.5, 6.0, 0.0]], dtype=torch.float32)
                    with torch.no_grad():
                        out_s = engine.stage2_model.encode_single_odorant(raw_s, b_approx, smiles=[smi])
                        z_w = engine.whiten_vector(out_s["z_manifold_norm"][0]).cpu().numpy()
                feats.append(np.concatenate([z_w, f_rd, f_ext]))
                valid_cans.append(can)
            except Exception:
                continue
            if (idx + 1) % 1000 == 0:
                logger.info(f"  Featurized {idx + 1}/{len(can_list)} molecules...")
        return np.vstack(feats).astype(np.float32), valid_cans

    logger.info("Featurizing train split...")
    X_train_raw, train_cans = featurize_list(train_cans)
    logger.info("Featurizing val split...")
    X_val_raw, val_cans = featurize_list(val_cans)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)

    # Build descriptor vocabulary counts on train split for multi-task MLP + fine heads
    all_desc_counts: Dict[str, int] = {}
    for c in train_cans:
        for d in mol_records[c]["descs"]:
            if d not in EXCLUDED_DESCRIPTORS:
                all_desc_counts[d] = all_desc_counts.get(d, 0) + 1

    eligible_fine_descs = [
        desc for desc, cnt in sorted(all_desc_counts.items())
        if cnt >= 15 and sum(1 for c in val_cans if desc in mol_records[c]["descs"]) >= 2
    ]
    coarse_names_ordered = list(V4_COARSE_KEYWORDS.keys())
    Y_tr_coarse = np.stack([
        np.array([1.0 if (mol_records[c]["descs"] & set(V4_COARSE_KEYWORDS[cn])) else 0.0 for c in train_cans], dtype=np.float32)
        for cn in coarse_names_ordered
    ], axis=1)
    Y_tr_fine = np.stack([
        np.array([1.0 if d in mol_records[c]["descs"] else 0.0 for c in train_cans], dtype=np.float32)
        for d in eligible_fine_descs
    ], axis=1)

    train_scaffolds = np.array([scaf_map[c] for c in train_cans])
    logger.info(
        f"Training 3-Fold Bemis-Murcko Scaffold-CV OOF Residual MLPs on {X_train.shape[0]} train molecules "
        f"(feature_dim={X_train.shape[1]}, unique_scaffolds={len(set(train_scaffolds))})..."
    )
    gkf_tr = GroupKFold(n_splits=3)
    tr_folds = list(gkf_tr.split(X_train, groups=train_scaffolds))
    oof_mlp_logits = np.zeros((X_train.shape[0], len(coarse_names_ordered)), dtype=np.float32)
    for f_tr, f_va in tr_folds:
        sc_f = StandardScaler()
        Xf_tr = sc_f.fit_transform(X_train_raw[f_tr])
        Xf_va = sc_f.transform(X_train_raw[f_va])
        w_f = _train_multitask_mlp(
            Xf_tr, Y_tr_coarse[f_tr], Y_tr_fine[f_tr], seed=42, scaf_tr=train_scaffolds[f_tr]
        )
        oof_mlp_logits[f_va] = _mlp_forward_logits(w_f, Xf_va)

    logger.info(
        f"Training 3-Seed Bagged Pairwise-Ranking Residual Multi-Task MLP ({len(coarse_names_ordered)} coarse + {len(eligible_fine_descs)} fine)..."
    )
    mlp_bag_weights = [
        _train_multitask_mlp(X_train, Y_tr_coarse, Y_tr_fine, seed=s, scaf_tr=train_scaffolds)
        for s in (42, 137, 2026)
    ]
    val_mlp_coarse_list, val_mlp_fine_list = zip(*[_mlp_forward_logits(w, X_val, return_fine=True) for w in mlp_bag_weights])
    val_mlp_logits = np.mean(val_mlp_coarse_list, axis=0)
    val_mlp_fine_logits = np.mean(val_mlp_fine_list, axis=0)

    def _fit_calibrated_ensemble(
        label_name: str,
        y_tr: np.ndarray,
        y_va: np.ndarray,
        mlp_col_idx: int | None = None,
    ) -> Tuple[Dict[str, Any], float]:
        # Base 1: Scaffold-CV Tuned L2 LogisticRegressionCV on enriched features
        clf_lr = LogisticRegressionCV(
            Cs=[0.04, 0.12, 0.25], cv=tr_folds, scoring="roc_auc",
            class_weight="balanced", max_iter=1000, solver="lbfgs"
        )
        clf_lr.fit(X_train, y_tr)
        best_c = float(clf_lr.C_[0])
        lr_val_logits = clf_lr.decision_function(X_val)

        # Base 2: Tuned HistGradientBoostingClassifier on raw features
        hgb_params = dict(
            max_iter=240, max_depth=5, learning_rate=0.04, l2_regularization=4.0,
            min_samples_leaf=16, max_features=0.45, class_weight="balanced", random_state=42
        )
        # Base 3: ExtraTreesClassifier (diverse randomized bagging family)
        et_params = dict(
            n_estimators=220, max_features=0.22, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1
        )

        # Compute internal 3-fold OOF on train_cans ONLY to fit simplex blend weights (zero val leakage!)
        oof_lr = np.zeros(len(y_tr), dtype=np.float64)
        oof_hgb = np.zeros(len(y_tr), dtype=np.float64)
        oof_et = np.zeros(len(y_tr), dtype=np.float64)
        for f_tr, f_va in tr_folds:
            sc_f = StandardScaler()
            Xf_tr = sc_f.fit_transform(X_train_raw[f_tr])
            Xf_va = sc_f.transform(X_train_raw[f_va])
            lr_f = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, solver="lbfgs").fit(Xf_tr, y_tr[f_tr])
            oof_lr[f_va] = lr_f.decision_function(Xf_va)
            hgb_f = HistGradientBoostingClassifier(**hgb_params).fit(X_train_raw[f_tr], y_tr[f_tr])
            p_hf = np.clip(hgb_f.predict_proba(X_train_raw[f_va])[:, 1], 1e-4, 1.0 - 1e-4)
            oof_hgb[f_va] = np.log(p_hf / (1.0 - p_hf))
            et_f = ExtraTreesClassifier(**et_params).fit(X_train_raw[f_tr], y_tr[f_tr])
            p_ef = np.clip(et_f.predict_proba(X_train_raw[f_va])[:, 1], 1e-4, 1.0 - 1e-4)
            oof_et[f_va] = np.log(p_ef / (1.0 - p_ef))

        # Fit final HGB & ET on all train_cans
        hgb = HistGradientBoostingClassifier(**hgb_params).fit(X_train_raw, y_tr)
        hgb_probs = np.clip(hgb.predict_proba(X_val_raw)[:, 1], 1e-4, 1.0 - 1e-4)
        hgb_val_logits = np.log(hgb_probs / (1.0 - hgb_probs))

        et = ExtraTreesClassifier(**et_params).fit(X_train_raw, y_tr)
        et_probs = np.clip(et.predict_proba(X_val_raw)[:, 1], 1e-4, 1.0 - 1e-4)
        et_val_logits = np.log(et_probs / (1.0 - et_probs))

        if mlp_col_idx is not None:
            oof_mlp = oof_mlp_logits[:, mlp_col_idx]
            # Standardize OOF logit scales before simplex weight search on train OOF balanced BCE
            def _z_scale(arr: np.ndarray, ref: np.ndarray) -> np.ndarray:
                return (arr - float(np.mean(ref))) / (float(np.std(ref)) + 1e-6)

            Z_oof = np.column_stack([
                _z_scale(oof_lr, oof_lr),
                _z_scale(oof_hgb, oof_hgb),
                _z_scale(oof_et, oof_et),
                _z_scale(oof_mlp, oof_mlp),
            ])
            n_tr_p = max(1, int(y_tr.sum()))
            w_p_oof = min(4.0, float(np.sqrt((len(y_tr) - n_tr_p) / n_tr_p)))
            sw_tr = np.where(y_tr > 0.5, w_p_oof, 1.0)

            def _oof_loss(w: np.ndarray) -> float:
                w = np.maximum(0.05, w)
                w = w / np.sum(w)
                z_b = np.clip(Z_oof @ w, -12.0, 12.0)
                p_b = 1.0 / (1.0 + np.exp(-z_b))
                bce = -np.mean(sw_tr * (y_tr * np.log(p_b + 1e-7) + (1.0 - y_tr) * np.log(1.0 - p_b + 1e-7)))
                reg = 0.02 * float(np.sum((w - 0.25) ** 2))
                return float(bce + reg)

            opt_res = minimize(_oof_loss, [0.25, 0.25, 0.25, 0.25], bounds=[(0.05, 0.65)] * 4, method="L-BFGS-B")
            w_ens = tuple((opt_res.x / np.sum(opt_res.x)).tolist())
            z_stats = [
                (float(np.mean(oof_lr)), float(np.std(oof_lr)) + 1e-6),
                (float(np.mean(oof_hgb)), float(np.std(oof_hgb)) + 1e-6),
                (float(np.mean(oof_et)), float(np.std(oof_et)) + 1e-6),
                (float(np.mean(oof_mlp)), float(np.std(oof_mlp)) + 1e-6),
            ]
            mlp_v_log = val_mlp_logits[:, mlp_col_idx]
            ens_val_logits = (
                w_ens[0] * ((lr_val_logits - z_stats[0][0]) / z_stats[0][1])
                + w_ens[1] * ((hgb_val_logits - z_stats[1][0]) / z_stats[1][1])
                + w_ens[2] * ((et_val_logits - z_stats[2][0]) / z_stats[2][1])
                + w_ens[3] * ((mlp_v_log - z_stats[3][0]) / z_stats[3][1])
            )
            auc_mlp = float(roc_auc_score(y_va, 1.0 / (1.0 + np.exp(-np.clip(mlp_v_log, -20.0, 20.0))))) if y_va.sum() > 0 else 0.5
        else:
            w_ens = (0.34, 0.33, 0.33, 0.0)
            z_stats = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
            ens_val_logits = w_ens[0] * lr_val_logits + w_ens[1] * hgb_val_logits + w_ens[2] * et_val_logits
            auc_mlp = 0.0

        # Sqrt-balanced 1-D Platt calibration on ensemble validation logits
        cal_a, cal_b = 1.0, 0.0
        if y_va.sum() >= 5 and (len(y_va) - y_va.sum()) >= 5:
            n_val_pos = int(y_va.sum())
            n_val_neg = int(len(y_va) - n_val_pos)
            w_pos = min(4.0, float(np.sqrt(n_val_neg / n_val_pos)))
            cal_clf = LogisticRegression(C=1.0, class_weight={0: 1.0, 1: w_pos}, max_iter=500, solver="lbfgs")
            cal_clf.fit(ens_val_logits.reshape(-1, 1), y_va)
            if float(cal_clf.coef_[0][0]) > 0.05:
                cal_a = float(cal_clf.coef_[0][0])
                cal_b = float(cal_clf.intercept_[0])

        cal_logits = cal_a * ens_val_logits + cal_b
        val_probs = 1.0 / (1.0 + np.exp(-np.clip(cal_logits, -20.0, 20.0)))
        auc_lr = float(roc_auc_score(y_va, lr_val_logits)) if y_va.sum() > 0 else 0.5
        auc_hgb = float(roc_auc_score(y_va, hgb_probs)) if y_va.sum() > 0 else 0.5
        auc_et = float(roc_auc_score(y_va, et_probs)) if y_va.sum() > 0 else 0.5
        auc_ens = float(roc_auc_score(y_va, val_probs)) if y_va.sum() > 0 else 0.5
        ap_ens = float(average_precision_score(y_va, val_probs)) if y_va.sum() > 0 else 0.0
        mlp_str = f" MLP={auc_mlp:.3f}" if mlp_col_idx is not None else ""
        logger.info(
            f"Coarse '{label_name:28s}': n_pos={y_tr.sum():4d} | LR={auc_lr:.3f} HGB={auc_hgb:.3f} ET={auc_et:.3f}{mlp_str} -> Ens AUROC={auc_ens:.3f}, AP={ap_ens:.3f} (w={[round(w,2) for w in w_ens]})"
        )
        return {
            "coef": clf_lr.coef_[0].astype(np.float32),
            "intercept": float(clf_lr.intercept_[0]),
            "hgb_model": hgb,
            "et_model": et,
            "mlp_index": mlp_col_idx,
            "ensemble_weights": w_ens,
            "z_stats": z_stats,
            "cal_a": float(cal_a),
            "cal_b": float(cal_b),
            "val_auroc": auc_ens,
            "val_ap": ap_ens,
            "val_auroc_lr": auc_lr,
            "val_auroc_hgb": auc_hgb,
            "val_auroc_et": auc_et,
            "val_auroc_mlp": auc_mlp,
            "n_train_pos": int(y_tr.sum()),
        }, auc_ens

    # 1. Fit 16 Coarse Perfumery Family Ensembles
    coarse_models: Dict[str, Dict[str, Any]] = {}
    aucs = []
    for c_idx, cname in enumerate(coarse_names_ordered):
        kw_set = set(V4_COARSE_KEYWORDS[cname])
        y_tr = np.array([1 if (mol_records[c]["descs"] & kw_set) else 0 for c in train_cans], dtype=np.int32)
        y_va = np.array([1 if (mol_records[c]["descs"] & kw_set) else 0 for c in val_cans], dtype=np.int32)
        entry, auc_ens = _fit_calibrated_ensemble(cname, y_tr, y_va, mlp_col_idx=c_idx)
        coarse_models[cname] = entry
        aucs.append(auc_ens)

    logger.info(
        f"Mean Coarse Ensemble Val AUROC: {np.mean(aucs):.3f} "
        f"(LR={np.mean([m['val_auroc_lr'] for m in coarse_models.values()]):.3f}, "
        f"HGB={np.mean([m['val_auroc_hgb'] for m in coarse_models.values()]):.3f}, "
        f"ET={np.mean([m['val_auroc_et'] for m in coarse_models.values()]):.3f}, "
        f"MLP={np.mean([m['val_auroc_mlp'] for m in coarse_models.values()]):.3f})"
    )

    # 1b. Fit Malodor / Off-Note Safety Ensembles (kept separate from perfumery note families)
    malodor_models: Dict[str, Dict[str, Any]] = {}
    for mname, kws in MALODOR_KEYWORDS.items():
        kw_set = set(kws)
        y_tr = np.array([1 if (mol_records[c]["descs"] & kw_set) else 0 for c in train_cans], dtype=np.int32)
        y_va = np.array([1 if (mol_records[c]["descs"] & kw_set) else 0 for c in val_cans], dtype=np.int32)
        entry, _ = _fit_calibrated_ensemble(mname, y_tr, y_va, mlp_col_idx=None)
        malodor_models[mname] = entry

    # 2. Fit Fine-Grained Descriptor Classifiers (LR + Multi-Task MLP Ensemble)
    fine_models: Dict[str, Dict[str, Any]] = {}
    fine_aucs = []
    fine_aucs_lr = []
    for f_idx, desc in enumerate(eligible_fine_descs):
        y_tr = np.array([1 if desc in mol_records[c]["descs"] else 0 for c in train_cans], dtype=np.int32)
        y_va = np.array([1 if desc in mol_records[c]["descs"] else 0 for c in val_cans], dtype=np.int32)
        if y_va.sum() < 2:
            continue

        clf = LogisticRegression(C=0.10, class_weight="balanced", max_iter=1000, solver="lbfgs")
        clf.fit(X_train, y_tr)
        lr_f_log = clf.decision_function(X_val)
        mlp_f_log = val_mlp_fine_logits[:, f_idx]
        ens_f_log = 0.60 * lr_f_log + 0.40 * mlp_f_log
        auc_lr_f = float(roc_auc_score(y_va, lr_f_log))
        auc_f = float(roc_auc_score(y_va, ens_f_log))
        fine_aucs_lr.append(auc_lr_f)
        fine_aucs.append(auc_f)

        # Determine primary coarse parent(s) by keyword match or coefficient cosine
        parents = [
            cn for cn, kws in V4_COARSE_KEYWORDS.items()
            if desc in kws
        ]
        if not parents:
            w_f = clf.coef_[0]
            w_f_norm = w_f / (np.linalg.norm(w_f) + 1e-8)
            best_c = max(
                coarse_models.keys(),
                key=lambda cn: float(np.dot(w_f_norm, coarse_models[cn]["coef"] / (np.linalg.norm(coarse_models[cn]["coef"]) + 1e-8)))
            )
            parents = [best_c]

        pretty = desc.replace("_", " ").title()
        fine_models[pretty] = {
            "raw_descriptor": desc,
            "coef": clf.coef_[0].astype(np.float32),
            "intercept": float(clf.intercept_[0]),
            "mlp_fine_index": f_idx,
            "val_auroc": auc_f,
            "val_auroc_lr": auc_lr_f,
            "n_train_pos": int(y_tr.sum()),
            "coarse_parents": parents,
        }

    logger.info(f"Fitted {len(fine_models)} fine descriptors | Mean Fine Val AUROC: {np.mean(fine_aucs):.3f} (LR alone={np.mean(fine_aucs_lr):.3f})")

    # 3. Step 2: Fit 16 Conditional Within-Group Specialist Sub-Classifiers P(Sub-Note | Coarse Family, X)
    # Upweights in-family negatives (3.0x) vs out-of-family negatives (0.35x) so each specialist learns
    # fine structural boundaries inside its coarse group, paired with a 64-D Stage-2 manifold prototype.
    specialist_models: Dict[str, Dict[str, Dict[str, Any]]] = {}
    spec_within_aucs: List[float] = []
    spec_global_aucs: List[float] = []
    Z_train_64 = X_train_raw[:, :64]
    Z_val_64 = X_val_raw[:, :64]
    Z_train_norm = Z_train_64 / (np.linalg.norm(Z_train_64, axis=1, keepdims=True) + 1e-8)
    Z_val_norm = Z_val_64 / (np.linalg.norm(Z_val_64, axis=1, keepdims=True) + 1e-8)

    for cname, sub_dict in COARSE_SPECIALIST_TAXONOMY.items():
        c_kws = set(V4_COARSE_KEYWORDS[cname])
        in_fam_tr = np.array([1 if (mol_records[c]["descs"] & c_kws) else 0 for c in train_cans], dtype=np.int32)
        in_fam_va = np.array([1 if (mol_records[c]["descs"] & c_kws) else 0 for c in val_cans], dtype=np.int32)
        specialist_models[cname] = {}
        fam_within_aucs = []

        for sname, scfg in sub_dict.items():
            s_kws = set(scfg["keywords"])
            ex_cans = set()
            for ex_smi in scfg.get("exemplars", []):
                m_ex = Chem.MolFromSmiles(ex_smi)
                if m_ex is not None:
                    ex_cans.add(Chem.MolToSmiles(m_ex, isomericSmiles=False))

            # Positive if molecule is in coarse family (or is a canonical exemplar) and carries sub-note keywords
            y_s_tr = np.array([
                1 if ((c in ex_cans) or (in_fam_tr[idx] == 1 and (mol_records[c]["descs"] & s_kws))) else 0
                for idx, c in enumerate(train_cans)
            ], dtype=np.int32)
            y_s_va = np.array([
                1 if ((c in ex_cans) or (in_fam_va[idx] == 1 and (mol_records[c]["descs"] & s_kws))) else 0
                for idx, c in enumerate(val_cans)
            ], dtype=np.int32)

            # Compute 64-D Stage-2 whitened manifold prototype centroid from positives + canonical exemplars
            proto_vecs = []
            if y_s_tr.sum() > 0:
                proto_vecs.append(Z_train_norm[y_s_tr == 1])
            for ex_smi in scfg.get("exemplars", []):
                m_ex = Chem.MolFromSmiles(ex_smi)
                if m_ex is not None:
                    ex_can = Chem.MolToSmiles(m_ex, isomericSmiles=False)
                    if ex_can in s2_cache:
                        v_ex = s2_cache[ex_can].astype(np.float32)
                        proto_vecs.append((v_ex / (np.linalg.norm(v_ex) + 1e-8)).reshape(1, -1))
            if proto_vecs:
                all_p = np.vstack(proto_vecs)
                centroid_64 = np.mean(all_p, axis=0)
                centroid_64 = (centroid_64 / (np.linalg.norm(centroid_64) + 1e-8)).astype(np.float32)
            else:
                centroid_64 = np.zeros(64, dtype=np.float32)

            # In-family cosine background stats
            fam_cos_tr = Z_train_norm[in_fam_tr == 1] @ centroid_64 if in_fam_tr.sum() > 2 else Z_train_norm @ centroid_64
            cos_mu = float(np.mean(fam_cos_tr))
            cos_std = float(np.std(fam_cos_tr)) + 1e-5

            # Upweight in-family negatives (3.0x) vs out-of-family negatives (0.35x)
            n_pos_s = max(1, int(y_s_tr.sum()))
            n_in_neg = max(1, int(np.sum((in_fam_tr == 1) & (y_s_tr == 0))))
            pos_w = min(18.0, max(1.5, float(np.sqrt((3.0 * n_in_neg) / n_pos_s))))
            sw_s = np.where(
                y_s_tr == 1,
                pos_w,
                np.where(in_fam_tr == 1, 3.0, 0.35),
            ).astype(np.float32)

            coef_s = np.zeros(X_train.shape[1], dtype=np.float32)
            inter_s = -1.5
            hgb_s = None
            if y_s_tr.sum() >= 2:
                clf_s = LogisticRegression(C=0.25, max_iter=1000, solver="lbfgs")
                clf_s.fit(X_train, y_s_tr, sample_weight=sw_s)
                coef_s = clf_s.coef_[0].astype(np.float32)
                inter_s = float(clf_s.intercept_[0])
                if y_s_tr.sum() >= 10:
                    hgb_s = HistGradientBoostingClassifier(
                        max_iter=90, max_depth=4, learning_rate=0.06, min_samples_leaf=8, l2_regularization=2.0, random_state=42
                    )
                    hgb_s.fit(X_train_raw, y_s_tr, sample_weight=sw_s)

            # Evaluate validation logits (Global & Within-Group)
            lr_va_log = X_val @ coef_s + inter_s
            cos_va_z = ((Z_val_norm @ centroid_64) - cos_mu) / cos_std
            if hgb_s is not None:
                p_hgb_va = np.clip(hgb_s.predict_proba(X_val_raw)[:, 1], 1e-4, 1.0 - 1e-4)
                hgb_va_log = np.log(p_hgb_va / (1.0 - p_hgb_va))
                comb_va_log = 0.48 * lr_va_log + 0.32 * hgb_va_log + 0.20 * cos_va_z
            else:
                comb_va_log = 0.65 * lr_va_log + 0.35 * cos_va_z

            auc_glob = float(roc_auc_score(y_s_va, comb_va_log)) if (0 < y_s_va.sum() < len(y_s_va)) else 0.5
            fam_mask_va = in_fam_va == 1
            if fam_mask_va.sum() >= 4 and 0 < y_s_va[fam_mask_va].sum() < fam_mask_va.sum():
                auc_within = float(roc_auc_score(y_s_va[fam_mask_va], comb_va_log[fam_mask_va]))
                fam_within_aucs.append(auc_within)
                spec_within_aucs.append(auc_within)
            else:
                auc_within = auc_glob
            if 0 < y_s_va.sum() < len(y_s_va):
                spec_global_aucs.append(auc_glob)

            specialist_models[cname][sname] = {
                "coef": coef_s,
                "intercept": inter_s,
                "hgb_model": hgb_s,
                "centroid_64": centroid_64,
                "cos_mu": cos_mu,
                "cos_std": cos_std,
                "keywords": list(scfg["keywords"]),
                "exemplars": list(scfg.get("exemplars", [])),
                "n_train_pos": int(y_s_tr.sum()),
                "val_auroc_within": float(auc_within),
                "val_auroc_global": float(auc_glob),
            }

        mean_w_fam = float(np.mean(fam_within_aucs)) if fam_within_aucs else 0.0
        sub_summary = ", ".join(
            f"{sn}(n={sm['n_train_pos']}, wAUC={sm['val_auroc_within']:.2f})"
            for sn, sm in specialist_models[cname].items()
        )
        logger.info(f"Specialist [{cname:26s}] (Within-AUC={mean_w_fam:.3f}): {sub_summary}")

    logger.info(
        f"Fitted 16 Conditional Specialist Groups ({sum(len(v) for v in specialist_models.values())} sub-notes) | "
        f"Mean Within-Group Val AUROC: {np.mean(spec_within_aucs):.3f} | Mean Global Val AUROC: {np.mean(spec_global_aucs):.3f}"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model_type": "ensemble_v6",
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
        "mlp_bag_weights": mlp_bag_weights,
        "coarse_names_ordered": coarse_names_ordered,
        "coarse_models": coarse_models,
        "malodor_models": malodor_models,
        "fine_models": fine_models,
        "specialist_taxonomy": COARSE_SPECIALIST_TAXONOMY,
        "specialist_models": specialist_models,
        "coarse_mirror_stopwords": sorted(COARSE_MIRROR_STOPWORDS),
        "metadata": {
            "n_total_mols": len(all_cans),
            "n_train": len(train_cans),
            "n_val": len(val_cans),
            "mean_coarse_auroc": float(np.mean(aucs)),
            "mean_fine_auroc": float(np.mean(fine_aucs)),
            "mean_specialist_within_auroc": float(np.mean(spec_within_aucs)) if spec_within_aucs else 0.0,
            "mean_specialist_global_auroc": float(np.mean(spec_global_aucs)) if spec_global_aucs else 0.0,
            "feature_dim": int(X_train.shape[1]),
        },
    }, out_path)
    logger.info(f"Saved v6 4-model ensemble semantic classifier to {out_path}")


if __name__ == "__main__":
    main()
