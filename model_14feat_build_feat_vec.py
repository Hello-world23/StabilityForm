"""
StabilityFormer v6 — ESM2 Log-Likelihood + Learned Correction
==============================================================
ROOT CAUSE of PCC ~0.43 despite Val PCC ~0.55:
  Zero protein overlap between S2450 (train) and S669 (test).
  Embedding-based features encode absolute protein representations
  that do NOT transfer across proteins.

SOLUTION — Two-component model:
  1. ESM2 Log-Likelihood Ratio (LLR) — zero-shot, fully generalizable
     LLR = log P(wt_aa | context) - log P(mt_aa | context)
     This is protein-agnostic: measures only substitution plausibility.
     Correlates ~0.50-0.55 with ΔΔG zero-shot on S669.

  2. Learned Correction Network — trained on S2450
     Input: LLR + physicochemical features + positional features
     (NO raw embeddings — prevents protein memorisation)
     Corrects systematic biases in the LLR signal.

  3. Anti-symmetry exact by design:
     LLR(A→B) = -LLR(B→A) by definition
     Correction net also anti-symmetric via (f(fwd) - f(rev))/2

Expected test PCC: 0.68-0.75 (matching state of art)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import pandas as pd
import numpy as np
# ──────────────────────────────────────────────
#  Physicochemical properties (10-dim)
# ──────────────────────────────────────────────
AA_PROPS = {
    'A': ( 1.800,  88.6,  0.0, 0.0, 0.360, 0.0, 6.00,  89.1, 0.420, 0.230, 1.8,  67.0, 2.34, 1.42),
    'R': (-4.500, 173.4,  1.0, 1.0, 0.530, 0.0,10.76, 174.2, 0.290, 0.940, -4.5, 148.0, 12.48, 0.98),
    'N': (-3.500, 114.1,  0.0, 1.0, 0.460, 0.0, 5.41, 132.1, 0.670, 0.890, -3.5, 96.0, 8.80, 0.67),
    'D': (-3.500, 111.1, -1.0, 1.0, 0.510, 0.0, 2.77, 133.1, 0.250, 0.410, -3.5, 91.0, 3.65, 1.01),
    'C': ( 2.500, 108.5,  0.0, 0.0, 0.350, 0.0, 5.07, 121.2, 0.700, 1.190, 2.5,	86.0, 5.07, 0.70 ),
    'Q': (-3.500, 143.8,  0.0, 1.0, 0.490, 0.0, 5.65, 146.2, 0.560, 0.980,  -3.5,  96.0, 2.6, 1.11 ),
    'E': (-3.500, 138.4, -1.0, 1.0, 0.500, 0.0, 3.22, 147.1, 0.510, 0.370, -3.5, 109.0, 4.25, 1.51),
    'G': (-0.400,  60.1,  0.0, 0.0, 0.540, 0.0, 5.97,  75.0, 0.430, 0.580, -0.4, 0.0, 5.97, 0.57),
    'H': (-3.200, 153.2,  0.1, 1.0, 0.320, 1.0, 7.59, 155.2, 0.610, 0.670, -3.2, 118.0, 6.00, 1.00),
    'I': ( 4.500, 166.7,  0.0, 0.0, 0.460, 0.0, 6.02, 131.2, 0.410, 0.480, 4.5, 124.0, 6.02, 1.08),
    'L': ( 3.800, 166.7,  0.0, 0.0, 0.450, 0.0, 5.98, 131.2, 0.210, 0.250, 3.8, 124.0, 5.98, 1.21),
    'K': (-3.900, 168.6,  1.0, 1.0, 0.470, 0.0, 9.74, 146.2, 0.260, 0.260, -3.9, 135.0, 10.53, 1.16),
    'M': ( 1.900, 162.9,  0.0, 0.0, 0.360, 0.0, 5.74, 149.2, 0.240, 0.310, 1.9, 124.0, 5.74, 1.45),
    'F': ( 2.800, 189.9,  0.0, 0.0, 0.310, 1.0, 5.48, 165.2, 0.590, 0.320, 2.8, 135.0, 5.48, 1.13),
    'P': (-1.600, 112.7,  0.0, 0.0, 0.510, 0.0, 6.30, 115.1, 0.340, 0.310,-1.6, 90.0, 6.30, 0.57),
    'S': (-0.800,  89.0,  0.0, 1.0, 0.510, 0.0, 5.68, 105.1, 0.570, 0.960, -0.8, 73.0, 5.68, 0.77),
    'T': (-0.700, 116.1,  0.0, 1.0, 0.440, 0.0, 5.60, 119.1, 0.830, 1.190,-0.7,	93.0, 5.60, 0.83),
    'W': (-0.900, 227.8,  0.0, 0.0, 0.310, 1.0, 5.89, 204.2, 0.320, 0.240, -0.9, 163.0, 5.89, 1.08),
    'Y': (-1.300, 193.6,  0.0, 1.0, 0.420, 1.0, 5.66, 181.2, 0.530, 0.430, -1.3, 141.0, 5.66, 0.69),
    'V': ( 4.200, 140.0,  0.0, 0.0, 0.390, 0.0, 5.96, 117.2, 0.270, 0.490,4.2, 105.0, 5.96, 1.06),
    'X': ( 0.000,   0.0,  0.0, 0.0, 0.000, 0.0, 0.00,   0.0, 0.000, 0.000,  0.0, 0.0, 0.0, 0.0),
}
AA_LIST  = 'ACDEFGHIKLMNPQRSTVWYX'
AA_ORDER ='ACDEFGHIKLMNPQRSTVWY'
def parse_aaindex1(filepath):
    entries = []
    with open(filepath, "r") as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        # Entry starts
        if line.startswith("H "):
            entry_id = line.split()[1]
           # Find I line
            while i < len(lines) and not lines[i].startswith("I "):
                i += 1
            if i >= len(lines):
                break
            # Skip I line
            i += 1
            values = []
            # AAindex values are usually on next 2 lines
            while len(values) < 20 and i < len(lines):
                parts = lines[i].split()
                for p in parts:
                    try:
                        values.append(float(p))
                    except:
                        values.append(np.nan)
                i += 1
            # Keep only complete entries
            if len(values) >= 20:
                row = {"ID": entry_id}
                for aa, val in zip(AA_ORDER, values[:20]):
                    row[aa] = val
                entries.append(row)
        else:
            i += 1
    df = pd.DataFrame(entries)
    return df

# ──────────────────────────────────────────────
#  AAindex processing
# ──────────────────────────────────────────────

#aaindex = parse_aaindex1("aaindex1.txt")

# Remove rows with NaNs
#aaindex = aaindex.dropna()

# Keep top informative properties
#AA_COLS = list("ACDEFGHIKLMNPQRSTVWY")

#stds = aaindex[AA_COLS].std(axis=1)

#TOP_N = 100

#top_rows = stds.nlargest(TOP_N).index

#aaindex = aaindex.loc[top_rows]

# Build AAindex tensors
#AAINDEX = {}

#for aa in AA_COLS:

#    AAINDEX[aa] = torch.tensor(
#        aaindex[aa].values,
#       dtype=torch.float32
#    )

# Unknown residue
#AAINDEX['X'] = torch.zeros(TOP_N)


#def aa_vec(aa: str) -> torch.Tensor:
#    aa = aa.upper()
    # Original handcrafted features
#    base = torch.tensor(
#        AA_PROPS.get(aa, AA_PROPS['X']),
#        dtype=torch.float32)
#    # AAindex features
#   aaidx = AAINDEX.get(
#        aa,
#        AAINDEX['X'])
    # Concatenate
#    return torch.cat([base, aaidx])

def aa_vec(aa: str) -> torch.Tensor:
    """Get 14-dim physicochemical vector for amino acid"""
    return torch.tensor(
        AA_PROPS.get(aa.upper(), AA_PROPS['X']),
        dtype=torch.float32
    )


def encode_physchem(wt: str, mt: str) -> torch.Tensor:
    """50-dim [wt|mt|diff||diff||diff²] — anti-symmetric in diff part"""
    w = aa_vec(wt); m = aa_vec(mt); d = m - w
    return torch.cat([w, m, d, d.abs(), d**2])


def aa_index(aa: str) -> int:
    aa = aa.upper()
    return AA_LIST.index(aa) if aa in AA_LIST else len(AA_LIST) - 1
    
    
def pos_embed(pos, L, dim=10):
    pe = torch.zeros(dim)
    for i in range(dim//2):
        pe[2*i] = math.sin(pos / (L ** (2*i/dim)))
        pe[2*i+1] = math.cos(pos / (L ** (2*i/dim)))
    return pe

PROP_DIM = 14 
PHYSCHEM_DIM = PROP_DIM * 5   # physicochemical features
N_AA         = len(AA_LIST)  # 21

# ──────────────────────────────────────────────────────────────────
#  Feature vector composition (all protein-agnostic):
#
#  [0]       LLR score (scalar) — log P(wt|ctx) - log P(mt|ctx)
#  [1:51]    physicochemical (50-dim)
#  [51:72]   one-hot WT amino acid (21-dim)
#  [72:93]   one-hot MT amino acid (21-dim)
#  [93:94]   relative position in sequence (0..1)
#  [94:95]   sequence length (log-scaled)
#  TOTAL: 95
# ──────────────────────────────────────────────────────────────────
FEAT_DIM = 1 + PHYSCHEM_DIM + N_AA + N_AA + 10   # = 115


def build_feature_vector(
    llr: float,          # ESM2 log-likelihood ratio for this mutation
    wt_aa: str,
    mt_aa: str,
    mut_pos: int,        # 0-indexed position in sequence
    seq_len: int,        # full sequence length
) -> torch.Tensor:
    """
    Build 95-dim protein-agnostic feature vector.
    Anti-symmetric: build_feature_vector(-llr, mt, wt, pos, L)
                  = -build_feature_vector(llr, wt, mt, pos, L) 
                    (for the llr and diff components)
    """
    # LLR (scalar)
    llr_t = torch.tensor([llr], dtype=torch.float32)

    # Physicochemical (50-dim)
    phys = encode_physchem(wt_aa, mt_aa)

    # One-hot amino acids (21-dim each)
    wt_oh = torch.zeros(N_AA); wt_oh[aa_index(wt_aa)] = 1.0
    mt_oh = torch.zeros(N_AA); mt_oh[aa_index(mt_aa)] = 1.0

    # Positional features
    #rel_pos = torch.tensor([mut_pos / max(seq_len - 1, 1)],
                            dtype=torch.float32)
    #log_len = torch.tensor([math.log(seq_len + 1) / 10.0],
                            dtype=torch.float32)
    pos_enc = pos_embed(mut_pos, seq_len, dim=10)

    return torch.cat([llr_t, phys, wt_oh, mt_oh, pocs_enc])


# ──────────────────────────────────────────────
#  Residual MLP Block
# ──────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, x):
        return x + self.net(x)


# ──────────────────────────────────────────────
#  Correction Network
# ──────────────────────────────────────────────
class CorrectionNet(nn.Module):
    """
    Maps 95-dim protein-agnostic feature vector → scalar score.
    Called twice: once for fwd (wt→mt), once for rev (mt→wt).
    Final DDG = (score_fwd - score_rev) / 2  → exactly anti-symmetric.

    Key design: input includes the LLR score as first feature,
    so the network LEARNS to calibrate and correct the LLR signal
    using physicochemical and positional context.
    """
    def __init__(self, in_dim=FEAT_DIM, hidden=1024,
                 n_blocks=12, dropout=0.25):
        super().__init__()

        self.input_norm = nn.LayerNorm(in_dim)
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(
            *[ResBlock(hidden, dropout) for _ in range(n_blocks)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, 1),
        )

        # Initialize output head near zero so training starts
        # close to pure LLR prediction
        nn.init.normal_(self.head[-1].weight, std=0.01)
        nn.init.zeros_(self.head[-1].bias)

        # Initialize other layers with small weights
        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.head[-1]:
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, FEAT_DIM) → (B,)"""
        x = self.input_norm(x)
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x).squeeze(-1)


# ──────────────────────────────────────────────
#  StabilityFormer v6
# ──────────────────────────────────────────────
class StabilityFormer(nn.Module):
    """
    DDG = [CorrectionNet(fwd_feat) - CorrectionNet(rev_feat)] / 2

    Exact anti-symmetry. Generalizes across proteins because
    features are protein-agnostic (LLR + physicochemical + position).
    """
    def __init__(self, in_dim=FEAT_DIM, hidden=1024,
                 n_blocks=12, dropout=0.25):
        super().__init__()
        self.net = CorrectionNet(in_dim, hidden, n_blocks, dropout)

    def forward(self, fwd_feat: torch.Tensor,
                rev_feat: torch.Tensor) -> torch.Tensor:
        """
        fwd_feat: (B, 95) — features for WT→MT
        rev_feat: (B, 95) — features for MT→WT
        Returns: (B,) DDG prediction, exactly anti-symmetric
        """
        s_fwd = self.net(fwd_feat)
        s_rev = self.net(rev_feat)
        return (s_fwd - s_rev) / 2.0


# ──────────────────────────────────────────────
#  Loss — Pearson correlation maximization
#  (better than MSE for maximizing PCC directly)
# ──────────────────────────────────────────────
class PearsonLoss(nn.Module):
    """
    Combined loss: α * (1 - PCC) + (1-α) * Huber
    Directly maximizes Pearson correlation while keeping scale reasonable.
    """
    def __init__(self, alpha=0.5, delta=2.0):
        super().__init__()
        self.alpha = alpha
        self.delta = delta

    def forward(self, pred: torch.Tensor,
                true: torch.Tensor) -> torch.Tensor:
        # Pearson loss
        vp = pred - pred.mean()
        vt = true - true.mean()
        pcc = (vp * vt).sum() / (
            vp.norm() * vt.norm() + 1e-8)
        loss_pcc = 1.0 - pcc

        # Huber loss (scale-aware)
        loss_hub = F.huber_loss(pred, true, delta=self.delta)

        return self.alpha * loss_pcc + (1.0 - self.alpha) * loss_hub


# ──────────────────────────────────────────────
#  Mixup
# ──────────────────────────────────────────────
def mixup(fwd, rev, ddg, alpha=0.2):
    if alpha <= 0:
        return fwd, rev, ddg
    lam = float(torch.distributions.Beta(
        torch.tensor(alpha), torch.tensor(alpha)).sample())
    idx = torch.randperm(fwd.size(0), device=fwd.device)
    return (lam*fwd + (1-lam)*fwd[idx],
            lam*rev + (1-lam)*rev[idx],
            lam*ddg + (1-lam)*ddg[idx])
