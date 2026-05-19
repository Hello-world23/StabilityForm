"""
data_utils.py v6
================
Computes ESM2 Log-Likelihood Ratios (LLR) for each mutation.

LLR(WT→MT) = log P(wt_aa | sequence context) - log P(mt_aa | sequence context)

This is computed using ESM2's masked language model:
  - Mask the position of the mutation
  - Get log-softmax over all amino acids
  - LLR = log_prob[wt_aa] - log_prob[mt_aa]

LLR is:
  - Protein-agnostic: only depends on local sequence context
  - Exactly anti-symmetric: LLR(A→B) = -LLR(B→A) by definition
  - Strongly correlated with ΔΔG zero-shot (~0.50 PCC)
  - The base signal that all top methods build on

Feature vector (95-dim, all protein-agnostic):
  [LLR, physicochemical(50), one-hot_wt(21), one-hot_mt(21),
   rel_pos(1), log_len(1)]
"""

import hashlib
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from model import build_feature_vector, encode_physchem, FEAT_DIM


# ──────────────────────────────
#  FASTA
# ──────────────────────────────
def parse_fasta(path: str) -> Dict[str, str]:
    seqs, cur_id, cur_seq = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if cur_id:
                    seqs[cur_id] = ''.join(cur_seq)
                hdr = line[1:].strip()
                cur_id = hdr.split('|')[1] if '|' in hdr else hdr.split()[0]
                cur_seq = []
            else:
                cur_seq.append(line.upper())
    if cur_id:
        seqs[cur_id] = ''.join(cur_seq)
    return seqs


# ──────────────────────────────
#  Sequence helpers
# ──────────────────────────────
def find_mut_pos(seq: str, wt_aa: str, pos_1indexed: int,
                 tol: int = 3) -> Optional[int]:
    """Returns 0-indexed position of mutation site, or None."""
    idx = pos_1indexed - 1
    for i in [idx] + [idx + d for d in range(-tol, tol+1) if d != 0]:
        if 0 <= i < len(seq) and seq[i] == wt_aa:
            return i
    if 0 <= idx < len(seq):
        return idx   # fallback
    return None


def apply_mutation(seq: str, idx: int, mt_aa: str) -> str:
    lst = list(seq); lst[idx] = mt_aa
    return ''.join(lst)


# ──────────────────────────────
#  ESM2 LLR Extractor
# ──────────────────────────────
class ESM2LLRExtractor:
    """
    Computes ESM2 masked-position log-likelihood ratios.

    For each mutation (wt_aa, pos, mt_aa) in a sequence:
      1. Mask position `pos` in the sequence
      2. Run ESM2 forward pass
      3. LLR = log_softmax[wt_token] - log_softmax[mt_token]

    Results cached to disk by (sequence_hash, pos, wt, mt).
    """

    def __init__(self, cache_dir: str = "./llr_cache",
                 device: str = "cuda"):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.device = device
        self._model  = None
        self._alpha  = None
        self._conv   = None

    def _load(self):
        if self._model is not None:
            return
        import esm
        print("[ESM2] Loading esm2_t33_650M_UR50D for LLR computation...")
        self._model, self._alpha = esm.pretrained.esm2_t33_650M_UR50D()
        self._conv  = self._alpha.get_batch_converter()
        self._model.eval().to(self.device)
        print(f"[ESM2] Loaded on {self.device}")

    def _cache_path(self, seq: str, pos: int,
                    wt: str, mt: str) -> Path:
        key = f"{hashlib.md5(seq.encode()).hexdigest()}_{pos}_{wt}_{mt}"
        return self.cache / f"{key}.pt"

    @torch.no_grad()
    def get_llr(self, seq: str, pos_0indexed: int,
                wt_aa: str, mt_aa: str) -> float:
        """
        Returns LLR = log P(wt|masked) - log P(mt|masked).
        Positive = wt more likely = stabilizing hint.
        """
        cp = self._cache_path(seq, pos_0indexed, wt_aa, mt_aa)
        if cp.exists():
            return float(torch.load(cp))

        self._load()

        # Mask the mutation position
        masked_seq = list(seq)
        masked_seq[pos_0indexed] = '<mask>'
        masked_seq_str = ' '.join(masked_seq)

        # Get token IDs for WT and MT amino acids
        wt_tok = self._alpha.get_idx(wt_aa)
        mt_tok = self._alpha.get_idx(mt_aa)

        # Run ESM2
        _, _, tokens = self._conv([("p", masked_seq_str)])
        tokens = tokens.to(self.device)

        # Get logits at masked position (pos + 1 for BOS token)
        out    = self._model(tokens, repr_layers=[])
        logits = out["logits"][0, pos_0indexed + 1]  # +1 for BOS
        log_probs = torch.log_softmax(logits, dim=-1)

        llr = float(log_probs[wt_tok] - log_probs[mt_tok])
        torch.save(torch.tensor(llr), cp)
        return llr

    def precompute_batch(self, seq: str,
                         mutations: List[Tuple[int, str, str]]) -> Dict:
        """
        Efficiently compute LLRs for multiple mutations in one sequence.
        Returns {(pos, wt, mt): llr}.
        """
        # Check cache first
        results = {}
        missing = []
        for pos, wt, mt in mutations:
            cp = self._cache_path(seq, pos, wt, mt)
            if cp.exists():
                results[(pos, wt, mt)] = float(torch.load(cp))
            else:
                missing.append((pos, wt, mt))

        if not missing:
            return results

        self._load()

        # One forward pass per position (mask one at a time)
        # Group by position to minimize forward passes
        by_pos = {}
        for pos, wt, mt in missing:
            by_pos.setdefault(pos, []).append((wt, mt))

        for pos, pairs in by_pos.items():
            masked_seq = list(seq)
            masked_seq[pos] = '<mask>'
            masked_str = ' '.join(masked_seq)  # Space-separated!

            _, _, tokens = self._conv([("p", masked_str)])  # ✅ FIXED
            tokens = tokens.to(self.device)

            with torch.no_grad():
                out    = self._model(tokens, repr_layers=[])
                logits = out["logits"][0, pos + 1]
                log_probs = torch.log_softmax(logits, dim=-1).cpu()

            for wt, mt in pairs:
                wt_tok = self._alpha.get_idx(wt)
                mt_tok = self._alpha.get_idx(mt)
                llr    = float(log_probs[wt_tok] - log_probs[mt_tok])
                results[(pos, wt, mt)] = llr
                cp = self._cache_path(seq, pos, wt, mt)
                torch.save(torch.tensor(llr), cp)

        return results


# ──────────────────────────────
#  Build item list
# ──────────────────────────────
def build_items(df: pd.DataFrame,
                sequences: Dict[str, str],
                extractor: ESM2LLRExtractor,
                augment: bool = False) -> List[dict]:
    """
    Build list of items with pre-computed 95-dim feature vectors.
    Each item has fwd_feat, rev_feat (both 95-dim), and ddg.
    """
    items   = []
    skipped = 0

    # Group by protein for batch LLR computation
    by_protein: Dict[str, List] = {}
    records = df.to_dict('records')

    for r in records:
        uid = str(r['PDB'])
        if uid not in sequences:
            skipped += 1
            continue
        by_protein.setdefault(uid, []).append(r)

    print(f"  Computing LLRs for {len(by_protein)} proteins...")
    for uid, recs in by_protein.items():
        seq = sequences[uid]
        L   = len(seq)

        # Gather all mutations for this protein
        mutations_fwd = []
        mutations_rev = []
        for r in recs:
            wt  = str(r['WT']);  mt = str(r['MT'])
            pos = int(r['POS'])
            idx = find_mut_pos(seq, wt, pos)
            if idx is None:
                continue
            mutations_fwd.append((idx, wt, mt))
            mutations_rev.append((idx, mt, wt))

        if not mutations_fwd:
            skipped += len(recs)
            continue

        # Batch LLR computation for this protein
        llrs_fwd = extractor.precompute_batch(seq, mutations_fwd)
        llrs_rev = extractor.precompute_batch(seq, mutations_rev)

        for r in recs:
            wt  = str(r['WT']);  mt = str(r['MT'])
            pos = int(r['POS']); ddg = float(r['DDG'])
            idx = find_mut_pos(seq, wt, pos)
            if idx is None:
                skipped += 1
                continue

            llr_fwd = llrs_fwd.get((idx, wt, mt), 0.0)
            llr_rev = llrs_rev.get((idx, mt, wt), 0.0)

            fwd_feat = build_feature_vector(llr_fwd, wt, mt, idx, L)
            rev_feat = build_feature_vector(llr_rev, mt, wt, idx, L)

            items.append({'fwd': fwd_feat, 'rev': rev_feat, 'ddg': ddg})

            if augment:
                # Reverse variant: LLR flips sign, fwd/rev swap
                items.append({'fwd': rev_feat, 'rev': fwd_feat, 'ddg': -ddg})

    if skipped:
        print(f"  Skipped {skipped}/{len(records)} records")
    return items


# ──────────────────────────────
#  Dataset
# ──────────────────────────────
class StabilityDataset(Dataset):
    def __init__(self, items: List[dict]):
        self.items = items

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        return {
            'fwd': it['fwd'],
            'rev': it['rev'],
            'ddg': torch.tensor(it['ddg'], dtype=torch.float32),
        }


def collate_fn(batch):
    return {
        'fwd': torch.stack([b['fwd'] for b in batch]),
        'rev': torch.stack([b['rev'] for b in batch]),
        'ddg': torch.stack([b['ddg'] for b in batch]),
    }


# ──────────────────────────────
#  Build loaders (4-fold CV)
# ──────────────────────────────
def make_loaders(train_tsv, test_tsv, train_fasta, test_fasta,
                 extractor, val_fold=1,
                 batch_size=128, augment_train=True, num_workers=2):

    assert val_fold in (1, 2, 3, 4), \
        f"val_fold must be 1-4 (folds 0-4 exist, 0 always in train). Got {val_fold}"

    train_seqs = parse_fasta(train_fasta)
    test_seqs  = parse_fasta(test_fasta)
    all_seqs   = {**train_seqs, **test_seqs}

    tr_df = pd.read_csv(train_tsv, sep='\t')
    te_df = pd.read_csv(test_tsv,  sep='\t')

    tr_mask  = tr_df['CVFOLD'] != val_fold   # includes fold 0
    val_mask = tr_df['CVFOLD'] == val_fold

    print(f"[Fold {val_fold}] train={tr_mask.sum()} "
          f"val={val_mask.sum()} test={len(te_df)}")

    print("[LLR] Building training features...")
    tr_items  = build_items(tr_df[tr_mask],  all_seqs, extractor, augment=augment_train)
    print("[LLR] Building validation features...")
    val_items = build_items(tr_df[val_mask], all_seqs, extractor, augment=False)
    print("[LLR] Building test features...")
    te_items  = build_items(te_df,           all_seqs, extractor, augment=False)

    print(f"  Items → train={len(tr_items)} "
          f"val={len(val_items)} test={len(te_items)}")

    kw = dict(collate_fn=collate_fn, num_workers=num_workers, pin_memory=True)
    return (
        DataLoader(StabilityDataset(tr_items),  batch_size=batch_size,
                   shuffle=True,  **kw),
        DataLoader(StabilityDataset(val_items), batch_size=batch_size,
                   shuffle=False, **kw),
        DataLoader(StabilityDataset(te_items),  batch_size=batch_size,
                   shuffle=False, **kw),
    )
