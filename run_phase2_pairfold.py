from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train_head_v3 import CachedQ3Dataset, collate_cached


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def run_lengths_1d(mask_1d: torch.Tensor) -> list[int]:
    lengths: list[int] = []
    cur = 0
    for flag in mask_1d.tolist():
        if flag:
            cur += 1
        elif cur:
            lengths.append(cur)
            cur = 0
    if cur:
        lengths.append(cur)
    return lengths


class PairBlock(nn.Module):
    def __init__(self, d_pair: int = 64, dropout: float = 0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_pair)
        self.row_proj = nn.Sequential(
            nn.Linear(d_pair * 2, d_pair),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_pair, d_pair),
        )
        self.norm2 = nn.LayerNorm(d_pair)
        self.col_proj = nn.Sequential(
            nn.Linear(d_pair * 2, d_pair),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_pair, d_pair),
        )
        self.gate = nn.Linear(d_pair, d_pair)

    def forward(self, p: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        # p: [B, T, T, D], pair_mask: [B, T, T]
        m = pair_mask.unsqueeze(-1).float()
        h = self.norm1(p) * m
        row_ctx = (h.sum(dim=2) / m.sum(dim=2).clamp_min(1.0)).unsqueeze(2).expand_as(h)
        p = p + self.row_proj(torch.cat([h, row_ctx], dim=-1)) * m

        p = 0.5 * (p + p.transpose(1, 2))
        h2 = self.norm2(p) * m
        col_ctx = (h2.sum(dim=1) / m.sum(dim=1).clamp_min(1.0)).unsqueeze(1).expand_as(h2)
        delta = self.col_proj(torch.cat([h2, col_ctx], dim=-1)) * m
        gate = torch.sigmoid(self.gate(p))
        out = p + gate * delta
        return 0.5 * (out + out.transpose(1, 2))


class PairFoldQ3(nn.Module):
    def __init__(self, in_dim: int, d_single: int = 192, d_pair: int = 64, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_single),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.conv3 = nn.Conv1d(d_single, d_single // 2, kernel_size=3, padding=1)
        self.conv7 = nn.Conv1d(d_single, d_single // 2, kernel_size=7, padding=3)
        self.lstm = nn.LSTM(
            d_single,
            d_single // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.pair_in = nn.Linear(d_single * 4 + 16, d_pair)
        self.rel_emb = nn.Embedding(16, 16)
        self.pair_blocks = nn.ModuleList([PairBlock(d_pair=d_pair, dropout=0.15) for _ in range(2)])

        self.pair_to_single = nn.Sequential(
            nn.LayerNorm(d_pair * 2),
            nn.Linear(d_pair * 2, d_single),
            nn.GELU(),
        )
        self.fuse_norm = nn.LayerNorm(d_single * 3)
        self.out = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_single * 3, 3),
        )

    @staticmethod
    def _dist_buckets(length: int, device: torch.device) -> torch.Tensor:
        idx = torch.arange(length, device=device)
        diff = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs().clamp(max=15)
        return diff

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, in_dim], mask: [B, T]
        bsz, seq_len, _ = x.shape
        h = self.in_proj(x)
        c = torch.cat(
            [self.conv3(h.transpose(1, 2)), self.conv7(h.transpose(1, 2))],
            dim=1,
        ).transpose(1, 2)
        l, _ = self.lstm(h)
        seq_feat = torch.cat([c, l], dim=-1)  # [B, T, 2*d_single]

        # Build compact pair representation
        buckets = self._dist_buckets(seq_len, x.device)
        rel = self.rel_emb(buckets).unsqueeze(0).expand(bsz, -1, -1, -1)
        s_i = seq_feat.unsqueeze(2).expand(bsz, seq_len, seq_len, -1)
        s_j = seq_feat.unsqueeze(1).expand(bsz, seq_len, seq_len, -1)
        p = self.pair_in(torch.cat([s_i, s_j, rel], dim=-1))

        pair_mask = mask.unsqueeze(1) & mask.unsqueeze(2)
        for blk in self.pair_blocks:
            p = blk(p, pair_mask)

        pm = pair_mask.unsqueeze(-1).float()
        p_out = (p * pm).sum(dim=2) / pm.sum(dim=2).clamp_min(1.0)
        p_in = (p * pm).sum(dim=1) / pm.sum(dim=1).clamp_min(1.0)
        pair_ctx = self.pair_to_single(torch.cat([p_out, p_in], dim=-1))

        fused = self.fuse_norm(torch.cat([seq_feat, pair_ctx], dim=-1))
        return self.out(fused)


def evaluate(model, loader, device):
    model.eval()
    cm = torch.zeros((3, 3), dtype=torch.long)
    pred_lens: list[int] = []
    true_lens: list[int] = []

    with torch.no_grad():
        for feats, targets, mask in loader:
            feats, mask = feats.to(device), mask.to(device)
            logits = model(feats, mask).cpu()
            preds = logits.argmax(dim=-1)
            for i in range(feats.shape[0]):
                valid = mask[i].cpu() & (targets[i] != -100)
                t = targets[i, valid].long()
                p = preds[i, valid].long()
                for tc, pc in zip(t.tolist(), p.tolist()):
                    cm[tc, pc] += 1
                true_lens.extend(run_lengths_1d(t == 1))
                pred_lens.extend(run_lengths_1d(p == 1))

    acc = cm.diag().sum().item() / max(cm.sum().item(), 1)
    f1s, per = [], {}
    for c, name in enumerate(("H", "E", "C")):
        tp = cm[c, c].item()
        fp = (cm[:, c].sum() - tp).item()
        fn = (cm[c, :].sum() - tp).item()
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1 = (2 * pr * rc / max(pr + rc, 1e-12)) if (pr + rc) > 0 else 0.0
        f1s.append(f1)
        per[name] = {"precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4)}

    return {
        "acc": round(acc, 4),
        "macro_f1": round(sum(f1s) / 3.0, 4),
        "per_class": per,
        "cm": cm.tolist(),
        "e_to_c": int(cm[1, 2].item()),
        "c_to_e": int(cm[2, 1].item()),
        "mean_true_e_run_len": round(sum(true_lens) / max(len(true_lens), 1), 3),
        "mean_pred_e_run_len": round(sum(pred_lens) / max(len(pred_lens), 1), 3),
    }


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = Path("cache/esm2_35m_last2")
    train_ds = CachedQ3Dataset(cache_dir / "train.pt")
    val_ds = CachedQ3Dataset(cache_dir / "val.pt")
    test_ds = CachedQ3Dataset(cache_dir / "test.pt")

    crop_len = 256
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=collate_cached)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=collate_cached)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, collate_fn=collate_cached)

    in_dim = train_ds[0][0].shape[1]
    model = PairFoldQ3(in_dim=in_dim, d_single=192, d_pair=64, dropout=0.25).to(device)
    weights = torch.tensor([1.0, 1.15, 1.0], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)
    epochs = 12
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    out_dir = Path("checkpoints/q3_head_v4")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_pairfold_v4.pt"

    best_mf1 = -1.0
    best_ep = 0
    val_history = []

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        for feats, targets, mask in train_loader:
            if feats.shape[1] > crop_len:
                start = random.randint(0, feats.shape[1] - crop_len)
                feats = feats[:, start : start + crop_len]
                targets = targets[:, start : start + crop_len]
                mask = mask[:, start : start + crop_len]
            feats, targets, mask = feats.to(device), targets.to(device), mask.to(device)
            opt.zero_grad()
            logits = model(feats, mask)
            loss = F.cross_entropy(
                logits.reshape(-1, 3),
                targets.reshape(-1),
                weight=weights,
                ignore_index=-100,
                label_smoothing=0.03,
            )
            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"Non-finite loss at epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        v_res = evaluate(model, val_loader, device)
        dt = time.perf_counter() - t0
        val_history.append({"epoch": ep, **v_res})
        print(
            f"Epoch {ep:02d} ({dt:.1f}s) | val_acc={v_res['acc']:.4f} "
            f"val_macro_f1={v_res['macro_f1']:.4f} val_E_f1={v_res['per_class']['E']['f1']:.3f} "
            f"E_len={v_res['mean_pred_e_run_len']} (true {v_res['mean_true_e_run_len']})"
        )
        if v_res["macro_f1"] > best_mf1:
            best_mf1 = v_res["macro_f1"]
            best_ep = ep
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    val_best = evaluate(model, val_loader, device)
    test_res = evaluate(model, test_loader, device)

    v3_val_baseline = 0.8442
    promoted = val_best["macro_f1"] > v3_val_baseline

    print(f"[BEST VAL] ep={best_ep} macro_f1={val_best['macro_f1']:.4f} vs v3_ens={v3_val_baseline:.4f} | promoted={promoted}")
    print(f"[TEST phase2 pairfold] acc={test_res['acc']:.4f} macro_f1={test_res['macro_f1']:.4f}")
    for k, d in test_res["per_class"].items():
        print(f"  {k}: prec={d['precision']:.3f} rec={d['recall']:.3f} f1={d['f1']:.3f}")
    print(f"  E->C={test_res['e_to_c']} | C->E={test_res['c_to_e']} | E_len={test_res['mean_pred_e_run_len']} (true {test_res['mean_true_e_run_len']})")

    payload = {
        "phase": "v4_phase2_pairfold_nomap",
        "backbone_cache": "cache/esm2_35m_last2",
        "train_crop_len": crop_len,
        "e_weight": 1.15,
        "best_epoch": best_ep,
        "v3_ensemble_val_baseline_macro_f1": v3_val_baseline,
        "promoted_over_v3_ensemble_val": promoted,
        "val_best": val_best,
        "test": test_res,
        "val_history": val_history,
    }
    out_path = out_dir / "phase2_pairfold.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved BOM-free:", out_path)


if __name__ == "__main__":
    main()
