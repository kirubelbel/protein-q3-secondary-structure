from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class CachedQ3Dataset(Dataset):
    def __init__(self, path: Path):
        self.records = torch.load(path, map_location="cpu")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        return r["feat"].float(), r["target"].long()


def collate_cached(batch):
    max_t = max(f.shape[0] for f, _ in batch)
    dim = batch[0][0].shape[1]
    feats = torch.zeros((len(batch), max_t, dim), dtype=torch.float32)
    targets = torch.full((len(batch), max_t), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), max_t), dtype=torch.bool)
    for i, (f, t) in enumerate(batch):
        n = min(f.shape[0], t.shape[0], max_t)
        feats[i, :n] = f[:n]
        targets[i, :n] = t[:n]
        mask[i, :n] = True
    return feats, targets, mask


class HybridQ3Head(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.conv3 = nn.Conv1d(hidden, hidden // 2, kernel_size=3, padding=1)
        self.conv7 = nn.Conv1d(hidden, hidden // 2, kernel_size=7, padding=3)
        self.lstm = nn.LSTM(
            hidden,
            hidden // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(hidden * 2)
        self.out = nn.Linear(hidden * 2, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        c = torch.cat(
            [self.conv3(h.transpose(1, 2)), self.conv7(h.transpose(1, 2))],
            dim=1,
        ).transpose(1, 2)
        l, _ = self.lstm(h)
        feat = self.norm(torch.cat([c, l], dim=-1))
        return self.out(feat)


def transition_smooth_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    pair_mask = mask[:, :-1] & mask[:, 1:]
    if not pair_mask.any():
        return logits.new_zeros(())
    diff = (probs[:, 1:] - probs[:, :-1]).pow(2).sum(dim=-1)
    return (diff * pair_mask.float()).sum() / pair_mask.float().sum().clamp_min(1.0)


def eval_q3(model, loader, device):
    model.eval()
    cm = torch.zeros((3, 3), dtype=torch.long)
    with torch.no_grad():
        for feats, targets, mask in loader:
            logits = model(feats.to(device)).cpu()
            preds = logits.argmax(dim=-1)
            for p_row, t_row, m_row in zip(preds, targets, mask):
                valid = m_row & (t_row != -100)
                for tc, pc in zip(t_row[valid].tolist(), p_row[valid].tolist()):
                    cm[tc, pc] += 1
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
        per[name] = (pr, rc, f1)
    return acc, sum(f1s) / 3.0, per, cm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", default="cache/esm2_35m_last2")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--e-weight", type=float, default=1.25)
    p.add_argument("--smooth-lambda", type=float, default=0.08)
    p.add_argument("--save-path", default="checkpoints/q3_head_v3/best_head_v3.pt")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = Path(args.cache_dir)
    train_ds = CachedQ3Dataset(cache_dir / "train.pt")
    val_ds = CachedQ3Dataset(cache_dir / "val.pt")
    test_ds = CachedQ3Dataset(cache_dir / "test.pt")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_cached)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_cached)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_cached)

    in_dim = train_ds[0][0].shape[1]
    model = HybridQ3Head(in_dim=in_dim).to(device)
    weights = torch.tensor([1.0, args.e_weight, 1.0], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_mf1 = -1.0

    for ep in range(1, args.epochs + 1):
        model.train()
        for feats, targets, mask in train_loader:
            feats, targets, mask = feats.to(device), targets.to(device), mask.to(device)
            opt.zero_grad()
            logits = model(feats)
            ce = F.cross_entropy(logits.reshape(-1, 3), targets.reshape(-1), weight=weights, ignore_index=-100, label_smoothing=0.03)
            loss = ce + args.smooth_lambda * transition_smooth_loss(logits, mask)
            if not math.isfinite(float(loss.item())):
                raise RuntimeError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        v_acc, v_mf1, v_per, _ = eval_q3(model, val_loader, device)
        print(f"Epoch {ep:02d} | val_acc={v_acc:.4f} val_macro_f1={v_mf1:.4f} val_E_f1={v_per['E'][2]:.3f}")
        if v_mf1 > best_mf1:
            best_mf1 = v_mf1
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device))
    t_acc, t_mf1, t_per, t_cm = eval_q3(model, test_loader, device)
    print(f"TEST v3 | acc={t_acc:.4f} | macro_f1={t_mf1:.4f}")
    for k, (pr, rc, f1) in t_per.items():
        print(f"  {k}: prec={pr:.3f} rec={rc:.3f} f1={f1:.3f}")
    print(t_cm)


if __name__ == "__main__":
    main()
