from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train_head_v3 import CachedQ3Dataset, HybridQ3Head, collate_cached, eval_q3, transition_smooth_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def train_one(
    train_loader,
    val_loader,
    in_dim: int,
    device: torch.device,
    seed: int,
    e_weight: float,
    smooth_lambda: float,
    save_path: Path,
    epochs: int = 20,
    lr: float = 1e-3,
):
    set_seed(seed)
    model = HybridQ3Head(in_dim=in_dim).to(device)
    weights = torch.tensor([1.0, e_weight, 1.0], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_mf1 = -1.0
    best_ep = 0
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        for feats, targets, mask in train_loader:
            feats, targets, mask = feats.to(device), targets.to(device), mask.to(device)
            opt.zero_grad()
            logits = model(feats)
            ce = F.cross_entropy(
                logits.reshape(-1, 3),
                targets.reshape(-1),
                weight=weights,
                ignore_index=-100,
                label_smoothing=0.03,
            )
            loss = ce + smooth_lambda * transition_smooth_loss(logits, mask)
            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"Non-finite loss at seed={seed} ep={ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        _, v_mf1, _, _ = eval_q3(model, val_loader, device)
        if v_mf1 > best_mf1:
            best_mf1 = v_mf1
            best_ep = ep
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device))
    return model, best_mf1, best_ep


def eval_ensemble(models, loader, device):
    for m in models:
        m.eval()
    cm = torch.zeros((3, 3), dtype=torch.long)
    e_to_c_runs = []
    c_to_e_runs = []

    with torch.no_grad():
        for feats, targets, mask in loader:
            feats = feats.to(device)
            probs = sum(F.softmax(m(feats), dim=-1) for m in models) / len(models)
            preds = probs.argmax(dim=-1).cpu()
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
        per[name] = {"precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4)}
    return round(acc, 4), round(sum(f1s) / 3.0, 4), per, cm


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = Path("cache/esm2_35m_last2")
    train_ds = CachedQ3Dataset(cache_dir / "train.pt")
    val_ds = CachedQ3Dataset(cache_dir / "val.pt")
    test_ds = CachedQ3Dataset(cache_dir / "test.pt")

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_cached)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_cached)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, collate_fn=collate_cached)
    in_dim = train_ds[0][0].shape[1]

    ablation_configs = [
        (1.00, 0.00),
        (1.15, 0.08),
        (1.25, 0.08),
    ]
    ablation_results = []
    for ew, sm in ablation_configs:
        ckpt = Path(f"checkpoints/q3_head_v3/ablation_ew{ew}_sm{sm}.pt")
        _, v_mf1, v_ep = train_one(train_loader, val_loader, in_dim, device, 42, ew, sm, ckpt)
        ablation_results.append({"e_weight": ew, "smooth_lambda": sm, "val_best_macro_f1": round(v_mf1, 4), "best_epoch": v_ep})
        print(f"[ablation] e_weight={ew:.2f} smooth={sm:.2f} -> val_macro_f1={v_mf1:.4f} (ep {v_ep})")

    seeds = [42, 1337, 2026]
    ens_models = []
    seed_vals = []
    for s in seeds:
        ckpt = Path(f"checkpoints/q3_head_v3/seed_{s}.pt")
        m, v_mf1, v_ep = train_one(train_loader, val_loader, in_dim, device, s, 1.25, 0.08, ckpt)
        ens_models.append(m)
        seed_vals.append({"seed": s, "val_best_macro_f1": round(v_mf1, 4), "best_epoch": v_ep})
        print(f"[seed {s}] val_macro_f1={v_mf1:.4f} (ep {v_ep})")

    ens_acc, ens_mf1, ens_per, ens_cm = eval_ensemble(ens_models, test_loader, device)
    print(f"TEST v3-ensemble (3 seeds) | acc={ens_acc:.4f} | macro_f1={ens_mf1:.4f}")
    for k, d in ens_per.items():
        print(f"  {k}: prec={d['precision']:.3f} rec={d['recall']:.3f} f1={d['f1']:.3f}")
    print(ens_cm)

    out = {
        "ablations_val": ablation_results,
        "seeds_val": seed_vals,
        "ensemble_test": {"acc": ens_acc, "macro_f1": ens_mf1, "per_class": ens_per, "cm": ens_cm.tolist()},
    }
    Path("checkpoints/q3_head_v3/ablations_v3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
