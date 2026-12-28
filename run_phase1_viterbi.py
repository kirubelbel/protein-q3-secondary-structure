from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train_head_v3 import CachedQ3Dataset, HybridQ3Head, collate_cached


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


def collect_probs(models, loader, device):
    items = []
    with torch.no_grad():
        for feats, targets, mask in loader:
            feats = feats.to(device)
            probs = sum(F.softmax(m(feats), dim=-1) for m in models) / len(models)
            probs = probs.cpu()
            for i in range(feats.shape[0]):
                valid = mask[i] & (targets[i] != -100)
                n = int(valid.sum().item())
                if n > 0:
                    items.append((probs[i, valid], targets[i, valid].long()))
    return items


def estimate_train_log_trans(train_ds, smoothing: float = 1.0) -> torch.Tensor:
    counts = torch.full((3, 3), float(smoothing), dtype=torch.float64)
    for idx in range(len(train_ds)):
        _, t = train_ds[idx]
        t = t.long()
        if t.numel() < 2:
            continue
        prev = t[:-1]
        nxt = t[1:]
        valid = (prev != -100) & (nxt != -100)
        for a, b in zip(prev[valid].tolist(), nxt[valid].tolist()):
            counts[a, b] += 1.0
    probs = counts / counts.sum(dim=1, keepdim=True)
    return torch.log(probs.float())


def viterbi_decode(log_emit: torch.Tensor, log_trans: torch.Tensor, trans_scale: float, e_bias: float) -> torch.Tensor:
    # log_emit: [T, 3]
    T_len, C = log_emit.shape
    emit = log_emit.clone()
    emit[:, 1] += e_bias
    trans = trans_scale * log_trans

    dp = torch.empty((T_len, C), dtype=torch.float32)
    back = torch.zeros((T_len, C), dtype=torch.long)
    dp[0] = emit[0]

    for t in range(1, T_len):
        scores = dp[t - 1].unsqueeze(1) + trans  # [prev, curr]
        best_val, best_idx = scores.max(dim=0)
        dp[t] = best_val + emit[t]
        back[t] = best_idx

    path = torch.empty((T_len,), dtype=torch.long)
    path[-1] = dp[-1].argmax()
    for t in range(T_len - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def decode_dataset(items, temp: float, log_trans: torch.Tensor, trans_scale: float, e_bias: float, use_viterbi: bool):
    cm = torch.zeros((3, 3), dtype=torch.long)
    pred_lens: list[int] = []
    true_lens: list[int] = []

    for probs, target in items:
        scaled = (probs.clamp_min(1e-6) ** (1.0 / temp))
        scaled = scaled / scaled.sum(dim=-1, keepdim=True)
        log_emit = torch.log(scaled.clamp_min(1e-8))

        if use_viterbi:
            pred = viterbi_decode(log_emit, log_trans, trans_scale, e_bias)
        else:
            adj = log_emit.clone()
            adj[:, 1] += e_bias
            pred = adj.argmax(dim=-1)

        for tc, pc in zip(target.tolist(), pred.tolist()):
            cm[tc, pc] += 1
        true_lens.extend(run_lengths_1d(target == 1))
        pred_lens.extend(run_lengths_1d(pred == 1))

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

    mean_true_e = sum(true_lens) / max(len(true_lens), 1)
    mean_pred_e = sum(pred_lens) / max(len(pred_lens), 1)
    return {
        "acc": round(acc, 4),
        "macro_f1": round(sum(f1s) / 3.0, 4),
        "per_class": per,
        "cm": cm.tolist(),
        "e_to_c": int(cm[1, 2].item()),
        "c_to_e": int(cm[2, 1].item()),
        "mean_true_e_run_len": round(mean_true_e, 3),
        "mean_pred_e_run_len": round(mean_pred_e, 3),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = Path("cache/esm2_35m_last2")
    train_ds = CachedQ3Dataset(cache_dir / "train.pt")
    val_ds = CachedQ3Dataset(cache_dir / "val.pt")
    test_ds = CachedQ3Dataset(cache_dir / "test.pt")

    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_cached)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, collate_fn=collate_cached)
    in_dim = train_ds[0][0].shape[1]

    ckpt_dir = Path("checkpoints/q3_head_v3")
    seed_paths = [ckpt_dir / f"seed_{s}.pt" for s in (42, 1337, 2026)]
    models = []
    for p in seed_paths:
        if p.exists():
            m = HybridQ3Head(in_dim=in_dim).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            m.eval()
            models.append(m)
    if not models:
        m = HybridQ3Head(in_dim=in_dim).to(device)
        m.load_state_dict(torch.load(ckpt_dir / "best_head_v3.pt", map_location=device))
        m.eval()
        models.append(m)

    print(f"Loaded {len(models)} v3 checkpoint(s) for frozen decoding.")
    log_trans = estimate_train_log_trans(train_ds, smoothing=1.0)
    val_items = collect_probs(models, val_loader, device)
    test_items = collect_probs(models, test_loader, device)

    val_base = decode_dataset(val_items, temp=1.0, log_trans=log_trans, trans_scale=0.0, e_bias=0.0, use_viterbi=False)
    test_base = decode_dataset(test_items, temp=1.0, log_trans=log_trans, trans_scale=0.0, e_bias=0.0, use_viterbi=False)
    print(f"[baseline val]  acc={val_base['acc']:.4f} macro_f1={val_base['macro_f1']:.4f} E_len={val_base['mean_pred_e_run_len']} (true {val_base['mean_true_e_run_len']})")
    print(f"[baseline test] acc={test_base['acc']:.4f} macro_f1={test_base['macro_f1']:.4f} E_len={test_base['mean_pred_e_run_len']} (true {test_base['mean_true_e_run_len']})")

    best_cfg = None
    best_val = None
    for temp in (0.8, 1.0, 1.2):
        for trans_scale in (0.0, 0.25, 0.5, 1.0):
            for e_bias in (-0.35, -0.2, -0.1, 0.0, 0.1):
                res = decode_dataset(val_items, temp=temp, log_trans=log_trans, trans_scale=trans_scale, e_bias=e_bias, use_viterbi=True)
                # Primary objective: val macro_f1; tie-breaker: closer E run length to truth
                key = (res["macro_f1"], -abs(res["mean_pred_e_run_len"] - res["mean_true_e_run_len"]))
                if best_cfg is None or key > best_cfg[0]:
                    best_cfg = (key, {"temp": temp, "trans_scale": trans_scale, "e_bias": e_bias})
                    best_val = res

    params = best_cfg[1]
    print(f"[best val viterbi] params={params} -> macro_f1={best_val['macro_f1']:.4f} E_len={best_val['mean_pred_e_run_len']} (true {best_val['mean_true_e_run_len']})")

    test_vit = decode_dataset(
        test_items,
        temp=params["temp"],
        log_trans=log_trans,
        trans_scale=params["trans_scale"],
        e_bias=params["e_bias"],
        use_viterbi=True,
    )
    print(f"[TEST phase1 viterbi] acc={test_vit['acc']:.4f} macro_f1={test_vit['macro_f1']:.4f}")
    for k, d in test_vit["per_class"].items():
        print(f"  {k}: prec={d['precision']:.3f} rec={d['recall']:.3f} f1={d['f1']:.3f}")
    print(f"  E->C={test_vit['e_to_c']} | C->E={test_vit['c_to_e']} | E_len={test_vit['mean_pred_e_run_len']} (true {test_vit['mean_true_e_run_len']})")

    out_dir = Path("checkpoints/q3_head_v4")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase1_viterbi.json"
    payload = {
        "phase": "v4_phase1_viterbi_decoder",
        "num_models": len(models),
        "tuned_params_on_val": params,
        "val_baseline": val_base,
        "val_viterbi": best_val,
        "test_baseline": test_base,
        "test_viterbi": test_vit,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved BOM-free:", out_path)


if __name__ == "__main__":
    main()
