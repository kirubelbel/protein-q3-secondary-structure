from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

EXCLUDED_IDS = {"Q6P050"}

def norm_id(val: str) -> str:
    return re.sub(r"^AF-|-F1-model_v\d+$", "", str(val))

def write_fasta(df: pd.DataFrame, fasta_path: Path) -> None:
    lines = []
    for row in df.itertuples(index=False):
        lines.append(f">{row.norm_id}")
        lines.append(row.seq)
    fasta_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def cluster_with_mmseqs(df: pd.DataFrame, min_seq_id: float, coverage: float) -> pd.Series:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        fasta = tmp_dir / "seqs.fasta"
        prefix = tmp_dir / "cluster"
        work_dir = tmp_dir / "work"
        work_dir.mkdir()
        write_fasta(df, fasta)
        cmd = [
            "mmseqs", "easy-cluster", str(fasta), str(prefix), str(work_dir),
            "--min-seq-id", str(min_seq_id), "-c", str(coverage), "--cov-mode", "1",
        ]
        subprocess.run(cmd, check=True)
        tsv = Path(f"{prefix}_cluster.tsv")
        mapping = {}
        for line in tsv.read_text(encoding="utf-8").splitlines():
            rep, member = line.split("\t")[:2]
            mapping[member] = rep
        clusters = df["norm_id"].map(mapping)
        if clusters.isna().any():
            missing = df.loc[clusters.isna(), "norm_id"].tolist()[:5]
            raise RuntimeError(f"MMseqs missed {clusters.isna().sum()} sequences, e.g. {missing}")
        return clusters

def cluster_kmers_fallback(df: pd.DataFrame, k: int = 6, min_jaccard: float = 0.25) -> pd.Series:
    seqs = df["seq"].tolist()
    n = len(seqs)
    kmer_sets = [
        {seq[i : i + k] for i in range(len(seq) - k + 1)} if len(seq) >= k else {seq}
        for seq in seqs
    ]
    posting: dict[str, list[int]] = {}
    for idx, kmers in enumerate(kmer_sets):
        for km in kmers:
            posting.setdefault(km, []).append(idx)
    parent = list(range(n))
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    seen_pairs: set[tuple[int, int]] = set()
    for members in posting.values():
        if len(members) > 200:
            continue
        for i in range(len(members)):
            a = members[i]
            sa = kmer_sets[a]
            for j in range(i + 1, len(members)):
                b = members[j]
                pair = (a, b) if a < b else (b, a)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                sb = kmer_sets[b]
                inter = len(sa & sb)
                union_sz = len(sa | sb)
                if union_sz and (inter / union_sz) >= min_jaccard:
                    union(a, b)
    return pd.Series([f"kmer_{find(i)}" for i in range(n)], index=df.index, name="cluster_id")

def assign_cluster_splits(df: pd.DataFrame, clusters: pd.Series, ratios: tuple[float, float, float], seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    work = pd.DataFrame({"norm_id": df["norm_id"], "cluster_id": clusters.values})
    cluster_sizes = work.groupby("cluster_id")["norm_id"].count()
    grouped_by_size: dict[int, list[str]] = {}
    for cid, sz in cluster_sizes.sort_values(ascending=False).items():
        grouped_by_size.setdefault(int(sz), []).append(cid)
    shuffled_clusters: list[tuple[str, int]] = []
    for sz in sorted(grouped_by_size.keys(), reverse=True):
        cids = grouped_by_size[sz]
        rng.shuffle(cids)
        for cid in cids:
            shuffled_clusters.append((cid, sz))
    total = len(work)
    targets = {"train": ratios[0] * total, "val": ratios[1] * total, "test": ratios[2] * total}
    counts = {"train": 0, "val": 0, "test": 0}
    cluster_to_split: dict[str, str] = {}
    for cid, sz in shuffled_clusters:
        deficits = {k: targets[k] - counts[k] for k in ("train", "val", "test")}
        split = max(deficits, key=lambda k: (deficits[k], k != "train"))
        cluster_to_split[cid] = split
        counts[split] += sz
    return work["cluster_id"].map(cluster_to_split)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/afdb/afdb_labeled.parquet")
    parser.add_argument("--output", default="data/splits/afdb_local_splits.parquet")
    parser.add_argument("--min-seq-id", type=float, default=0.30)
    parser.add_argument("--coverage", type=float, default=0.80)
    parser.add_argument("--ratios", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_parquet(args.input).copy()
    df["norm_id"] = df["id"].map(norm_id)
    df = df[(df["status"] == "ok") & (~df["norm_id"].isin(EXCLUDED_IDS))].drop_duplicates("norm_id").reset_index(drop=True)

    use_mmseqs = shutil.which("mmseqs") is not None
    if use_mmseqs:
        method = f"mmseqs_id{args.min_seq_id}_cov{args.coverage}"
        clusters = cluster_with_mmseqs(df, args.min_seq_id, args.coverage)
    else:
        method = "kmer_jaccard_fallback_k6_j0.25"
        clusters = cluster_kmers_fallback(df)

    splits = assign_cluster_splits(df, clusters, tuple(args.ratios), args.seed)
    out = pd.DataFrame({
        "id": df["id"],
        "norm_id": df["norm_id"],
        "cluster_id": clusters.values,
        "local_split": splits.values,
        "split_method": method,
        "seq_len": df["seq"].str.len(),
        "mean_plddt": df["mean_plddt"],
    })
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)

    print(f"Method: {method}")
    print("Rows per split:", out["local_split"].value_counts().to_dict())
    print("Clusters per split:", out.groupby("local_split")["cluster_id"].nunique().to_dict())
    overlap = (
        set(out.loc[out["local_split"] == "train", "cluster_id"])
        & (set(out.loc[out["local_split"] == "val", "cluster_id"]) | set(out.loc[out["local_split"] == "test", "cluster_id"]))
    )
    print("Cluster overlap (train vs val/test):", len(overlap))

if __name__ == "__main__":
    main()
