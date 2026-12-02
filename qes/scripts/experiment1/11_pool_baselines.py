"""池内基线与学习模型的同口径比较（事后分析，不重训）。

缓存已含每个上下文 176 个集合的真实损失，因此可以直接比较：
Deep Sets / 加性 / 二阶（预测选点） vs Random / Top-K / Greedy-static（规则选点）。
所有方法都限制在同一个 10 节点池、同一 K、同一上下文，查表得到真实损失与遗憾。
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from qe import registry  # noqa: E402
from qe import io as qe_io  # noqa: E402
from qe.data import load_dataset  # noqa: E402

SUBSETS = [()] + [(i,) for i in range(10)] + list(itertools.combinations(range(10), 2)) + list(itertools.combinations(range(10), 3))
INDEX = {s: k for k, s in enumerate(SUBSETS)}
SIZES = np.array([len(s) for s in SUBSETS])


def greedy_static_order(ds, alpha, beta, pool):
    sigma = np.linalg.inv(alpha * ds.laplacian_norm + beta * np.eye(ds.n_nodes))
    diag = np.diag(sigma).copy()
    chosen, blocked = [], np.ones(ds.n_nodes, dtype=bool)
    blocked[pool] = False
    for _ in range(3):
        gain = (sigma ** 2).sum(axis=1) / (1.0 + diag)
        gain[blocked] = -np.inf
        pick = int(np.argmax(gain))
        chosen.append(pick); blocked[pick] = True
        s = sigma[:, pick].copy(); d = 1.0 + diag[pick]
        sigma -= np.outer(s, s) / d; diag -= s ** 2 / d
    return [pool.index(c) for c in chosen]


def main(argv=None) -> int:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=None)
    ap.add_argument("--results", default=None)
    ap.add_argument("--experiment", default="configs/experiment_la_v2.yaml")
    ap.add_argument("--sets-config", default="configs/sets_c.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--random-draws", type=int, default=50)
    args = ap.parse_args(argv)

    exp_path = ROOT / args.experiment
    exp = yaml.safe_load(exp_path.read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / args.sets_config).read_text(encoding="utf-8"))
    dataset_tag = str(exp["dataset"]).replace("-", "")
    fit_dir = ROOT / exp["output_root"] / "recon_fit"
    params = json.loads((fit_dir / "params.json").read_text(encoding="utf-8"))
    ok, message = registry.verify_config_hash(params.get("config_sha256"), exp_path)
    if not ok:
        print(message, file=sys.stderr)
        return 1
    ok, message, data_fp = registry.verify_data_fingerprint(
        params.get("data_fingerprint"), ROOT / exp["processed_dir"]
    )
    if not ok:
        print(f"数据一致性校验失败：{message}", file=sys.stderr)
        return 1
    alpha = float(params["chosen"]["alpha"])
    beta = float(params["chosen"]["beta"])

    if args.cache:
        cache_path = Path(args.cache)
    else:
        patterns = [f"09_set_cache_{dataset_tag}_*.npz"]
        if dataset_tag == "metrla":
            patterns.append("09_set_cache_full_*.npz")
        candidates = sorted(p for pat in patterns for p in (ROOT / "reports").glob(pat))
        if not candidates:
            print(f"找不到 {exp['dataset']} 的集合缓存；请显式给 --cache", file=sys.stderr)
            return 1
        cache_path = candidates[-1]
    res_path = Path(args.results) if args.results else sorted((ROOT / "reports").glob("10_*sets_c2_*.json"))[-1]
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    if payload.get("dataset", "metr-la") != exp["dataset"]:
        print(f"10 的结果数据集为 {payload.get('dataset')}，与实验配置不一致", file=sys.stderr)
        return 1
    data = np.load(cache_path, allow_pickle=True)
    labels = data["labels"].astype(np.float64); losses = data["losses"].astype(np.float64)
    masks = data["masks"].astype(bool); z = data["z"].astype(np.float64); ctx = data["ctx"].astype(np.float64)

    n_train = int(cfg["split"]["train_days"]); n_val = int(cfg["split"]["val_days"])
    days = ctx[:, 0].astype(int)
    tr = days < n_train; te = days >= n_train + n_val
    z_mean = z[tr].mean(axis=(0, 1), keepdims=True); z_std = z[tr].std(axis=(0, 1), keepdims=True)
    z_std[z_std < 1e-8] = 1.0
    zs = (z - z_mean) / z_std

    ds = load_dataset(exp["dataset"], root=ROOT, processed_dir=str(ROOT / exp["processed_dir"]))
    pool = [int(x) for x in data["pool_nodes"][0]]
    from qe.sets_model import AdditiveSet, DeepSets
    models = {}
    for name, cls in (("deepset", DeepSets), ("additive", AdditiveSet)):
        model = cls(z.shape[2], z.shape[2], 32)
        state = {k: torch.tensor(v) for k, v in payload["weights"][f"{name}_seed0"].items()}
        model.load_state_dict(state); model.eval(); models[name] = model

    scale = float(payload["label_scale"])
    te_idx = np.where(te)[0]
    order = greedy_static_order(ds, alpha, beta, pool)
    results = {name: {k: [] for k in (1, 2, 3)} for name in
               ("deepset", "additive", "random", "topk_var", "greedy_static")}
    rng = np.random.default_rng(0)

    with torch.no_grad():
        for ci in te_idx:
            zz = torch.tensor(zs[ci][None], dtype=torch.float32)
            mm = torch.tensor(masks[ci], dtype=torch.bool)
            cvec = zz.mean(dim=1)
            for name in ("deepset", "additive"):
                pred = models[name](zz.repeat(len(SUBSETS), 1, 1), cvec.repeat(len(SUBSETS), 1), mm).numpy() * scale
                for k in (1, 2, 3):
                    idx = np.where(SIZES == k)[0]; pick = idx[np.argmax(pred[idx])]
                    best = idx[np.argmax(labels[ci, idx])]
                    results[name][k].append(float(labels[ci, best] - labels[ci, pick]))
            var = z[ci][:, 6]
            top = [int(pool[i]) for i in np.argsort(-var)[:3]]
            for k in (1, 2, 3):
                idx = np.where(SIZES == k)[0]; best = idx[np.argmax(labels[ci, idx])]
                # Top-K：按训练变异性选前 k 个池内节点
                subset = tuple(sorted(range(10)[i] for i in np.argsort(-var)[:k]))
                pick = INDEX[subset]
                results["topk_var"][k].append(float(labels[ci, best] - labels[ci, pick]))
                # Greedy-static：A-最优顺序前 k 个
                subset = tuple(sorted(order[:k])); pick = INDEX[subset]
                results["greedy_static"][k].append(float(labels[ci, best] - labels[ci, pick]))
                # Random：k 子集均匀抽取
                cand = [s for s in idx]
                picks = rng.choice(cand, size=min(args.random_draws, len(cand)), replace=False)
                results["random"][k].append(float(np.mean(labels[ci, best] - labels[ci, picks])))

    out = {name: {f"K={k}": float(np.mean(v)) for k, v in per.items()} for name, per in results.items()}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    dst = Path(args.out) if args.out else ROOT / "reports" / f"11_{dataset_tag}_pool_baselines.json"
    dst.write_text(json.dumps({
        "regret": out,
        "cache": cache_path.name,
        "results": res_path.name,
        "dataset": exp["dataset"],
        "reconstructor": {"alpha": alpha, "beta": beta},
        "fingerprints": {
            "experiment_config": qe_io.sha256_file_normalized(exp_path),
            "sets_config": qe_io.sha256_file_normalized(ROOT / args.sets_config),
            "params": qe_io.sha256_file(fit_dir / "params.json"),
            "data": data_fp,
            "script": qe_io.sha256_file(Path(__file__)),
        },
        "note": "池内同预算；Random 为 50 次抽样均值；Greedy-static 使用该数据集冻结的 α/β",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {dst.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
