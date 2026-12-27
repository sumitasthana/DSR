"""Compare five equal-dimensional choices for a single late deletion."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import digest, load_config, provenance, seed_everything
from .projection import SubspaceProjector
from .run_m0 import baseline_caches
from .run_m3 import forget_subsets
from .run_m5 import write_once
from .stage_b_start import development_split
from .unlearn import fused_logits, run_sequence, to_projection_dtype, train_adapter


def choices(space, gradient, rank, seed, trials=1):
    u = torch.linalg.svd(gradient, full_matrices=True).U

    def draw(index):
        gen = torch.Generator().manual_seed(seed + index)
        return torch.linalg.qr(torch.randn(len(u), rank, dtype=u.dtype, generator=gen)).Q

    bases = {"first": space.basis[:, :rank],
             "high": u[:, :rank], "low": u[:, -rank:]}
    matrices = {"remaining": space.matrix, **{k: q @ q.T for k, q in bases.items()}}
    for i in range(trials):
        q = draw(i)
        matrices["random" if trials == 1 else f"random-{i}"] = q @ q.T
    energy = gradient.square().sum()
    if not torch.isfinite(energy) or energy <= 0:
        raise ValueError("Undefined alignment")
    for name, p in matrices.items():
        torch.testing.assert_close(p, p.T)
        torch.testing.assert_close(p @ p, p)
        torch.testing.assert_close(p.trace(), p.new_tensor(float(rank)))
        yield name, p, float((p @ gradient).square().sum() / energy)


def measure(cfg, head, fit, dev, seed, *, targets=None, trials=1, persist=None,
            order=None, select=choices):
    opt = cfg["equal_rank"]
    start = cfg["stage_b_start"]
    n = start["tasks"] - 1
    rank = cfg["projection"]["rank"]
    strength = cfg["stage_b_order"]["lambda"]
    weight, bias = head["weight"], head["bias"]
    order = list(range(n)) if order is None else list(order)
    if sorted(order) != list(range(n)):
        raise ValueError("Invalid prefix order")
    prefix = run_sequence("intraining", forget_subsets(fit, order), head, cfg, seed,
                          seed_offsets=order)["updates"]
    space = SubspaceProjector(len(weight), cfg["projection"])
    for patch in prefix:
        if space.reserve(patch) != rank:
            raise ValueError("Unexpected prefix rank")
    labels = dev["labels"]
    totals = torch.bincount(labels, minlength=weight.shape[1])
    if not (totals == start["dev_per_class"]).all():
        raise ValueError("Incomplete development set")

    def scores(updates):
        logits = fused_logits(dev["features"], head, updates, strength, len(updates))
        correct = torch.bincount(labels[logits.argmax(1) == labels], minlength=len(totals))
        return (100.0 * correct.double() / totals).numpy()

    before = scores(prefix)
    rows = []
    for target in (opt["targets"] if targets is None else targets):
        offset = len(rows)
        if not n <= target < start["fixed_retain_start"]:
            raise ValueError("Target overlaps earlier or retained classes")
        subset, = forget_subsets(fit, [target])
        w = weight.detach().requires_grad_()
        loss = torch.nn.functional.cross_entropy(subset["features"] @ w + bias, subset["labels"])
        gradient, = torch.autograd.grad(loss, w)
        draw_seed = opt["random_seed"] + seed
        if trials > 1:
            draw_seed = opt["random_seed"] + (seed * weight.shape[1] + target) * trials
        for branch, p, alignment in select(space, gradient, rank, draw_seed, trials):
            patch = train_adapter(subset, weight, bias, p, cfg, seed * 100 + n).effective_update().detach()
            torch.testing.assert_close(p @ patch, patch)
            effective = torch.linalg.matrix_rank(patch, atol=cfg["projection"]["rank_atol"],
                                                 rtol=cfg["projection"]["rank_rtol"]).item()
            after = scores(prefix + [patch])
            delta = after - before
            rows.append(dict(seed=seed, target=target, branch=branch, alignment=alignment,
                             before=before[target], after=after[target], drop=-delta[target],
                             worst_rebound=max(0., delta[:n].max()), worst_old=after[:n].max(),
                             retain_change=delta[start["fixed_retain_start"]:].mean(),
                             effective_rank=effective, free_rank=space.free_rank, update_norm=patch.norm().item(), before_all=before.tolist(),
                             after_all=after.tolist()))
        if persist:
            persist(target, rows[offset:])
    return rows


def evaluate(frame, opt):
    results = []
    for seed, group in frame.groupby("seed"):
        drops = group.pivot(index="target", columns="branch", values="drop")
        natural = group[group.branch.isin(["remaining", "random", "first"])]
        train = natural[natural.target < opt["prediction_start"]]
        test = natural[natural.target >= opt["prediction_start"]]
        slope, intercept = np.polyfit(train.alignment, train["drop"], 1)
        error = (test["drop"] - (intercept + slope * test.alignment)).abs().mean()
        baseline = (test["drop"] - train["drop"].mean()).abs().mean()
        gap = (drops.high - drops.low).mean()
        results.append(dict(seed=seed, gap=gap, slope=slope, intercept=intercept, mae=error,
                            baseline_mae=baseline, direction_pass=gap >= opt["min_gap_pp"],
                            prediction_pass=slope > 0 and error < baseline))
    return pd.DataFrame(results)


def main():
    cfg = load_config("config.yaml")
    opt = cfg["equal_rank"]
    out = Path("outputs") / opt["run_label"]
    torch.set_num_threads(cfg["runtime"]["threads"])
    seed_everything(cfg["seeds"][0])
    _, cache, head, caches = baseline_caches(cfg, provenance(), splits=("train",))
    fit, dev, split = development_split(caches["train"], cfg["stage_b_start"], cfg["model"]["classes"])
    head, fit, dev = [to_projection_dtype(x, cfg) for x in (head, fit, dev)]
    identity = dict(cache=cache, split=split)
    write_once(out / "metadata.json", identity)
    rows = []
    for seed in cfg["seeds"]:
        path = out / f"seed-{seed}.json"
        if not path.exists():
            data = measure(cfg, head, fit, dev, seed)
            write_once(path, dict(identity=digest(identity), rows=data, sha256=digest(data)))
        record = json.loads(path.read_text())
        if record["identity"] != digest(identity) or digest(record["rows"]) != record["sha256"]:
            raise ValueError(path)
        rows.extend(record["rows"])
        print("Verified seed", seed, flush=True)
    frame = pd.DataFrame(rows).drop(columns=["before_all", "after_all"])
    if len(frame) != len(cfg["seeds"]) * len(opt["targets"]) * 5:
        raise ValueError("Missing branches")
    frame.to_csv(out / "measurements.csv", index=False)
    summary = evaluate(frame, opt)
    summary.to_csv(out / "prediction.csv", index=False)
    print(summary.to_string(index=False))
    means = frame.groupby(["seed", "branch"])[["drop", "worst_rebound", "worst_old", "retain_change"]].mean()
    print(means.round(3).to_string())


if __name__ == "__main__":
    main()
