"""Notebook 09. Resume complete target blocks and compare random subspaces."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .common import digest, file_hash, provenance, seed_everything
from .run_equal_rank import measure
from .run_m0 import baseline_caches
from .run_m5 import write_once
from .stage_b_start import development_split
from .unlearn import to_projection_dtype


def prepare(cfg):
    torch.set_num_threads(cfg["runtime"]["threads"])
    seed_everything(cfg["seeds"][0])
    _, cache, head, caches = baseline_caches(cfg, provenance(), splits=("train",))
    fit, dev, split = development_split(caches["train"], cfg["stage_b_start"], cfg["model"]["classes"])
    inputs = tuple(to_projection_dtype(x, cfg) for x in (head, fit, dev))
    metadata = dict(notebook="09_cifar100_equal_rank.ipynb", cache=cache, split=split,
                    feature_hash=digest([hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
                            for x in (fit["features"], fit["labels"], dev["features"], dev["labels"])]),
                    evaluation="Frozen head, fixed normalization, official train development split",
                    limits="One checkpoint and prefix order. Accuracy cannot establish data erasure.",
                    rule="Each seed: high-low >= min_gap_pp, positive random slope and lower held-out MAE than random mean.")
    return inputs, metadata


def blocks(cfg):
    return [(s, t) for s in cfg["seeds"] for t in cfg["equal_rank"]["targets"]]


def checkpoint(out, seed, target):
    return out / f"seed-{seed}-target-{target}.jsonl"


def read_block(path, identity, seed, target, trials):
    record = json.loads(path.read_text(encoding="utf8"))
    rows = record["rows"]
    expected = {"remaining", "first", "high", "low"} | {f"random-{i}" for i in range(trials)}
    if (record["identity"] != digest(identity) or record["sha256"] != digest(rows)
            or len(rows) != len(expected) or {r["branch"] for r in rows} != expected
            or any((r["seed"], r["target"]) != (seed, target) for r in rows)
            or any(r["before_all"] != rows[0]["before_all"] for r in rows)):
        raise ValueError(f"Inconsistent target record {path}")
    return rows


def sync_file(store, path):
    with TemporaryDirectory() as tmp:
        (Path(tmp) / path.name).write_bytes(path.read_bytes())
        store.put(Path(tmp), path.parent.name)


def resume(cfg, identity, out, store):
    if out.name in store.runs():
        store.get(out.name, out)
    write_once(out / "metadata.json", identity)
    sync_file(store, out / "metadata.json")
    pending = []
    for seed, target in blocks(cfg):
        path = checkpoint(out, seed, target)
        if path.exists():
            read_block(path, identity, seed, target, cfg["notebook09"]["random_trials"])
        else:
            pending.append((seed, target))
    return pending


def run(cfg, inputs, identity, out, store, pending):
    trials = cfg["notebook09"]["random_trials"]
    if trials < 2:
        raise ValueError("Need multiple random draws")
    for seed in cfg["seeds"]:
        targets = [t for s, t in pending if s == seed]
        if not targets:
            continue

        def persist(target, rows):
            path = checkpoint(out, seed, target)
            record = dict(identity=digest(identity), sha256=digest(rows), rows=rows)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf8")
            read_block(tmp, identity, seed, target, trials)
            tmp.replace(path)
            sync_file(store, path)
            print(f"Saved seed {seed}, target {target}, {len(rows)} measurements", flush=True)

        measure(cfg, *inputs, seed, targets=targets, trials=trials, persist=persist)
    rows = [r for s, t in blocks(cfg)
            for r in read_block(checkpoint(out, s, t), identity, s, t, trials)]
    frame = pd.DataFrame(rows).drop(columns=["before_all", "after_all"])
    frame["condition"] = frame.branch.str.split("-").str[0]
    return frame


def summarize(frame, opt):
    metrics = ["alignment", "drop", "retain_change", "worst_old", "worst_rebound", "update_norm"]
    target = frame.groupby(["seed", "target", "condition"])[metrics].mean()
    means = target.groupby(["seed", "condition"]).mean()
    records = []
    for seed, sample in frame[frame.condition == "random"].groupby("seed"):
        train = sample[sample.target < opt["prediction_start"]]
        test = sample[sample.target >= opt["prediction_start"]]
        slope, intercept = np.polyfit(train.alignment, train["drop"], 1)
        mae = (test["drop"] - (slope * test.alignment + intercept)).abs().mean()
        baseline = (test["drop"] - train["drop"].mean()).abs().mean()
        gap = means.loc[(seed, "high"), "drop"] - means.loc[(seed, "low"), "drop"]
        records.append(dict(seed=seed, gap=gap, slope=slope, intercept=intercept,
                            mae=mae, baseline_mae=baseline, improvement=baseline-mae,
                            direction_pass=gap >= opt["min_gap_pp"],
                            prediction_pass=slope > 0 and mae < baseline))
    return means, pd.DataFrame(records).set_index("seed")


def report(means, results):
    print("Target accuracy drop by seed (percentage points)")
    print(means["drop"].unstack().round(2).to_string())
    print("Mean and sample SD across seeds")
    print(means.groupby("condition").agg(["mean", "std"]).round(4).T.to_string())
    print(results.round(3).to_string())
    print(results.select_dtypes("number").agg(["mean", "std"]).round(3).to_string())
    print(f"Strongest minus weakest averaged {results.gap.mean():.2f} points. "
          f"Seeds meeting the gap rule: {results.direction_pass.sum()} of {len(results)}.")
    print(f"On unseen targets, alignment gave {results.mae.mean():.2f} points of average error "
          f"versus {results.baseline_mae.mean():.2f} for the random-trial mean. "
          f"Seeds meeting the prediction rule: {results.prediction_pass.sum()} of {len(results)}.")


def finish(frame, means, results, identity, out, store):
    tables = {"measurements": frame, "seed_summary": means.reset_index(),
              "prediction": results.reset_index()}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    means["drop"].unstack().T.plot.bar(ax=axes[0], rot=25, ylabel="Accuracy removed (points)")
    random = frame[frame.condition == "random"]
    axes[1].scatter(random.alignment, random["drop"], s=4, alpha=.25)
    axes[1].set(xlabel="Fraction of gradient energy retained", ylabel="Accuracy removed (points)")
    fig.savefig(out / "comparison.png")
    plt.close(fig)
    store.put(out, out.name)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        store.get(out.name, root)
        for path in sorted(out.iterdir()):
            if file_hash(path) != file_hash(root / path.name):
                raise IOError(path)
            print(path.name, path.stat().st_size, "bytes")
        if json.loads((root / "metadata.json").read_text()) != identity:
            raise ValueError("Metadata mismatch")
        for name, table in tables.items():
            if len(pd.read_csv(root / f"{name}.csv")) != len(table):
                raise ValueError(name)
        cfg = identity["cache"]["config"]
        for s, t in blocks(cfg):
            read_block(checkpoint(root, s, t), identity, s, t, cfg["notebook09"]["random_trials"])
        plt.imread(root / "comparison.png")
    return True
