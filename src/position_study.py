"""Notebook 10. Compare all reserved spans while balancing class positions."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from . import equal_rank_study
from .common import digest, file_hash
from .run_equal_rank import measure
from .run_m5 import write_once


def orders(cfg):
    opt = cfg["notebook10"]
    base = opt["base_order"]
    n = cfg["stage_b_start"]["tasks"] - 1
    if sorted(base) != list(range(n)) or (n + 1) * cfg["projection"]["rank"] > cfg["model"]["feature_dim"]:
        raise ValueError("Expected one group per request plus one remaining group")
    early, late = map(set, (opt["early"], opt["late"]))
    if not early or not late or min(early) < 2 or max(early) >= min(late) or max(late) > n:
        raise ValueError("Invalid early or late positions")
    return [[(x + offset) % n for x in base] for offset in range(n)]


def prepare(cfg):
    inputs, identity = equal_rank_study.prepare(cfg)
    identity.update(notebook="10_cifar100_position.ipynb", orders=orders(cfg),
                    limits="One backbone. Balanced positions do not balance all predecessor pairs.",
                    rule="Each seed: early minus late >= min_gap_pp and negative slope excluding first. "
                         "Separately compare first minus early to min_gap_pp.")
    return inputs, identity


def spans(space, gradient, rank, _seed, _trials):
    energy = gradient.square().sum()
    if space.free_rank != rank or not torch.isfinite(energy) or energy <= 0:
        raise ValueError("Invalid free rank or gradient")
    # QR keeps each prefix span. Successive groups are orthogonal complements.
    matrices = [q @ q.T for q in space.basis.split(rank, dim=1)] + [space.matrix]
    torch.testing.assert_close(sum(matrices), torch.eye(len(gradient), dtype=gradient.dtype))
    for position, p in enumerate(matrices, 1):
        torch.testing.assert_close(p.T, p)
        torch.testing.assert_close(p @ p, p)
        torch.testing.assert_close(p.trace(), p.new_tensor(float(rank)))
        yield position, p, float((p @ gradient).square().sum() / energy)


def jobs(identity):
    return [(s, i) for s in identity["cache"]["config"]["seeds"]
            for i in range(len(identity["orders"]))]


def path_for(out, seed, index):
    return out / f"seed-{seed}-order-{index:02d}.jsonl"


def read_block(path, identity, seed, index):
    block = json.loads(path.read_text(encoding="utf8"))
    rows = block["rows"]
    order = identity["orders"][index]
    targets = identity["cache"]["config"]["equal_rank"]["targets"]
    expected = [(t, p) for t in targets for p in range(1, len(order) + 2)]
    if (block["identity"] != digest(identity) or block["sha256"] != digest(rows)
            or [(r["target"], r["branch"]) for r in rows] != expected
            or any(r["seed"] != seed or r["order"] != index or
                   r["before_all"] != rows[0]["before_all"] for r in rows)):
        raise ValueError(f"Inconsistent records in {path}")
    width = len(order) + 1
    totals = np.array([r["alignment"] for r in rows]).reshape(-1, width).sum(axis=1)
    cfg = identity["cache"]["config"]
    if width * cfg["projection"]["rank"] == cfg["model"]["feature_dim"]:
        np.testing.assert_allclose(totals, 1.)
    elif not np.isfinite(totals).all() or (totals > 1 + cfg["projection"]["feasibility_atol"]).any():
        raise ValueError("Invalid partial gradient energy")
    return rows


def resume(identity, out, store):
    if out.name in store.runs():
        store.get(out.name, out)
    write_once(out / "metadata.json", identity)
    equal_rank_study.sync_file(store, out / "metadata.json")
    pending = []
    for seed, index in jobs(identity):
        path = path_for(out, seed, index)
        if path.exists():
            read_block(path, identity, seed, index)
        else:
            pending.append((seed, index))
    return pending


def run(inputs, identity, out, store, pending, selector=spans):
    cfg = identity["cache"]["config"]
    for number, (seed, index) in enumerate(pending, 1):
        order = identity["orders"][index]
        tensors = inputs[seed] if isinstance(inputs, dict) else inputs
        rows = measure(cfg, *tensors, seed, order=order, select=selector)
        for r in rows:
            pos = r["branch"]
            source = order[pos-1] if pos <= len(order) else None
            r.update(order=index, source=source, old_before=max(r["before_all"][:len(order)]),
                     source_change=None if source is None else
                     r["after_all"][source] - r["before_all"][source])
        path = path_for(out, seed, index)
        record = dict(identity=digest(identity), sha256=digest(rows), rows=rows)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf8")
        read_block(tmp, identity, seed, index)
        tmp.replace(path)
        equal_rank_study.sync_file(store, path)
        print(f"{number}/{len(pending)} saved seed {seed}, order {index}", flush=True)
    data = [r for s, i in jobs(identity) for r in read_block(path_for(out, s, i), identity, s, i)]
    return pd.DataFrame(data).drop(columns=["before_all", "after_all"]).rename(columns={"branch": "position"})


def summarize(frame, opt):
    metrics = ["drop", "alignment", "retain_change", "worst_rebound", "old_before",
               "worst_old", "source_change", "update_norm"]
    profile = frame.groupby(["seed", "position"])[metrics].mean()
    classes = frame.groupby(["seed", "source", "position"])[metrics].mean()
    rows = []
    for seed, group in profile.groupby(level="seed"):
        y = group.droplevel("seed")["drop"]
        early, late = y.loc[opt["early"]].mean(), y.loc[opt["late"]].mean()
        slope = np.polyfit(y.index[1:-1], y.iloc[1:-1], 1)[0]
        rows.append(dict(seed=seed, first_gap=y.iloc[0]-early, early_gap=early-late,
                         slope=slope, first_pass=y.iloc[0]-early >= opt["min_gap_pp"],
                         trend_pass=early-late >= opt["min_gap_pp"] and slope < 0))
    return {"positions": profile.reset_index(), "classes": classes.reset_index(),
            "decisions": pd.DataFrame(rows)}


def finish(frame, tables, identity, out, store):
    files = dict(measurements=frame, **tables)
    for name, df in files.items():
        df.to_csv(out / f"{name}.csv", index=False)
    means = tables["positions"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, key, label in zip(axes, ["drop", "alignment"], ["Accuracy removed (points)", "Gradient fraction"]):
        wide = means.pivot(index="position", columns="seed", values=key)
        wide.plot(ax=ax, marker="o", ylabel=label, xlabel="Reservation position (last = unused)")
        ax.set_xticks(wide.index)
    fig.savefig(out / "position.png")
    plt.close(fig)
    store.put(out, out.name)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        store.get(out.name, root)
        for path in sorted(out.iterdir()):
            if file_hash(root / path.name) != file_hash(path):
                raise IOError(path)
            print(path.name, path.stat().st_size, "bytes")
        if json.loads((root / "metadata.json").read_text()) != identity:
            raise ValueError("Metadata mismatch")
        for seed, i in jobs(identity):
            read_block(path_for(root, seed, i), identity, seed, i)
        for name, df in files.items():
            pd.testing.assert_frame_equal(pd.read_csv(root / f"{name}.csv"), df, check_dtype=False)
        plt.imread(root / "position.png")
    return True
