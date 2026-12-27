"""Compare first-position effects at fixed and proportional ViT ranks."""
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
from zipfile import ZipFile

import torch

from . import position_study as study
from .common import digest, file_hash, provenance, seed_everything
from .tiny_features import checkpoint, parts, splits
from .unlearn import to_projection_dtype


LEGACY = "nb11-vit-tiny-v1"
TRANSFER = LEGACY + "-r2"


def compatible(original, current, transferred=False):
    saved = deepcopy(original)
    # The notebooks use different scratch checkout directories.
    for section in ("data", "cache"):
        saved[section]["root"] = current[section]["root"]
    if transferred:
        saved["vit"].pop("drive", None)
        saved["vit"]["preparation"] = current["vit"]["preparation"]
        saved["vit"]["validation"] = current["vit"]["validation"]
    return saved == current


def preparation(cfg, store):
    """A partial upload is not a usable preparation."""
    runs = store.runs()
    for name in (cfg["vit"]["preparation"], TRANSFER):
        if name in runs:
            prefix = f"{store.prefix}/{name}/"
            if prefix + "ready.json" in store.keys(prefix):
                return name
    return None


def collect(files, folder, expected):
    """Stage only named, hash-matched tensors, including nested ZIP members."""
    folder.mkdir(parents=True, exist_ok=True)
    missing = {name for name, sha in expected.items()
               if not (folder / name).is_file() or file_hash(folder / name) != sha}
    for path in files:
        if not missing:
            break
        if path.name in missing and file_hash(path) == expected[path.name]:
            shutil.copyfile(path, folder / path.name)
            missing.remove(path.name)
        elif path.suffix.lower() == ".zip":
            with ZipFile(path) as archive:
                for member in archive.infolist():
                    name = Path(member.filename).name
                    if name not in missing:
                        continue
                    with archive.open(member) as src, (folder / name).open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    if file_hash(folder / name) == expected[name]:
                        missing.remove(name)
    return sorted(missing)


def ensure_preparation(cfg, store, content, upload):
    if preparation(cfg, store):
        return
    if LEGACY not in store.runs():
        raise RuntimeError("Finish Notebook 11 before running Notebook 12.")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        store.get(LEGACY, root)
        meta = json.loads((root / "metadata.json").read_text())
        if not (root / "ready.json").exists() or not compatible(meta["config"], cfg, True):
            raise RuntimeError("Finish Notebook 11 with matching settings first.")
        keys = [f"features-{i}" for i, _ in parts(cfg["vit"])] + [f"head-{s}" for s in cfg["seeds"]]
        expected = {k + ".pt": json.loads((root / (k + ".jsonl")).read_text())["sha256"]
                    for k in keys}
    folder = content / "v1"
    candidates = list(content.glob("*.pt")) + list(content.glob("*.zip"))
    for parent in (folder, content / LEGACY):
        candidates.extend(parent.rglob("*.pt"))
        candidates.extend(parent.glob("*.zip"))
    missing = collect(candidates, folder, expected)
    if missing:
        print(f"Select the original Notebook 11 ZIP or {len(missing)} missing tensor files.")
        missing = collect(upload(), folder, expected)
    if missing:
        raise ValueError("Missing or mismatched tensors. Retry this cell with: " + ", ".join(missing))
    print("Verified all tensors. Copying to R2.", flush=True)
    transfer(folder, store)


def transfer(folder, store):
    """Copy completed v1 tensors from an existing folder without modifying the originals."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        store.get(LEGACY, root)
        meta = json.loads((root / "metadata.json").read_text())
        ready = root / "ready.json"
        if json.loads(ready.read_text()) != dict(identity=digest(meta), passed=True):
            raise ValueError("Incomplete or failed v1 run")
        ready_bytes = ready.read_bytes()
        ready.unlink()
        for log in root.glob("*.jsonl"):
            shutil.copyfile(Path(folder) / (log.stem + ".pt"), root / (log.stem + ".pt"))
            checkpoint(root, meta, log.stem)
        store.put(root, TRANSFER)
        with TemporaryDirectory() as check:
            store.get(TRANSFER, Path(check))
            for log in root.glob("*.jsonl"):
                checkpoint(Path(check), meta, log.stem)
        ready.write_bytes(ready_bytes)
        store.put(root, TRANSFER)


def load_inputs(cfg, store):
    v = cfg["vit"]
    torch.set_num_threads(cfg["runtime"]["threads"])
    seed_everything(cfg["seeds"][0])
    name = preparation(cfg, store)
    if not name:
        raise ValueError("No completed R2 preparation")
    transferred = name == TRANSFER
    out = Path("outputs") / name
    print("Loading R2 preparation", out.name)
    store.get(out.name, out)
    meta = json.loads((out / "metadata.json").read_text())
    ready = json.loads((out / "ready.json").read_text())
    if not compatible(meta["config"], cfg, transferred) or ready != dict(identity=digest(meta), passed=True):
        raise ValueError("Notebook 11 must pass with the same configuration")
    fit, _, val, split = splits(out, meta)
    if json.loads((out / "split.json").read_text()) != split:
        raise ValueError("Training split mismatch")
    fit, val = [to_projection_dtype(x, cfg) for x in (fit, val)]
    inputs = {}
    for seed in cfg["seeds"]:
        head = checkpoint(out, meta, f"head-{seed}")
        inputs[seed] = (to_projection_dtype(head, cfg), fit, val)
    records = {p.name: json.loads(p.read_text()) for p in out.glob("*.jsonl")}
    return inputs, dict(preparation=meta, split=split, records=records)


def plan(cfg, source, rank):
    local = deepcopy(cfg)
    v = cfg["vit"]
    local["projection"]["rank"] = rank
    local["unlearn"]["cache_frozen_products"] = True
    local["model"] = dict(entrypoint="vit_b_16", weights=v["weights"],
                          feature_dim=v["width"], classes=v["classes"])
    local["data"] = dict(dataset=v["archive"], preprocessing=source["preparation"]["transform"])
    local["stage_b_start"]["dev_per_class"] = v["val_count"]
    identity = dict(notebook="12_vit_tiny_position.ipynb", orders=study.orders(local),
                    cache=dict(config=local, environment=provenance()), source=source,
                    rule="First minus positions 2 to 5 >= min_gap_pp for each seed at each rank separately.",
                    evaluation="Official validation images. Full prefix rank required. Report final effective ranks.",
                    limitations="One pretrained backbone. Position balance does not balance every predecessor.")
    return identity, Path("outputs") / f"{v['validation']}-r{rank}"


def selector(cfg):
    def groups(space, gradient, rank, seed, trials):
        if space.free_rank == rank:
            yield from study.spans(space, gradient, rank, seed, trials)
            return
        # All targets within this seed and order share the same unused control.
        gen = torch.Generator().manual_seed(cfg["vit"]["residual_seed"] + seed)
        sample = torch.randn(len(gradient), rank, generator=gen, dtype=gradient.dtype)
        unused = torch.linalg.qr(space.matrix @ sample, mode="reduced").Q
        basis = torch.cat([space.basis, unused], dim=1)
        torch.testing.assert_close(basis.T @ basis, torch.eye(basis.shape[1], dtype=basis.dtype))
        energy = gradient.square().sum()
        if not torch.isfinite(energy) or energy <= 0:
            raise ValueError("Invalid gradient")
        for pos, q in enumerate(basis.split(rank, dim=1), 1):
            yield pos, q @ q.T, float((q.T @ gradient).square().sum() / energy)
    return groups


def analyze(frame, cfg, rank):
    if (frame.free_rank != cfg["vit"]["width"] - len(cfg["notebook10"]["base_order"]) * rank).any():
        raise ValueError("Unexpected remaining dimension")
    if not frame.effective_rank.between(0, rank).all():
        raise ValueError("Invalid fitted rank")
    print("Numerical rank of final changes", frame.effective_rank.value_counts().to_dict())
    tables = study.summarize(frame, cfg["notebook10"])
    tables["positions"]["energy_vs_uniform"] = tables["positions"].alignment * cfg["vit"]["width"] / rank
    ranks = frame.groupby(["seed", "position"]).effective_rank.agg(["min", "mean", "max"]).reset_index()
    tables["ranks"] = ranks
    tables["decisions"]["all_full_rank"] = frame.groupby("seed").effective_rank.min().eq(rank).to_numpy()
    tables["decisions"]["confirmed"] = tables["decisions"].first_pass & tables["decisions"].all_full_rank
    print(tables["decisions"].round(3).to_string(index=False))
    print(tables["decisions"].select_dtypes("number").agg(["mean", "std"]).round(3))
    return tables


def run_rank(cfg, inputs, identity, out, store, pending):
    rank = identity["cache"]["config"]["projection"]["rank"]
    frame = study.run(inputs, identity, out, store, pending, selector(cfg))
    tables = analyze(frame, cfg, rank)
    if not study.finish(frame, tables, identity, out, store):
        raise IOError("Incomplete verification")
    return tables
