"""Persist Tiny ImageNet features, heads and run records together in R2."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from torchvision import models
from torchvision.datasets.utils import check_integrity, download_url

from .common import digest, file_hash, provenance, save_tensors, seed_everything
from .equal_rank_study import sync_file
from .models import checkpoint_hash
from .run_m5 import write_once
from .stage_b_start import development_split


def archive(cfg):
    v = cfg["vit"]
    root = Path(cfg["data"]["root"])
    root.mkdir(parents=True, exist_ok=True)
    path = root / v["archive"]
    for url in v["urls"]:
        if check_integrity(path, v["md5"]):
            break
        try:
            download_url(url, str(root), filename=path.name, md5=v["md5"])
        except (OSError, RuntimeError) as exc:
            print("Download failed", exc)
    if not check_integrity(path, v["md5"]):
        raise IOError("Tiny ImageNet archive missing or checksum mismatch")
    return path


def index_images(z, v):
    root = "tiny-imagenet-200/"
    names = sorted(z.read(root + "wnids.txt").decode().split())
    if len(set(names)) != v["classes"] or len(names) != v["classes"]:
        raise ValueError("Unexpected class count")
    gen = torch.Generator().manual_seed(v["source_seed"])
    classes = [names[i] for i in torch.randperm(len(names), generator=gen)]
    ids = {name: i for i, name in enumerate(classes)}
    train = [(f, ids[f.split("/")[2]]) for f in sorted(z.namelist())
             if f.startswith(root + "train/") and f.endswith(".JPEG")]
    val = []
    for line in z.read(root + "val/val_annotations.txt").decode().splitlines():
        name, label, *_ = line.split()
        val.append((root + "val/images/" + name, ids[label]))
    for split, rows in [("train", train), ("val", val)]:
        counts = torch.bincount(torch.tensor([y for _, y in rows]), minlength=len(classes))
        if not (counts == v[split + "_count"]).all() or len(set(f for f, _ in rows)) != len(rows):
            raise ValueError(split)
    return classes, train + val


def load_tensor(path, sha):
    if file_hash(path) != sha:
        raise ValueError(f"Corrupt tensor file {path}")
    return torch.load(path, weights_only=True, map_location="cpu")


def start(cfg, store, device="cuda"):
    v = cfg["vit"]
    torch.set_num_threads(cfg["runtime"]["threads"])
    path = archive(cfg)
    with ZipFile(path) as z:
        classes, rows = index_images(z, v)
    weights = models.ViT_B_16_Weights[v["weights"]]
    model = models.vit_b_16(weights=weights).eval().requires_grad_(False)
    sha = checkpoint_hash(model)
    model.heads = torch.nn.Identity()
    transform = weights.transforms()
    out = Path("outputs") / v["preparation"]
    if out.name in store.runs():
        store.get(out.name, out)
    meta = dict(notebook="11_vit_tiny_features.ipynb", config=cfg, environment=provenance(),
                classes=classes, archive_sha256=file_hash(path), checkpoint_sha256=sha,
                transform=str(transform), evaluation="Frozen ViT-B/16 class token, uncentered float32",
                limitations="ImageNet pretraining may overlap these classes and images.",
                rule="Every head must meet head_min_pct on the training development split.")
    write_once(out / "metadata.json", meta)
    sync_file(store, out / "metadata.json")
    return out, meta, path, rows, model.to(device), transform


def parts(v):
    size = v["classes"] * (v["train_count"] + v["val_count"])
    return [(i, min(i + v["shard"], size)) for i in range(0, size, v["shard"])]


def checkpoint(out, meta, key, create=None):
    log = out / (key + ".jsonl")
    path = out / (key + ".pt")
    if not log.exists():
        if create is None:
            raise ValueError(f"Incomplete preparation: {key}")
        # An interruption can leave a verified R2 tensor without its final record.
        if not path.exists():
            save_tensors(path, create())
        record = dict(identity=digest(meta), sha256=file_hash(path), key=key)
        tmp = log.with_suffix(".tmp")
        tmp.write_text(json.dumps(record) + "\n")
        tmp.replace(log)
    record = json.loads(log.read_text())
    if record["identity"] != digest(meta) or record["key"] != key:
        raise ValueError(key)
    return load_tensor(path, record["sha256"])


@torch.inference_mode()
def extract(state, store):
    out, meta, path, rows, model, transform = state
    v = meta["config"]["vit"]
    device = next(model.parameters()).device
    with ZipFile(path) as z:
        for i, end in parts(v):
            def create():
                batches = []
                for j in range(i, end, v["batch"]):
                    images = [transform(Image.open(io.BytesIO(z.read(f))).convert("RGB"))
                              for f, _ in rows[j:min(j + v["batch"], end)]]
                    batches.append(model(torch.stack(images).to(device)).cpu())
                return dict(features=torch.cat(batches), labels=torch.tensor([y for _, y in rows[i:end]]))
            key = f"features-{i}"
            data = checkpoint(out, meta, key, create)
            if data["features"].shape != (end-i, v["width"]) or not data["features"].isfinite().all():
                raise ValueError(key)
            sync_file(store, out / (key + ".pt"))
            sync_file(store, out / (key + ".jsonl"))
            print("Verified images", end, "/", len(rows), flush=True)


def splits(out, meta):
    cfg = meta["config"]
    v = cfg["vit"]
    chunks = [checkpoint(out, meta, f"features-{i}") for i, _ in parts(v)]
    full = {k: torch.cat([c[k] for c in chunks]) for k in ("features", "labels")}
    cut = v["classes"] * v["train_count"]
    train = {k: x[:cut] for k, x in full.items()}
    val = {k: x[cut:] for k, x in full.items()}
    fit, dev, split = development_split(train, cfg["stage_b_start"], v["classes"])
    return fit, dev, val, split


def train_head(fit, v, seed):
    seed_everything(seed)
    model = torch.nn.Linear(v["width"], v["classes"])
    optimizer = torch.optim.Adam(model.parameters(), lr=v["head_lr"])
    for _ in range(v["head_epochs"]):
        for idx in torch.randperm(len(fit["labels"])).split(v["head_batch"]):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(fit["features"][idx]), fit["labels"][idx])
            loss.backward()
            optimizer.step()
    return dict(weight=model.weight.detach().T.contiguous(), bias=model.bias.detach())


def fit_heads(out, meta, store):
    fit, dev, _, split = splits(out, meta)
    write_once(out / "split.json", split)
    cfg = meta["config"]
    rows = []
    for seed in cfg["seeds"]:
        key = f"head-{seed}"
        head = checkpoint(out, meta, key, lambda: train_head(fit, cfg["vit"], seed))
        logits = dev["features"] @ head["weight"] + head["bias"]
        if not logits.isfinite().all():
            raise ValueError(key)
        correct = int((logits.argmax(1) == dev["labels"]).sum())
        accuracy = 100 * correct / len(logits)
        rows.append(dict(seed=seed, correct=correct, total=len(logits), accuracy=accuracy,
                         passed=accuracy >= cfg["vit"]["head_min_pct"]))
        sync_file(store, out / (key + ".pt"))
        sync_file(store, out / (key + ".jsonl"))
        print(rows[-1])
    return pd.DataFrame(rows)


def finish(out, meta, frame, store):
    frame.to_csv(out / "heads.csv", index=False)
    fig, ax = plt.subplots()
    ax.bar(frame.seed.astype(str), frame.accuracy)
    ax.set(xlabel="Head seed", ylabel="Development accuracy (%)", ylim=(0, 100))
    fig.savefig(out / "heads.png")
    plt.close(fig)
    store.put(out, out.name)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        store.get(out.name, root)
        for f in out.iterdir():
            if file_hash(root / f.name) != file_hash(f):
                raise IOError(f)
            print(f.name, f.stat().st_size)
        pd.testing.assert_frame_equal(pd.read_csv(root / "heads.csv"), frame)
        plt.imread(root / "heads.png")
        for log in root.glob("*.jsonl"):
            checkpoint(root, meta, log.stem)
    ready = out / "ready.json"
    write_once(ready, dict(identity=digest(meta), passed=bool(frame.passed.all())))
    sync_file(store, ready)
    return True
