import io
import shutil
from zipfile import ZipFile

import pytest
import torch
from PIL import Image
from torchvision.transforms import ToTensor

from src import position_study as study
from src import tiny_features as tiny
from src import vit_position as vit


class Store:
    def __init__(self, root):
        self.root = root

    prefix = "dsr"

    def keys(self, prefix):
        run = prefix.split("/")[1]
        return [prefix + f.name for f in (self.root / run).iterdir()]

    def runs(self):
        return [p.name for p in self.root.iterdir()]

    def put(self, folder, run):
        shutil.copytree(folder, self.root / run, dirs_exist_ok=True)

    def get(self, run, dest):
        shutil.copytree(self.root / run, dest, dirs_exist_ok=True)


def test_vit_handoff(config, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(7)
    torch.set_num_threads(1)
    store = Store(tmp_path / "r2")
    store.root.mkdir()
    config["seeds"] = [0, 1]
    config["stage_b_start"].update(tasks=4, fixed_retain_start=5, dev_per_class=2)
    config["equal_rank"]["targets"] = [3, 4]
    config["notebook10"].update(base_order=[0, 1, 2], early=[2], late=[3])
    config["unlearn"]["epochs"] = 2
    v = config["vit"]
    v.update(width=8, classes=6, train_count=12, val_count=3,
             batch=5, head_min_pct=0, head_epochs=2, ranks=[1, 2], shard=28)
    path = tmp_path / "test.zip"
    root = "tiny-imagenet-200/"
    with ZipFile(path, "w") as z:
        z.writestr(root + "wnids.txt", "\n".join(f"n{i}" for i in range(6)))
        lines = []
        for i in range(6):
            for j in range(15):
                f = io.BytesIO()
                Image.new("RGB", (2, 2), (i*30, j*15, 150)).save(f, format="JPEG")
                name = f"{i}_{j}.JPEG"
                if j < 12:
                    z.writestr(root + f"train/n{i}/images/" + name, f.getvalue())
                else:
                    lines.append(f"{name}\tn{i}")
                    z.writestr(root + "val/images/" + name, f.getvalue())
        z.writestr(root + "val/val_annotations.txt", "\n".join(lines))
    with ZipFile(path) as z:
        names, rows = tiny.index_images(z, v)
    meta = dict(config=config, classes=names, transform="synthetic")
    out = tmp_path / "outputs" / v["preparation"]
    tiny.write_once(out / "metadata.json", meta)
    tiny.sync_file(store, out / "metadata.json")
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 8))
    state = out, meta, path, rows, model, ToTensor()
    tiny.extract(state, store)
    remote = store.root / out.name
    assert len(list(remote.glob("features-*.pt"))) == len(tiny.parts(v))
    # Recover in a new workspace after losing a single completion marker.
    (remote / "features-0.jsonl").unlink()
    shutil.rmtree(out)
    store.get(out.name, out)
    tiny.extract(state, store)
    heads = tiny.fit_heads(out, meta, store)
    assert tiny.finish(out, meta, heads, store)
    assert len(list(remote.glob("head-*.pt"))) == len(config["seeds"])
    shutil.rmtree(out)
    from copy import deepcopy
    fresh = deepcopy(config)
    fresh["data"]["root"] = "/content/DSR12/data"
    fresh["cache"]["root"] = "/content/DSR12/outputs/m0"
    inputs, source = vit.load_inputs(fresh, store)
    shutil.copytree(remote, store.root / vit.LEGACY, ignore=shutil.ignore_patterns("*.pt"))
    bundle = tmp_path / "original.zip"
    with ZipFile(bundle, "w") as z:
        for f in remote.glob("*.pt"):
            z.write(f, "folder/" + f.name)
        z.writestr("../ignore", "unrelated")
    fresh["vit"]["preparation"] = "missing"
    (store.root / "missing").mkdir()
    (store.root / vit.TRANSFER).mkdir()
    content = tmp_path / "content"
    vit.ensure_preparation(fresh, store, content, lambda: [bundle])
    assert not (content / "ignore").exists()
    shutil.rmtree(content)
    vit.ensure_preparation(fresh, store, content, lambda: pytest.fail("Unexpected upload"))
    restored, _ = vit.load_inputs(fresh, store)
    torch.testing.assert_close(restored[0][0]["weight"], inputs[0][0]["weight"])
    for rank in v["ranks"]:
        identity, dest = vit.plan(config, source, rank)
        pending = study.resume(identity, dest, store)
        result = vit.run_rank(config, inputs, identity, dest, store, pending)
        assert len(result["positions"]) == 8
        assert study.resume(identity, dest, store) == []
    (remote / "head-0.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt"):
        vit.load_inputs(config, store)


def test_cached_adapter_matches_dense(config):
    from src.unlearn import train_adapter
    config["unlearn"]["epochs"] = 3
    torch.manual_seed(8)
    x, w, b, q = [torch.randn(*s, dtype=torch.double) for s in [(40, 8), (8, 6), (6,), (8, 4)]]
    q = torch.linalg.qr(q).Q
    args = (dict(features=x, labels=torch.arange(40) % 6), w, b, q @ q.T, config, 0)
    dense = train_adapter(*args)
    config["unlearn"]["cache_frozen_products"] = True
    fast = train_adapter(*args)
    torch.testing.assert_close(dense.effective_update(), fast.effective_update())
