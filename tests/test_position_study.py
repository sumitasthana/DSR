import shutil

import pandas as pd
import pytest
import torch

from src import position_study as study
from src.stage_b_start import development_split


def test_balance(config):
    orders = study.orders(config)
    assert len(orders) == 15
    for position in zip(*orders):
        assert sorted(position) == list(range(15))
    assert len(orders)*len(config["seeds"])*len(config["equal_rank"]["targets"])*16 == 7200


def test_first_alone_is_not_a_trend(config):
    frame = pd.DataFrame([dict(seed=0, position=i, source=i, drop=90 if i == 1 else i,
                               alignment=0, retain_change=0, worst_rebound=0, old_before=0,
                               worst_old=0, source_change=0, update_norm=0) for i in range(1, 17)])
    row = study.summarize(frame, config["notebook10"])["decisions"].iloc[0]
    assert row.first_pass and not row.trend_pass
    frame["drop"] = 90 - frame.position * 3
    row = study.summarize(frame, config["notebook10"])["decisions"].iloc[0]
    assert row.trend_pass and not row.first_pass


def test_blocks(config, tmp_path):
    remote = tmp_path / "remote"

    class Store:
        def runs(self):
            return ["run"] if remote.exists() else []

        def put(self, folder, run):
            shutil.copytree(folder, remote, dirs_exist_ok=True)

        def get(self, run, dest):
            shutil.copytree(remote, dest, dirs_exist_ok=True)

    config["stage_b_start"].update(tasks=4, fixed_retain_start=5, dev_per_class=4)
    config["projection"]["rank"] = 1
    config["model"]["feature_dim"] = 4
    config["unlearn"]["epochs"] = 2
    config["equal_rank"]["targets"] = [3, 4]
    config["seeds"] = [0, 1]
    config["notebook10"].update(base_order=[0, 1, 2], early=[2], late=[3])
    gen = torch.Generator().manual_seed(7)
    data = {"features": torch.randn(96, 4, generator=gen).double(), "labels": torch.arange(96) % 6}
    head = {"weight": torch.randn(4, 6, generator=gen).double(), "bias": torch.zeros(6).double()}
    fit, dev, _ = development_split(data, config["stage_b_start"], 6)
    identity = {"cache": {"config": config}, "orders": study.orders(config)}
    store = Store()
    out = tmp_path / "run"
    pending = study.resume(identity, out, store)
    original = study.run((head, fit, dev), identity, out, store, pending)
    assert len(original) == 48
    assert original[original.position == 4].source.isna().all()
    assert original.groupby(["seed", "source", "position"]).size().eq(2).all()
    study.path_for(remote, 1, 2).unlink()
    restored = tmp_path / "fresh" / "run"
    pending = study.resume(identity, restored, store)
    assert pending == [(1, 2)]
    frame = study.run((head, fit, dev), identity, restored, store, pending)
    pd.testing.assert_frame_equal(frame, original)
    tables = study.summarize(frame, config["notebook10"])
    assert study.finish(frame, tables, identity, restored, store)
    assert study.resume(identity, restored, store) == []
    with pytest.raises(ValueError):
        study.resume(dict(identity, changed=True), restored, store)
