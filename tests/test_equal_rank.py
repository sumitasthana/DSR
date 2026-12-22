import pandas as pd
import torch

from src.projection import SubspaceProjector
from src.common import load_config
from src.run_equal_rank import choices, evaluate


def test_same_rank_and_gradient_fraction():
    space = SubspaceProjector(4, load_config("config.yaml")["projection"])
    space.reserve(torch.diag(torch.tensor([1., 1., 0., 0.], dtype=torch.double)))
    gradient = torch.diag(torch.tensor([4., 3., 2., 1.], dtype=torch.double))
    branches = {k: (p, v) for k, p, v in choices(space, gradient, 2, 1)}
    assert len(branches) == 5
    assert all(torch.linalg.matrix_rank(p) == 2 for p, _ in branches.values())
    assert branches["high"][1] == branches["first"][1] == 25 / 30
    assert branches["low"][1] == branches["remaining"][1] == 5 / 30


def test_extremes_excluded_from_prediction():
    frame = pd.DataFrame([dict(seed=0, target=t, branch=b, alignment=x, drop=y)
                          for t in [15, 20] for b, x, y in
                          [("first", 0., 1.), ("random", 0.5, 2.), ("remaining", 1., 3.),
                           ("high", 1., 90.), ("low", 0., 0.)]])
    row = evaluate(frame, {"prediction_start": 20, "min_gap_pp": 10}).iloc[0]
    assert row.mae < 1e-10 and row.prediction_pass and row.gap == 90


def test_target_recovery_and_report(config, tmp_path):
    import shutil
    import pytest
    from src import equal_rank_study as study
    from src.stage_b_start import development_split

    remote = tmp_path / "remote"

    class Store:
        def runs(self):
            return ["pilot"] if remote.exists() else []

        def put(self, folder, run):
            shutil.copytree(folder, remote, dirs_exist_ok=True)

        def get(self, run, dest):
            shutil.copytree(remote, dest, dirs_exist_ok=True)

    config["stage_b_start"].update(tasks=4, fixed_retain_start=5, dev_per_class=4)
    config["projection"]["rank"] = 1
    config["unlearn"]["epochs"] = 2
    config["equal_rank"].update(targets=[3, 4], prediction_start=4)
    config["notebook09"]["random_trials"] = 3
    config["seeds"] = [0, 1]
    gen = torch.Generator().manual_seed(7)
    data = {"features": torch.randn(96, 4, generator=gen).double(), "labels": torch.arange(96) % 6}
    head = {"weight": torch.randn(4, 6, generator=gen).double(), "bias": torch.zeros(6).double()}
    fit, dev, _ = development_split(data, config["stage_b_start"], 6)
    identity = {"cache": {"config": config}}
    store = Store()
    out = tmp_path / "pilot"
    pending = study.resume(config, identity, out, store)
    original = study.run(config, (head, fit, dev), identity, out, store, pending)
    assert len(original) == 28
    assert original.groupby(["seed", "target"]).alignment.nunique().min() >= 3
    study.checkpoint(remote, 0, 4).unlink()
    restored = tmp_path / "fresh" / "pilot"
    pending = study.resume(config, identity, restored, store)
    assert pending == [(0, 4)]
    frame = study.run(config, (head, fit, dev), identity, restored, store, pending)
    pd.testing.assert_frame_equal(frame, original)
    means, results = study.summarize(frame, config["equal_rank"])
    study.report(means, results)
    assert study.finish(frame, means, results, identity, restored, store)
    assert study.resume(config, identity, restored, store) == []
    with pytest.raises(ValueError):
        study.resume(config, dict(identity, changed=True), restored, store)
