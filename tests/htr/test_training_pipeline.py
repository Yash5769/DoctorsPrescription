"""End-to-end training smoke tests on a synthetic tree, forced onto the CPU."""

import json
import sys

import pytest
import torch

from rxpipeline.htr import evaluate as evaluate_mod
from rxpipeline.htr import train as train_mod

CONFIG = """
[data]
iam_root = "{root}"
splits_dir = "{splits}"
train_ids = "train.txt"
val_ids = "val.txt"
test_ids = "val.txt"
label_source = "xml"
ops = []
height = 32
max_width = 700
cache_dir = ""
subset_n = 0
val_on_train_subset = false
[model]
stem_channels = 8
stages = [[1, 16], [1, 32]]
lstm_hidden = 16
lstm_layers = 1
dropout = 0.0
shortcut_weight = 0.1
[train]
seed = 3
epochs = 2
batch_size = 2
eval_batch_size = 2
lr = 1e-3
weight_decay = 0.0
scheduler = "constant"
milestones = [0.5, 0.75]
warmup_epochs = 0
grad_clip = 5.0
amp = false
augment = true
deterministic = true
eval_every = 1
save_every = 0
num_workers = 0
[augment]
p = 0.5
"""


@pytest.fixture
def cfg_path(iam_tree, tmp_path):
    root, splits = iam_tree
    p = tmp_path / "cfg.toml"
    p.write_text(CONFIG.format(root=str(root).replace("\\", "/"), splits=str(splits).replace("\\", "/")))
    return p


def run_train(monkeypatch, cfg_path, tmp_path, exp_id, extra=()):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    argv = ["train", "--config", str(cfg_path), "--exp_id", exp_id, "--runs_dir", str(tmp_path / "runs"),
            "--results_dir", str(tmp_path / "results"), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    train_mod.main()


def losses(tmp_path, exp_id):
    lines = (tmp_path / "runs" / exp_id / "metrics.jsonl").read_text().splitlines()
    return [json.loads(l)["train_loss"] for l in lines]


def test_run_creates_all_artifacts(monkeypatch, cfg_path, tmp_path):
    run_train(monkeypatch, cfg_path, tmp_path, "EXP-T-001")
    run = tmp_path / "runs" / "EXP-T-001"
    for name in ("config.json", "environment.json", "metrics.jsonl", "best.pt", "last.pt", "vocab.json",
                 "predictions_val.tsv", "summary.json"):
        assert (run / name).exists(), name
    assert (tmp_path / "results" / "EXP-T-001" / "summary.json").exists()
    assert not list((tmp_path / "results" / "EXP-T-001").glob("*.pt"))      # checkpoints stay out of results
    env = json.loads((run / "environment.json").read_text())
    assert {"python", "torch", "git", "split_sha256", "code_sha256", "parameters"} <= env.keys()
    assert len(losses(tmp_path, "EXP-T-001")) == 2


def test_experiment_ids_are_never_reused(monkeypatch, cfg_path, tmp_path):
    run_train(monkeypatch, cfg_path, tmp_path, "EXP-T-002")
    before = (tmp_path / "runs" / "EXP-T-002" / "metrics.jsonl").read_text()
    with pytest.raises(SystemExit):
        run_train(monkeypatch, cfg_path, tmp_path, "EXP-T-002")
    assert (tmp_path / "runs" / "EXP-T-002" / "metrics.jsonl").read_text() == before


def test_same_seed_same_losses_and_different_seed_differs(monkeypatch, cfg_path, tmp_path):
    run_train(monkeypatch, cfg_path, tmp_path, "EXP-T-003")
    run_train(monkeypatch, cfg_path, tmp_path, "EXP-T-004")
    run_train(monkeypatch, cfg_path, tmp_path, "EXP-T-005", ["--set", "train.seed=4"])
    assert losses(tmp_path, "EXP-T-003") == losses(tmp_path, "EXP-T-004")
    assert losses(tmp_path, "EXP-T-003") != losses(tmp_path, "EXP-T-005")


def test_resume_continues_from_last_epoch(monkeypatch, cfg_path, tmp_path):
    run_train(monkeypatch, cfg_path, tmp_path, "EXP-T-006", ["--set", "train.epochs=1"])
    run_train(monkeypatch, cfg_path, tmp_path, "EXP-T-006", ["--set", "train.epochs=2", "--resume"])
    lines = (tmp_path / "runs" / "EXP-T-006" / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(l)["epoch"] for l in lines] == [1, 2]


def test_resumed_run_matches_uninterrupted_run(monkeypatch, cfg_path, tmp_path):
    run_train(monkeypatch, cfg_path, tmp_path, "EXP-T-010", ["--set", "train.epochs=3"])
    run_train(monkeypatch, cfg_path, tmp_path, "EXP-T-011", ["--set", "train.epochs=1"])
    run_train(monkeypatch, cfg_path, tmp_path, "EXP-T-011", ["--set", "train.epochs=3", "--resume"])
    assert losses(tmp_path, "EXP-T-010") == losses(tmp_path, "EXP-T-011")


def test_bad_override_rejected(monkeypatch, cfg_path, tmp_path):
    with pytest.raises(SystemExit):
        run_train(monkeypatch, cfg_path, tmp_path, "EXP-T-007", ["--set", "nosection.key=1"])


def test_test_split_requires_confirmation(monkeypatch, cfg_path, tmp_path):
    run_train(monkeypatch, cfg_path, tmp_path, "EXP-T-008")
    run = str(tmp_path / "runs" / "EXP-T-008")
    monkeypatch.setattr(sys, "argv", ["evaluate", "--run", run, "--split", "test"])
    with pytest.raises(SystemExit):
        evaluate_mod.main()
    monkeypatch.setattr(sys, "argv", ["evaluate", "--run", run, "--split", "test", "--confirm_final"])
    evaluate_mod.main()
    log = (tmp_path / "runs" / "EXP-T-008" / "test_evaluations.jsonl").read_text().splitlines()
    assert len(log) == 1 and json.loads(log[0])["split"] == "test"


def test_evaluate_uses_settings_stored_in_checkpoint(monkeypatch, cfg_path, tmp_path):
    run_train(monkeypatch, cfg_path, tmp_path, "EXP-T-009", ["--set", "data.height=48"])
    run = str(tmp_path / "runs" / "EXP-T-009")
    monkeypatch.setattr(sys, "argv", ["evaluate", "--run", run, "--split", "val"])
    evaluate_mod.main()
    assert torch.load(tmp_path / "runs" / "EXP-T-009" / "best.pt")["config"]["data"]["height"] == 48
