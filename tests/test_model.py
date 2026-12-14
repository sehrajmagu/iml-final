"""Check the model and the loss.  Run:  python -m pytest"""

import numpy as np
import pytest
import torch
from torch.nn.functional import pad

from src import dataset, train
from src.dataset import RaceDataset, collate_fn
from src.model import GRURanker, ranking_loss

pytestmark = pytest.mark.skipif(
    not dataset.LAPS_PATH.exists(), reason="run python -m src.preprocess first")


@pytest.fixture(scope="module")
def data():
    return RaceDataset("val")


@pytest.fixture(scope="module")
def batch(data):
    return collate_fn([data[2], data[6]])


def build(*flags, preprocess=None):
    train.set_seed(0)
    args = train.parse_args(list(flags))
    return train.make_model(args, preprocess).eval()


@pytest.mark.parametrize("flags", [
    [], ["--residual"], ["--model", "lstm"], ["--hidden", "32"], ["--no_ids"]])
def test_one_score_per_driver(data, batch, flags):
    score = build(*flags, preprocess=data.preprocess)(batch)
    assert score.shape == batch["y"].shape and torch.isfinite(score).all()


def test_ablation_and_short_sequences_run():
    args = train.parse_args(["--features", "no_tyre_pit", "--seq_len", "5"])
    data = train.make_dataset("val", args)
    batch = collate_fn([data[2]])
    assert batch["x_seq"].shape[1:] == (5, 12)
    assert train.make_model(args, data.preprocess)(batch).shape == batch["y"].shape


def test_padding_does_not_change_the_scores(data, batch):
    model = build(preprocess=data.preprocess)
    longer = {**batch, "x_seq": pad(batch["x_seq"], (0, 0, 0, 10), value=99.0)}
    assert torch.allclose(model(batch), model(longer), atol=1e-6)


def test_a_race_is_scored_the_same_alone_and_in_a_batch(data, batch):
    model = build(preprocess=data.preprocess)
    alone = model(collate_fn([data[2]]))
    assert torch.allclose(alone, model(batch)[:len(alone)], atol=1e-6)


def test_residual_model_starts_at_the_current_order(data, batch):
    model = build("--residual", preprocess=data.preprocess)
    assert torch.equal(model(batch), batch["current_rank_norm"])


def test_without_ids_the_scores_do_not_depend_on_them(data, batch):
    other = {**batch, "driver_id": batch["driver_id"].flip(0),
             "team_id": batch["team_id"].flip(0)}
    model = build("--no_ids", preprocess=data.preprocess)
    assert not hasattr(model, "driver_embedding")
    assert torch.equal(model(batch), model(other))
    with_ids = build(preprocess=data.preprocess)
    assert not torch.equal(with_ids(batch), with_ids(other))


def test_beta_has_its_own_learning_rate(data):
    args = train.parse_args(["--beta_lr", "0.01", "--lr", "0.0005"])
    model = train.make_model(args, data.preprocess)
    rest, beta = train.make_optimizer(model, args).param_groups
    assert beta["params"] == [model.raw_beta] and beta["lr"] == 0.01
    assert rest["lr"] == 0.0005
    assert len(rest["params"]) + 1 == len(list(model.parameters()))


def test_cutoffs_per_race():
    data = train.make_dataset("train", train.parse_args(["--cutoffs_per_race", "16"]))
    assert len(data) == len(data.fixed) + 16 * len(data.races)


def test_id_dropout_only_during_training(data):
    model = build(preprocess=data.preprocess)
    ids = torch.full((10000,), 5)
    assert torch.equal(model.drop_ids(ids), ids)
    model.train()
    assert (model.drop_ids(ids) == 0).float().mean().item() == pytest.approx(0.1, abs=0.02)


def test_loss_by_hand():
    """Two races of 2 drivers; the second race is predicted the wrong way round."""
    batch = {"race_index": torch.tensor([0, 0, 1, 1]), "y": torch.tensor([1., 2., 1., 2.])}
    score = torch.tensor([0.0, 1.0, 1.0, 0.0])
    total, mse, winner = ranking_loss(score, batch, torch.tensor(1.0), 0.5)
    assert mse.item() == pytest.approx(0.5)                  # errors 0, 0, 1, 1
    right, wrong = np.log(1 + np.exp(-1)), np.log(1 + np.exp(1))
    assert winner.item() == pytest.approx((right + wrong) / 2, abs=1e-6)
    assert total.item() == pytest.approx(0.5 + 0.5 * winner.item(), abs=1e-6)


def test_beta_is_positive_and_learned(data, batch):
    model = build(preprocess=data.preprocess)
    assert model.beta.item() == pytest.approx(10, abs=1e-3)
    ranking_loss(model(batch), batch, model.beta, 0.5)[0].backward()
    assert all(p.grad is not None for p in model.parameters())


def test_training_is_reproducible():
    def one_epoch():
        args = train.parse_args(["--seed", "3", "--hidden", "32"])
        train.set_seed(args.seed)
        data = train.make_dataset("train", args)
        model = train.make_model(args, data.preprocess)
        loader = torch.utils.data.DataLoader(
            data, batch_size=4, shuffle=True, collate_fn=collate_fn,
            generator=torch.Generator().manual_seed(args.seed))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        return train.train_epoch(model, loader, optimizer, 0.5)
    assert (one_epoch() == one_epoch()).all()
