"""Train one model on 2022 and choose its best epoch on 2023.

Run:  python -m src.train --residual
      python -m src.train --debug        (tensor shapes of one batch, no training)

Writes to results/runs/<run_name>/:
    best.pt          weights of the best epoch (not in git)
    config.json      all settings, best epoch and best validation MAE
    history.csv      losses and validation MAE of every epoch
    curves.png       plot of history.csv
    val_metrics.csv  all metrics per stage on 2023, for the best epoch
"""

import argparse
import json
import random

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src import config
from src.dataset import RaceDataset, collate_fn
from src.metrics import evaluate, ranks_from_scores, softmax, summarise
from src.model import GRURanker, ranking_loss

RUNS_DIR = config.RESULTS_DIR / "runs"
RACES_PER_BATCH = 4
MAX_EPOCHS = 80
PATIENCE = 10        # stop after this many epochs without a better val MAE
GRAD_CLIP = 1.0
DEFAULTS = {"cutoffs_per_race": config.RANDOM_CUTOFFS_PER_RACE, "weight_decay": 1e-4,
            "dropout": 0.2, "lr": 1e-3, "beta_lr": None}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)  # same rounding on every machine; also fast enough


def make_dataset(split, args):
    return RaceDataset(split, seq_len=None if args.seq_len == "all" else int(args.seq_len),
                       use_tyre_pit=args.features == "full", seed=args.seed,
                       cutoffs_per_race=args.cutoffs_per_race)


def make_model(args, preprocess):
    return GRURanker(
        num_features=len(preprocess.feature_names(args.features == "full")),
        num_drivers=preprocess.num_drivers, num_teams=preprocess.num_teams,
        hidden=args.hidden, cell=args.model, residual=args.residual,
        use_ids=not args.no_ids, dropout=args.dropout)


def make_optimizer(model, args):
    """AdamW, optionally with a separate, faster learning rate for beta."""
    groups = [{"params": [p for p in model.parameters() if p is not model.raw_beta]},
              {"params": [model.raw_beta]}]
    if args.beta_lr is not None:  # no weight decay: it would pull beta down
        groups[1].update(lr=args.beta_lr, weight_decay=0.0)
    return torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)


def run_name(args):
    parts = [args.model, f"h{args.hidden}", "res" if args.residual else "nores",
             f"lw{args.lambda_win:g}", args.features, f"len-{args.seq_len}"]
    # The later options appear only if they differ from their default.
    if args.no_ids:
        parts.append("noids")
    for flag, short in (("cutoffs_per_race", "c"), ("weight_decay", "wd"),
                        ("dropout", "do"), ("lr", "lr"), ("beta_lr", "blr")):
        if getattr(args, flag) != DEFAULTS[flag]:
            parts.append(f"{short}{getattr(args, flag):g}")
    return "_".join([*parts, f"s{args.seed}"])


def train_epoch(model, loader, optimizer, lambda_win):
    """Go through all training items once. Return the mean losses."""
    model.train()  # dropout and ID dropout on
    totals = []
    for batch in loader:
        score = model(batch)
        loss, mse, winner = ranking_loss(score, batch, model.beta, lambda_win)
        optimizer.zero_grad()
        # Training step: compute the gradient of the loss for every weight, clip
        # their total size to GRAD_CLIP against exploding gradients, then let AdamW
        # update the weights.
        loss.backward()  # gradients flow back through the MLP and all laps
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        # Keep this batch's losses as plain numbers. Their mean over the epoch is
        # only recorded (history, curves); it does not affect training.
        totals.append([loss.item(), mse.item(), winner.item()])
    return np.mean(totals, axis=0)


@torch.no_grad()
def predict_all(model, dataset, lambda_win):
    """Return the scores of every fixed-stage item, and the mean losses."""
    model.eval()  # dropout off
    scores, losses = [], []
    for k in range(len(dataset.fixed)):
        batch = collate_fn([dataset[k]])  # one race
        score = model(batch)
        losses.append([x.item() for x in ranking_loss(score, batch, model.beta, lambda_win)])
        scores.append(score.numpy())
    return scores, np.mean(losses, axis=0)


def score_model(model, dataset, lambda_win):
    """Return the metrics table per stage and the mean losses."""
    scores, losses = predict_all(model, dataset, lambda_win)
    beta = model.beta.item()

    def predict(_, index):
        return ranks_from_scores(scores[index]), softmax(-beta * scores[index])

    return summarise(evaluate(predict, dataset)), losses


def plot_curves(history, best_epoch, path):
    """Plot the losses and the validation MAE per epoch."""
    blue, orange, ink, muted = "#257de0", "#f47230", "#191919", "#666666"
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    left.plot(history["epoch"], history["train_loss"], color=blue, lw=2, label="train (2022)")
    left.plot(history["epoch"], history["val_loss"], color=orange, lw=2,
              label="validation (2023)")
    left.set_title("Loss", loc="left", color=ink)
    left.legend(frameon=False, labelcolor=ink)
    right.plot(history["epoch"], history["val_mae"], color=orange, lw=2)
    best = history.loc[history["epoch"] == best_epoch, "val_mae"].item()
    right.plot(best_epoch, best, "o", color=orange, ms=9, mec="white", mew=2)
    right.annotate(f"best: {best:.2f} (epoch {best_epoch})", (best_epoch, best),
                   xytext=(0, -18), textcoords="offset points", color=ink,
                   ha="left" if best_epoch < history["epoch"].max() / 2 else "right")
    low, high = right.get_ylim()
    right.set_ylim(low - 0.12 * (high - low), high)  # room for the label
    right.set_title("Validation MAE in places, mean of the four stages",
                    loc="left", color=ink)
    for ax in (left, right):
        ax.set_xlabel("epoch", color=muted)
        ax.tick_params(colors=muted, length=0)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.xaxis.get_major_locator().set_params(integer=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train(args):
    """Train one model with early stopping. Return its validation metrics."""
    set_seed(args.seed)
    train_data, val_data = make_dataset("train", args), make_dataset("val", args)
    model = make_model(args, train_data.preprocess)
    optimizer = make_optimizer(model, args)
    shuffle = torch.Generator().manual_seed(args.seed)
    folder = RUNS_DIR / run_name(args)
    folder.mkdir(parents=True, exist_ok=True)

    # Nothing has been trained yet: no best MAE so far (infinity), no best epoch.
    history, best_mae, best_epoch = [], np.inf, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        train_data.set_epoch(epoch)  # new random cutoffs

        loader = DataLoader(train_data, batch_size=RACES_PER_BATCH, shuffle=True,
                            collate_fn=collate_fn, generator=shuffle)

        train_loss, train_mse, train_win = train_epoch(
            model, loader, optimizer, args.lambda_win)

        table, (val_loss, val_mse, val_win) = score_model(model, val_data, args.lambda_win)

        val_mae = table["mae"].mean()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "train_mse": train_mse, "val_mse": val_mse,
                        "train_win": train_win, "val_win": val_win,
                        "val_mae": val_mae, "beta": model.beta.item()})
        print(f"epoch {epoch:>2}  train loss {train_loss:.3f}  val loss {val_loss:.3f}  "
              f"val MAE {val_mae:.3f}  beta {model.beta.item():.2f}", flush=True)
        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            torch.save(model.state_dict(), folder / "best.pt")
        elif epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(torch.load(folder / "best.pt"))  # back to the best epoch
    table, _ = score_model(model, val_data, args.lambda_win)
    history = pd.DataFrame(history)
    history.round(5).to_csv(folder / "history.csv", index=False)
    plot_curves(history, best_epoch, folder / "curves.png")
    table.round(4).to_csv(folder / "val_metrics.csv")
    settings = {k: v for k, v in vars(args).items() if k != "debug"}
    (folder / "config.json").write_text(json.dumps({
        **settings, "parameters": sum(p.numel() for p in model.parameters()),
        "epochs_run": len(history), "best_epoch": best_epoch,
        "best_val_mae": round(best_mae, 4), "beta": round(model.beta.item(), 3)}, indent=2))
    print(f"\n{folder.name}: best epoch {best_epoch}\n{table.round(3).to_string()}")
    return table


def show_shapes(args):
    """Print the tensor shapes of one forward pass on one training batch."""
    set_seed(args.seed)
    data = make_dataset("train", args)
    model = make_model(args, data.preprocess)
    batch = collate_fn([data[k] for k in range(RACES_PER_BATCH)])
    print(f"One batch of {RACES_PER_BATCH} items, model {run_name(args)}:")
    score = model(batch, debug=True)
    loss, mse, winner = ranking_loss(score, batch, model.beta, args.lambda_win)
    print(f"  loss {loss.item():.3f} = mse {mse.item():.3f} + "
          f"{args.lambda_win:g} x winner {winner.item():.3f}")
    print(f"  {sum(p.numel() for p in model.parameters())} trainable parameters")


def parse_args(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", choices=["full", "no_tyre_pit"], default="full")
    parser.add_argument("--seq_len", choices=["all", "10", "5"], default="all")
    parser.add_argument("--model", choices=["gru", "lstm"], default="gru")
    parser.add_argument("--residual", action="store_true",
                        help="score = current rank + learned correction")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lambda_win", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--no_ids", action="store_true",
                        help="leave out the driver and team embeddings")
    parser.add_argument("--cutoffs_per_race", type=int,
                        help="random training cutoffs per race and epoch")
    parser.add_argument("--weight_decay", type=float)
    parser.add_argument("--dropout", type=float, help="between the two GRU layers")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--beta_lr", type=float,
                        help="separate learning rate for beta (default: same as --lr)")
    parser.set_defaults(**DEFAULTS)
    parser.add_argument("--debug", action="store_true",
                        help="print the tensor shapes of one forward pass and stop")
    return parser.parse_args(arguments)


if __name__ == "__main__":
    arguments = parse_args()
    show_shapes(arguments) if arguments.debug else train(arguments)
