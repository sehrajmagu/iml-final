"""The sequential model: a GRU (or LSTM) that gives every driver one score.

Each driver is read as a separate sequence of laps. The drivers of a race meet
only afterwards: sorting their scores gives the predicted order (lowest = first).

Letters in the shapes:
B = drivers in the batch (all races together)
T = laps of the longest sequence in the batch
F = numbers per lap (24)
S = static features (grid position, laps down, retired flag)
H = hidden size of the GRU (64)
E = size of a driver or team embedding (4)
"""

import torch
from torch import nn
from torch.nn.functional import softplus
from torch.nn.utils.rnn import pack_padded_sequence

from src import config

EMBEDDING_DIM = 4    # small: the boosted trees overfit on driver and team IDs
ID_DROPOUT = 0.1     # share of IDs replaced by 0 (unknown) during training
MLP_SIZE = 64        # width of the hidden layer of the scoring network
NUM_LAYERS = 2       # stacked GRU layers
MLP_DROPOUT = 0.2    # dropout in the scoring network (training only)
INITIAL_BETA = 10.0  # starting sharpness of the winner probabilities


class GRURanker(nn.Module):
    def __init__(self, num_features, num_drivers, num_teams, hidden=64,
                 cell="gru", residual=False, use_ids=True, dropout=0.2):
        super().__init__()
        self.residual, self.use_ids = residual, use_ids

        if use_ids:
            self.driver_embedding = nn.Embedding(num_drivers, EMBEDDING_DIM)
            self.team_embedding = nn.Embedding(num_teams, EMBEDDING_DIM)
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]

        self.rnn = rnn(num_features, hidden, num_layers=NUM_LAYERS,
                       dropout=dropout, batch_first=True)

        # +1 for current_rank_norm
        mlp_input = hidden + len(config.STATIC_FEATURES) + 1
        if use_ids:
            mlp_input += 2 * EMBEDDING_DIM
        self.mlp = nn.Sequential(nn.Linear(mlp_input, MLP_SIZE), nn.ReLU(),
                                 nn.Dropout(MLP_DROPOUT), nn.Linear(MLP_SIZE, 1))
        if residual:
            # Start with a correction of exactly 0, i.e. at the current order.
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

        # beta must stay positive, so learn a free number and apply softplus.
        self.raw_beta = nn.Parameter(torch.tensor(INITIAL_BETA).expm1().log())

    # beta is the sharpness of the winner probabilities (1 / temperature).
    # It is learned as a free number, and softplus keeps it positive.
    @property
    def beta(self):
        return softplus(self.raw_beta)

    # Randomly hide 10% of IDs during training: this trains the unknown-driver
    # embedding (rookies in 2023-24) and stops the model relying on identity alone.
    def drop_ids(self, ids):
        """During training, replace some IDs by 0 so that embedding 0 is learned.

        Drivers who did not race in 2022 get ID 0 in 2023 and 2024.
        """
        if not self.training:
            return ids
        return ids.masked_fill(torch.rand(ids.shape) < ID_DROPOUT, 0)

    def forward(self, batch, debug=False):
        # Prints a tensor's name, shape and meaning, only when debug=True.
        # It computes nothing and changes nothing.
        def show(name, tensor, comment):
            if debug:
                print(f"  {name:<18}{str(list(tensor.shape)):<14}{comment}")

        x_seq, lengths = batch["x_seq"], batch["lengths"]
        show("x_seq", x_seq, "[B, T, F] laps of every driver, zero-padded")
        show("lengths", lengths, "[B] number of real laps per driver")

        # Packing removes the padding, so the GRU stops at each driver's last lap.
        packed = pack_padded_sequence(x_seq, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        show("packed.data", packed.data, "[sum of lengths, F] only the real laps")

        # One call runs the 2-layer GRU over every driver's laps, each driver as a
        # separate sequence. The gates (reset, update, candidate) are computed
        # inside nn.GRU.
        _, state = self.rnn(packed)

        # Only for the --model lstm option (not used in the results, but tested in
        # tests/test_model.py): an LSTM returns (hidden state, cell state), so keep
        # the hidden state. With the GRU this does nothing.
        if isinstance(state, tuple):
            state = state[0]

        show("final state", state, "[layers, B, H] state after each driver's last lap")
        hidden = state[-1]
        show("hidden", hidden, "[B, H] top layer only: summary of the race so far")

        # Collect everything about each driver for the scoring network: the top
        # layer's last state, the embeddings (if used), static features, current rank.
        parts = [hidden]
        # During training, drop_ids hides about 10% of the IDs (see drop_ids).
        if self.use_ids:
            driver = self.driver_embedding(self.drop_ids(batch["driver_id"]))
            team = self.team_embedding(self.drop_ids(batch["team_id"]))
            show("driver embedding", driver, "[B, E] learned numbers for the driver ID")
            show("team embedding", team, "[B, E] learned numbers for the team ID")
            parts += [driver, team]

        show("static", batch["static"], "[B, S] grid position, laps down, retired")
        rank = batch["current_rank_norm"]
        show("current_rank_norm", rank, "[B] current order, 0 = first, 1 = last")

        # Join side by side into the scoring network's input ([B, 76] for the
        # frozen model), then turn it into one score per driver.
        joined = torch.cat([*parts, batch["static"], rank[:, None]], dim=1)
        show("joined", joined, "[B, H + (E + E) + S + 1] everything about one driver")
        score = self.mlp(joined).squeeze(1)

        if self.residual:  # the network only learns a correction
            score = rank + score
        show("score", score, "[B] one number per driver, lowest = predicted winner")
        return score


def ranking_loss(score, batch, beta, lambda_win):
    """Return (total, mse, winner cross-entropy) for a batch of races.

    mse:    score against the final position scaled to 0 (first) .. 1 (last)
    winner: -log softmax(-beta * score) of the real winner, within each race
    total:  mse + lambda_win * winner
    """
    race, y = batch["race_index"], batch["y"]
    drivers_in_race = torch.bincount(race)[race]        # [B]
    target = (y - 1) / (drivers_in_race - 1)            # [B]
    mse = ((score - target) ** 2).mean()

    per_race = []
    for r in race.unique():
        in_race = race == r
        log_prob = torch.log_softmax(-beta * score[in_race], dim=0)  # [drivers]
        per_race.append(-log_prob[y[in_race] == 1].squeeze())
    winner = torch.stack(per_race).mean()
    return mse + lambda_win * winner, mse, winner
