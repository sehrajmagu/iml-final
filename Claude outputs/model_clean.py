"""The sequential model: a GRU (or LSTM) that gives every driver one score.

Each driver's laps are read as a separate sequence. The drivers of a race only
meet afterwards: sorting their scores gives the predicted finishing order, and
the lowest score is the predicted winner.

Letters used in the tensor shapes:
    B = drivers in the batch (all races together)
    T = laps of the longest sequence in the batch
    F = numbers per lap
    S = static features per driver (grid position, laps down, retired flag)
    H = hidden size of the GRU
    E = size of a driver or team embedding
"""

import torch
from torch import nn
from torch.nn.functional import softplus
from torch.nn.utils.rnn import pack_padded_sequence

from src import config

# --- Model settings -----------------------------------------------------------
EMBEDDING_SIZE = 4              # small, because driver and team IDs overfit easily
ID_DROPOUT_RATE = 0.1           # share of IDs replaced by 0 (unknown) during training
UNKNOWN_ID = 0                  # ID of drivers and teams that did not race in 2022
NUM_RNN_LAYERS = 2
SCORING_HIDDEN_SIZE = 64        # width of the hidden layer of the scoring network
SCORING_DROPOUT_RATE = 0.2
INITIAL_WINNER_SHARPNESS = 10.0  # starting value of beta in softmax(-beta * score)

RNN_TYPES = {"gru": nn.GRU, "lstm": nn.LSTM}


class GRURanker(nn.Module):
    """Give every driver one score; within a race, lowest score = predicted winner.

    For each driver:
        laps [T, F] --GRU--> summary of the race so far [H]
        + driver and team embeddings [E + E], static features [S], current rank [1]
        --scoring network--> score
    """

    def __init__(self, num_features, num_drivers, num_teams, hidden=64,
                 cell="gru", residual=False, use_ids=True, dropout=0.2):
        super().__init__()
        self.use_ids = use_ids
        self.predict_correction_to_current_order = residual

        # The layers are created in this order on purpose: it decides which random
        # starting weights each layer gets from the seed.

        # 1. Identity: a few learned numbers per driver and per team.
        if use_ids:
            self.driver_embedding = nn.Embedding(num_drivers, EMBEDDING_SIZE)
            self.team_embedding = nn.Embedding(num_teams, EMBEDDING_SIZE)

        # 2. Lap encoder: reads one driver's laps, one lap at a time.
        rnn_type = RNN_TYPES[cell]
        self.rnn = rnn_type(input_size=num_features, hidden_size=hidden,
                            num_layers=NUM_RNN_LAYERS, dropout=dropout,
                            batch_first=True)

        # 3. Scoring network: everything about one driver -> one score.
        num_static_features = len(config.STATIC_FEATURES)
        num_current_rank_features = 1
        scoring_input_size = hidden + num_static_features + num_current_rank_features
        if use_ids:
            scoring_input_size += 2 * EMBEDDING_SIZE
        self.mlp = nn.Sequential(
            nn.Linear(scoring_input_size, SCORING_HIDDEN_SIZE),
            nn.ReLU(),
            nn.Dropout(SCORING_DROPOUT_RATE),
            nn.Linear(SCORING_HIDDEN_SIZE, 1),
        )
        if self.predict_correction_to_current_order:
            self._start_at_current_order()

        # 4. Sharpness of the winner probabilities. beta must stay positive, so the
        #    model learns a free number and beta = softplus(that number).
        raw_initial_value = torch.tensor(INITIAL_WINNER_SHARPNESS).expm1().log()
        self.raw_beta = nn.Parameter(raw_initial_value)

    @property
    def beta(self):
        """Sharpness of softmax(-beta * score); always positive."""
        return softplus(self.raw_beta)

    def _start_at_current_order(self):
        """Make the last layer output 0, so training starts at the current order."""
        last_layer = self.mlp[-1]
        nn.init.zeros_(last_layer.weight)
        nn.init.zeros_(last_layer.bias)

    def _randomly_hide_ids(self, ids):
        """During training, replace some IDs by UNKNOWN_ID.

        This trains the 'unknown' embedding that rookies use in 2023 and 2024,
        and stops the model from relying on the ID alone.
        """
        if not self.training:
            return ids
        hide = torch.rand(ids.shape) < ID_DROPOUT_RATE
        return ids.masked_fill(hide, UNKNOWN_ID)

    def summarise_laps(self, lap_features, num_laps, show):
        """Read every driver's laps and return the top layer's last state, [B, H].

        lap_features: [B, T, F], zero-padded after each driver's last lap
        num_laps:     [B], the number of real laps per driver
        """
        # Packing tells the GRU each driver's real length, so it never reads the
        # padding and stops at the driver's own last lap.
        packed_laps = pack_padded_sequence(lap_features, num_laps.cpu(),
                                           batch_first=True, enforce_sorted=False)
        show("packed laps", packed_laps.data, "[sum of lengths, F] only the real laps")

        _, last_state = self.rnn(packed_laps)
        if isinstance(last_state, tuple):  # an LSTM returns (hidden state, cell state)
            last_state = last_state[0]
        show("last state", last_state, "[layers, B, H] after each driver's last lap")

        top_layer_last_state = last_state[-1]
        show("race summary", top_layer_last_state, "[B, H] top layer only")
        return top_layer_last_state

    def embed_identity(self, driver_ids, team_ids, show):
        """Return the learned driver and team numbers, joined: [B, E + E]."""
        driver_vectors = self.driver_embedding(self._randomly_hide_ids(driver_ids))
        team_vectors = self.team_embedding(self._randomly_hide_ids(team_ids))
        show("driver embedding", driver_vectors, "[B, E] learned numbers per driver")
        show("team embedding", team_vectors, "[B, E] learned numbers per team")
        return torch.cat([driver_vectors, team_vectors], dim=1)

    def forward(self, batch, debug=False):
        """Return one score per driver, [B]. Lowest score = predicted winner."""
        def show(name, tensor, meaning):
            if debug:
                print(f"  {name:<18}{str(list(tensor.shape)):<14}{meaning}")

        lap_features, num_laps = batch["x_seq"], batch["lengths"]
        static_features = batch["static"]
        current_rank = batch["current_rank_norm"]
        show("lap features", lap_features, "[B, T, F] laps of every driver, zero-padded")
        show("number of laps", num_laps, "[B] real laps per driver")
        show("static features", static_features, "[B, S] grid, laps down, retired")
        show("current rank", current_rank, "[B] current order, 0 = first, 1 = last")

        race_summary = self.summarise_laps(lap_features, num_laps, show)
        driver_parts = [race_summary]
        if self.use_ids:
            driver_parts.append(
                self.embed_identity(batch["driver_id"], batch["team_id"], show))
        driver_parts += [static_features, current_rank[:, None]]

        everything_about_driver = torch.cat(driver_parts, dim=1)
        show("joined", everything_about_driver, "[B, H + (E + E) + S + 1]")

        score = self.mlp(everything_about_driver).squeeze(1)
        if self.predict_correction_to_current_order:
            score = current_rank + score  # the network only learns the correction
        show("score", score, "[B] one number per driver, lowest = predicted winner")
        return score


# --- Loss ---------------------------------------------------------------------

def position_loss(score, final_position, race_index):
    """Mean squared error between the score and the scaled final position.

    The final position is scaled to 0 (winner) .. 1 (last), so that races with
    18 and 20 starters are on the same scale.
    """
    drivers_in_own_race = torch.bincount(race_index)[race_index]           # [B]
    scaled_final_position = (final_position - 1) / (drivers_in_own_race - 1)  # [B]
    return ((score - scaled_final_position) ** 2).mean()


def winner_loss(score, final_position, race_index, beta):
    """Mean over races of -log P(real winner), with P = softmax(-beta * score)."""
    loss_per_race = []
    for race in race_index.unique():
        in_race = race_index == race
        log_win_probability = torch.log_softmax(-beta * score[in_race], dim=0)
        real_winner = final_position[in_race] == 1
        loss_per_race.append(-log_win_probability[real_winner].squeeze())
    return torch.stack(loss_per_race).mean()


def ranking_loss(score, batch, beta, lambda_win):
    """Return (total, position loss, winner loss) for a batch of races.

    total = position loss + lambda_win * winner loss
    """
    final_position, race_index = batch["y"], batch["race_index"]
    position = position_loss(score, final_position, race_index)
    winner = winner_loss(score, final_position, race_index, beta)
    return position + lambda_win * winner, position, winner
