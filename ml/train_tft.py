"""Entraîne un TFT (Transformer) simplifié, pour le comparer aux autres modèles."""
import torch
from torch import nn

from ml.train_lstm import PARAMS, SERIES, run_experiment

SIZE = PARAMS["hidden_size"]
HEADS = 4  # l'attention regarde la série de 4 façons différentes


class GatedBlock(nn.Module):
    """Petit bloc de calcul avec une « porte » : il peut laisser passer ou couper l'info."""

    def __init__(self):
        super().__init__()
        self.compute = nn.Sequential(nn.Linear(SIZE, SIZE), nn.ELU(), nn.Linear(SIZE, 2 * SIZE))
        self.norm = nn.LayerNorm(SIZE)

    def forward(self, x):
        return self.norm(x + nn.functional.glu(self.compute(x), dim=-1))


class KpTFT(nn.Module):
    """Choisit les variables, lit la série, puis regarde les moments importants."""

    def __init__(self):
        super().__init__()
        # 1. Donne un poids à chaque variable, à chaque instant
        self.variable_weights = nn.Sequential(nn.Linear(len(SERIES), len(SERIES)), nn.Softmax(dim=-1))
        self.embed = nn.Parameter(torch.randn(len(SERIES), SIZE) * 0.1)
        self.embed_bias = nn.Parameter(torch.zeros(len(SERIES), SIZE))
        # 2. Lit la série dans l'ordre
        self.lstm = nn.LSTM(SIZE, SIZE, batch_first=True)
        self.after_lstm = GatedBlock()
        # 3. Attention : quels moments du passé comptent le plus ?
        self.attention = nn.MultiheadAttention(SIZE, HEADS, batch_first=True)
        self.norm = nn.LayerNorm(SIZE)
        self.after_attention = GatedBlock()
        self.output = nn.Linear(SIZE, 1)

    def forward(self, x):
        weights = self.variable_weights(x).unsqueeze(-1)
        variables = x.unsqueeze(-1) * self.embed + self.embed_bias
        x = (weights * variables).sum(dim=2)

        memory, _ = self.lstm(x)
        memory = self.after_lstm(memory)

        now = memory[:, -1:]  # l'instant présent « interroge » tout le passé
        focus, _ = self.attention(now, memory, memory, need_weights=False)
        return self.output(self.after_attention(self.norm(now + focus))).flatten()


if __name__ == "__main__":
    run_experiment("tft", KpTFT)