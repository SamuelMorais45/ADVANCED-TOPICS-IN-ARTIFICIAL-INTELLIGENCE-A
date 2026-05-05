import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_sizes: list[int],
        num_classes: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        if not hidden_sizes:
            raise ValueError("hidden_sizes deve conter ao menos um elemento.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("dropout deve estar no intervalo [0, 1).")

        layers: list[nn.Module] = []
        prev = input_size
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h

        layers.append(nn.Linear(prev, num_classes))

        self.model = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
