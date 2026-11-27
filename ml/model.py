"""Multi-task network for risk heads and condition labels.

The shared trunk uses LayerNorm rather than BatchNorm so a batch of one
visit is valid. Dropout stays at ``MC_DROPOUT_RATE`` and can be left active
at inference for Monte Carlo uncertainty. Temperatures are registered
buffers: task training does not update them, and post-hoc calibration writes
the fitted values back before the checkpoint is saved.
"""

import math

import torch
from torch import nn

from core.config import MC_DROPOUT_RATE, MULTI_LABEL_CONDITIONS, RISK_HEADS

_BACKBONE_WIDTHS = (128, 64)
_DEFAULT_INPUT_DIM = 122
_TEMPERATURE_FLOOR = 1e-3
_HEAD_PRIOR = 0.2


# --- Shared backbone and task heads ------------------------------------------


class MultiTaskHealthNet(nn.Module):
    """Shared backbone with four risk logits and one multi-label condition head.

    Parameters
    ----------
    input_dim:
        Width of the preprocessor matrix. The deployed feature contract is 122.
    """

    def __init__(self, input_dim: int = _DEFAULT_INPUT_DIM) -> None:
        super().__init__()
        if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim < 1:
            raise ValueError("input_dim must be a positive int")
        self.input_dim = input_dim
        hidden_in = input_dim
        blocks: list[nn.Module] = []
        # LayerNorm, not BatchNorm: a single live visit has no batch statistics.
        for hidden_out in _BACKBONE_WIDTHS:
            blocks.extend(
                (
                    nn.Linear(hidden_in, hidden_out),
                    nn.LayerNorm(hidden_out),
                    nn.ReLU(),
                    nn.Dropout(p=MC_DROPOUT_RATE),
                )
            )
            hidden_in = hidden_out
        self.backbone = nn.Sequential(*blocks)
        self.risk_heads = nn.ModuleDict(
            {name: nn.Linear(hidden_in, 1) for name in RISK_HEADS}
        )
        self.condition_head = nn.Linear(hidden_in, len(MULTI_LABEL_CONDITIONS))
        self.register_buffer(
            "head_temperatures",
            torch.ones(len(RISK_HEADS), dtype=torch.float32),
        )
        self.register_buffer(
            "condition_temperature",
            torch.ones((), dtype=torch.float32),
        )
        self._init_output_bias()

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw risk logits ``(batch, 4)`` and condition logits ``(batch, 8)``.

        Logits are not divided by temperature. ``BCEWithLogitsLoss`` trains
        against these values while the temperature buffers stay at their
        registered setting.
        """
        shared = self.backbone(features)
        risk_logits = torch.cat(
            [self.risk_heads[name](shared) for name in RISK_HEADS],
            dim=1,
        )
        condition_logits = self.condition_head(shared)
        return risk_logits, condition_logits

    def calibrated_probabilities(
        self,
        risk_logits: torch.Tensor,
        condition_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply ``sigmoid(logits / temperature)`` with the registered buffers."""
        risk = torch.sigmoid(risk_logits / self._safe_temperature(self.head_temperatures))
        condition = torch.sigmoid(
            condition_logits / self._safe_temperature(self.condition_temperature)
        )
        return risk, condition

    def predict_proba(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward the features and return calibrated head and condition probabilities."""
        risk_logits, condition_logits = self.forward(features)
        return self.calibrated_probabilities(risk_logits, condition_logits)

    # --- Monte Carlo dropout ----------------------------------------------------

    def enable_mc_dropout(self) -> None:
        """Evaluate every layer except dropout.

        LayerNorm, linear heads, and the module itself stay in eval mode.
        Each ``Dropout`` layer is switched to train mode so repeated forwards
        sample different masks.
        """
        self.eval()
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.train()

    # --- Temperature calibration ------------------------------------------------

    def set_temperatures(
        self,
        head_temperatures: torch.Tensor,
        condition_temperature: torch.Tensor,
    ) -> None:
        """Copy calibrated temperatures into the registered buffers."""
        if tuple(head_temperatures.shape) != tuple(self.head_temperatures.shape):
            raise ValueError(
                "head_temperatures must have shape "
                f"{tuple(self.head_temperatures.shape)}"
            )
        self.head_temperatures.copy_(
            head_temperatures.detach().to(
                device=self.head_temperatures.device,
                dtype=self.head_temperatures.dtype,
            )
        )
        self.condition_temperature.copy_(
            condition_temperature.detach().reshape(()).to(
                device=self.condition_temperature.device,
                dtype=self.condition_temperature.dtype,
            )
        )

    def _init_output_bias(self) -> None:
        """Start near a 0.2 positive rate so rare labels are not saturated at 0.5."""
        prior_logit = math.log(_HEAD_PRIOR / (1.0 - _HEAD_PRIOR))
        for head in self.risk_heads.values():
            nn.init.constant_(head.bias, prior_logit)
        nn.init.constant_(self.condition_head.bias, prior_logit)

    @staticmethod
    def _safe_temperature(temperature: torch.Tensor) -> torch.Tensor:
        """Keep division by temperature finite."""
        return temperature.clamp_min(_TEMPERATURE_FLOOR)


__all__ = ["MultiTaskHealthNet"]
