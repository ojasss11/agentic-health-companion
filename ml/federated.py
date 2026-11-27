"""One simulated FedAvg round that never writes the live checkpoint.

Each client clones the saved task-head weights, adapts them for two steps
on a synthetic cohort that exists only in that client, and contributes a
weight delta. The round averages those deltas and reports the average
local loss. Raw visits are not read, and the averaged delta is not saved.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn

from core.config import MODEL_WEIGHTS_PATH, RANDOM_SEED
from ml.model import MultiTaskHealthNet

_COHORT_SIZE = 16
_LOCAL_STEPS = 2
_LOCAL_LR = 1e-3
_GRAD_CLIP = 1.0
_HEAD_PREFIXES = ("risk_heads.", "condition_head.")


def simulate_federated_round(num_clients: int = 3) -> dict:
    """Run one privacy-preserving FedAvg round on synthetic client cohorts.

    ``num_clients`` clones of the saved head weights each take two local
    adaptation steps. Only the averaged head-weight delta is retained, and
    the checkpoint file is left byte-for-byte unchanged.
    """
    _require_client_count(num_clients)
    if not MODEL_WEIGHTS_PATH.is_file():
        raise RuntimeError("federated round needs the saved checkpoint")
    digest_before = _file_digest(MODEL_WEIGHTS_PATH)
    try:
        result = _run_round(num_clients)
    finally:
        if _file_digest(MODEL_WEIGHTS_PATH) != digest_before:
            raise RuntimeError("federated round overwrote the live checkpoint")
    return result


def _require_client_count(num_clients: int) -> None:
    """Reject bools and non-positive counts. ``bool`` is an ``int`` subclass."""
    if isinstance(num_clients, bool) or not isinstance(num_clients, int) or num_clients < 1:
        raise ValueError("num_clients must be a positive int")


def _run_round(num_clients: int) -> dict[str, object]:
    """Clone heads, adapt each client, and average the head deltas in memory."""
    checkpoint = _read_checkpoint(MODEL_WEIGHTS_PATH)
    input_dim = int(checkpoint["input_dim"])
    global_model = MultiTaskHealthNet(input_dim=input_dim)
    global_model.load_state_dict(checkpoint["state_dict"])
    global_model.eval()
    global_heads = _head_state(global_model)
    losses: list[float] = []
    deltas: list[dict[str, torch.Tensor]] = []
    # Fork so the client generators do not move the inference dropout seed.
    with torch.random.fork_rng():
        for client_index in range(num_clients):
            local = MultiTaskHealthNet(input_dim=input_dim)
            local.load_state_dict(global_model.state_dict())
            features, risk_targets, condition_targets = _synthetic_cohort(
                input_dim,
                client_index,
                n_risk=len(local.risk_heads),
                n_condition=int(local.condition_head.out_features),
            )
            losses.append(_adapt_heads(local, features, risk_targets, condition_targets))
            local_heads = _head_state(local)
            deltas.append(
                {
                    name: local_heads[name] - global_heads[name]
                    for name in global_heads
                }
            )
    averaged = {
        name: torch.stack([delta[name] for delta in deltas]).mean(dim=0)
        for name in global_heads
    }
    flat = torch.cat([value.reshape(-1) for value in averaged.values()])
    if not torch.isfinite(flat).all():
        raise RuntimeError("federated round produced a non-finite weight delta")
    return {
        "clients_participated": num_clients,
        "avg_local_loss": float(sum(losses) / len(losses)),
        "weight_delta_norm": float(torch.linalg.vector_norm(flat).item()),
        "privacy_preserved": True,
    }


def _read_checkpoint(path: Path) -> dict[str, object]:
    """Load the checkpoint for cloning. The caller does not write it back."""
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict) or "state_dict" not in loaded or "input_dim" not in loaded:
        raise RuntimeError("saved checkpoint is missing model weights")
    input_dim = loaded["input_dim"]
    if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim < 1:
        raise RuntimeError("saved checkpoint input_dim must be a positive int")
    return loaded


def _synthetic_cohort(
    input_dim: int,
    client_index: int,
    *,
    n_risk: int,
    n_condition: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw one client's features and soft targets. Nothing here is stored."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(RANDOM_SEED + 17 * (client_index + 1))
    features = torch.randn(_COHORT_SIZE, input_dim, generator=generator)
    features[:, client_index % input_dim] = features[:, client_index % input_dim] + 1.0
    risk = torch.full((_COHORT_SIZE, n_risk), 0.2)
    condition = torch.full((_COHORT_SIZE, n_condition), 0.15)
    risk[:, client_index % n_risk] = 0.85
    condition[:, client_index % n_condition] = 0.75
    return features, risk, condition


def _adapt_heads(
    model: MultiTaskHealthNet,
    features: torch.Tensor,
    risk_targets: torch.Tensor,
    condition_targets: torch.Tensor,
) -> float:
    """Take two Adam steps on the task heads and return the local loss.

    The backbone and temperature buffers stay frozen. Dropout stays off so
    the two steps are a deterministic adaptation of the cloned heads.
    """
    for parameter in model.backbone.parameters():
        parameter.requires_grad_(False)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("federated client found no trainable head parameters")
    optimizer = torch.optim.Adam(trainable, lr=_LOCAL_LR)
    criterion = nn.BCEWithLogitsLoss()
    original_temperatures = (
        model.head_temperatures.detach().clone(),
        model.condition_temperature.detach().clone(),
    )
    model.eval()
    for _step in range(_LOCAL_STEPS):
        optimizer.zero_grad(set_to_none=True)
        risk_logits, condition_logits = model(features)
        loss = criterion(risk_logits, risk_targets) + criterion(
            condition_logits,
            condition_targets,
        )
        if not torch.isfinite(loss):
            raise RuntimeError("federated client produced a non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, _GRAD_CLIP)
        optimizer.step()
    if not torch.equal(model.head_temperatures, original_temperatures[0]):
        raise RuntimeError("federated client changed head temperatures")
    if not torch.equal(model.condition_temperature, original_temperatures[1]):
        raise RuntimeError("federated client changed the condition temperature")
    with torch.no_grad():
        risk_logits, condition_logits = model(features)
        final = criterion(risk_logits, risk_targets) + criterion(
            condition_logits,
            condition_targets,
        )
    if not torch.isfinite(final):
        raise RuntimeError("federated client produced a non-finite loss")
    return float(final.item())


def _head_state(model: MultiTaskHealthNet) -> dict[str, torch.Tensor]:
    """Copy risk-head and condition-head parameters, including bias."""
    state = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if name.startswith(_HEAD_PREFIXES)
    }
    if not state:
        raise RuntimeError("model has no task-head parameters")
    return state


def _file_digest(path: Path) -> bytes:
    """Hash the checkpoint so a round can prove it did not replace the file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.digest()


__all__ = ["simulate_federated_round"]
