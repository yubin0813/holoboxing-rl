import torch
from torch import nn

SELF_DIM = 108
TASK_DIM = 123
CLOCK_DIM = 2
TASK_INPUT_DIM = TASK_DIM + CLOCK_DIM


def unpack_actor_observations(observations):
    """Split one packed snapshot without changing its normalization."""
    if observations.shape[-1] != 1097:
        raise ValueError("Actor input must be 1097")
    history = observations[..., :1080]
    current = history[..., -108:]
    task = torch.cat((current, observations[..., 1080:1095]), dim=-1)
    return current, task, history


LEGACY_ACTOR_INPUT_WIDTHS = {
    "task_policy.0.weight": (TASK_DIM, TASK_INPUT_DIM),
    # Frozen-sphere latent encoder: history1080 + opponent15 + clock2.
    "latent_policy.0.weight": (1095, 1097),
}


def pad_legacy_actor_state(state):
    """Zero-pad legacy actor encoders for the new clock input columns."""
    result = None
    for key, (old_width, new_width) in LEGACY_ACTOR_INPUT_WIDTHS.items():
        if key not in state:
            continue
        weight = state[key]
        if weight.ndim != 2:
            raise ValueError(f"Unexpected actor encoder weight layout: {key}")
        if weight.shape[1] == new_width:
            continue
        if weight.shape[1] != old_width:
            raise ValueError(f"Unexpected actor encoder input width: {key}")
        padded = weight.new_zeros(weight.shape[0], new_width)
        padded[:, :old_width] = weight
        if result is None:
            result = dict(state)
        result[key] = padded
    return state if result is None else result


def validate_statistics(state):
    """Reject finite but impossible statistics before changing a live policy."""
    for name, value in state.items():
        if name.endswith(("_variance", "_var", "_std", "count")) and (value < 0).any():
            raise ValueError(f"Invalid saved normalization statistic: {name}")
        if name.endswith("until") and (value <= 0).any():
            raise ValueError(f"Invalid saved normalization cap: {name}")


class ActorNormalizer(nn.Module):
    """Update current measurements once; store the returned snapshot in PPO."""

    def __init__(self, until=100_000_000):
        super().__init__()
        self.actor_dim = 1097
        self.task_dim = TASK_DIM
        if type(until) is not int or until <= 0:
            raise ValueError("Expected a positive observation count cap")
        self.register_buffer("until", torch.tensor(until, dtype=torch.long))
        for name, width in (("self", SELF_DIM), ("task", self.task_dim)):
            self.register_buffer(
                name + "_mean", torch.zeros(width, dtype=torch.float64)
            )
            self.register_buffer(
                name + "_variance", torch.zeros(width, dtype=torch.float64)
            )
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def update(self, current, task):
        self._check(current, task)
        if self.count >= self.until:
            return
        size = current.shape[0]
        if size == 0:
            raise ValueError("Cannot update statistics from an empty batch")
        total = self.count + size
        for name, value in (("self", current), ("task", task)):
            value = value.double()
            mean = getattr(self, name + "_mean")
            variance = getattr(self, name + "_variance")
            delta = value.mean(0) - mean
            ratio = size / total.double()
            variance.mul_(1 - ratio).add_(value.var(0, unbiased=False) * ratio)
            variance.add_(delta.square() * ratio * (1 - ratio))
            mean.add_(delta * ratio)
        self.count.copy_(total)

    def _check(self, current, task):
        if (
            current.ndim != 2
            or current.shape[1] != SELF_DIM
            or task.shape != (current.shape[0], self.task_dim)
            or not torch.isfinite(current).all()
            or not torch.isfinite(task).all()
        ):
            raise ValueError("Expected finite, aligned current self/task measurements")

    def forward(self, batch):
        current, task, history = batch["self"], batch["task"], batch["history"]
        self._check(current, task)
        if history.shape not in (
            (len(current), 1080),
            (len(current), 10, SELF_DIM),
        ):
            raise ValueError("Expected the true ten-frame self history")
        if not torch.isfinite(history).all() or self.count <= 0:
            raise ValueError("Nonfinite history or unfitted statistics")

        def normalize(name, value):
            mean = getattr(self, name + "_mean").to(value.dtype)
            std = (
                getattr(self, name + "_variance").clamp_min(1e-6).sqrt().to(value.dtype)
            )
            return ((value - mean) / std).clamp(-10, 10)

        # Match clock: raw [remaining_s, ego_score - opp_score] from the public
        # observation contract, fixed-scaled without fitted statistics so legacy
        # normalizer buffers keep their exact layout.
        clock = batch.get("clock")
        if clock is None:
            clock = current.new_zeros((len(current), CLOCK_DIM))
        if clock.shape != (len(current), CLOCK_DIM) or not torch.isfinite(clock).all():
            raise ValueError("Expected finite remaining-time/score clock features")
        clock = torch.stack(
            (
                (clock[:, 0] / 60.0).clamp(0.0, 1.0),
                (clock[:, 1] / 5.0).clamp(-4.0, 4.0),
            ),
            dim=-1,
        )
        return torch.cat((
            normalize("self", history.reshape(-1, 10, SELF_DIM)).flatten(1),
            normalize("task", task)[..., -15:],
            clock.to(task.dtype),
        ), dim=-1)
