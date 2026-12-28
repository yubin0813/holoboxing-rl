"""Bounded frozen self-play snapshots; collection never trains the opponent."""

import copy

import torch

from holoboxing.training.motion_prior import state_sha256


def cpu_state(module):
    return {
        name: value.detach().cpu().clone()
        for name, value in module.state_dict().items()
    }


class OpponentPool:
    def __init__(
        self,
        policy,
        normalizers,
        *,
        seed,
        capacity=8,
        interval=256,
        seed_actor=None,
        seed_normalizer=None,
        mix=None,
    ):
        if (
            type(capacity) is not int
            or capacity < 2
            or type(interval) is not int
            or interval < 1
        ):
            raise ValueError(
                "Self-play needs a positive interval and at least two slots"
            )
        self.policy, self.normalizers = policy, normalizers
        self.capacity, self.interval = capacity, interval
        self.generator = torch.Generator().manual_seed(seed)
        self.snapshots = []
        self.selected = None
        self.next_refresh = 0
        # 多对手混合：mix = [(actor_state, normalizer_state), ...]，按轮次轮换
        self.mix = None
        if mix:
            self.mix = []
            for i, (actor_sd, norm_sd) in enumerate(mix):
                self.mix.append({
                    # validate() 要求 iteration 严格递增且唯一，用序号占位
                    "iteration": i,
                    "actor": {k: v.detach().cpu().clone() for k, v in actor_sd.items()},
                    "normalizer": {k: v.detach().cpu().clone() for k, v in norm_sd.items()},
                    "sha256": state_sha256({
                        **{k: v.detach().cpu() for k, v in actor_sd.items()},
                        **{"norm." + k: v.detach().cpu() for k, v in norm_sd.items()},
                    }),
                })
            self.mix_cursor = 0

        # 课程学习：指定 0 号快照的对手权重（不给就用当前策略自己）
        self.seed_snapshot = None
        if seed_actor is not None and seed_normalizer is not None:
            self.seed_snapshot = {
                "iteration": 0,
                "actor": {k: v.detach().cpu().clone() for k, v in seed_actor.items()},
                "normalizer": {
                    k: v.detach().cpu().clone() for k, v in seed_normalizer.items()
                },
                "sha256": state_sha256(
                    {
                        **{k: v.detach().cpu() for k, v in seed_actor.items()},
                        **{
                            "norm." + k: v.detach().cpu()
                            for k, v in seed_normalizer.items()
                        },
                    }
                ),
            }

    def _snapshot(self, iteration):
        actor = cpu_state(self.policy.taskpolicy_ego)
        normalizer = cpu_state(self.normalizers["actor_ego"])
        return {
            "iteration": iteration,
            "actor": actor,
            "normalizer": normalizer,
            "sha256": state_sha256(
                {**actor, **{"norm." + k: v for k, v in normalizer.items()}}
            ),
        }

    def _install(self):
        snapshot = self.snapshots[self.selected]
        self.policy.taskpolicy_opponent.load_state_dict(
            snapshot["actor"], strict=True
        )
        self.normalizers["actor_opponent"].load_state_dict(
            snapshot["normalizer"], strict=True
        )

    def prepare(self, iteration):
        """Change at update boundaries; the caller resets physical episodes."""
        if self.selected is not None and iteration < self.next_refresh:
            return False
        if self.mix:
            # 多对手混合：按轮次在固定名单里轮换，不累积自身快照
            self.snapshots = self.mix
            self.selected = self.mix_cursor % len(self.mix)
            self.mix_cursor += 1
            self.next_refresh = iteration + self.interval
            self._install()
            return True
        if not self.snapshots:
            if self.seed_snapshot is not None:
                seed = dict(self.seed_snapshot)
                seed["iteration"] = iteration
                self.snapshots.append(seed)
            else:
                self.snapshots.append(self._snapshot(iteration))
        elif self.snapshots[-1]["iteration"] != iteration:
            self.snapshots.append(self._snapshot(iteration))
            if len(self.snapshots) > self.capacity:
                # Retain the initial opponent alongside recent history.
                del self.snapshots[1]
        self.selected = int(
            torch.randint(len(self.snapshots), (), generator=self.generator)
        )
        self.next_refresh = iteration + self.interval
        self._install()
        return True

    def state_dict(self):
        return copy.deepcopy(
            {
                "capacity": self.capacity,
                "interval": self.interval,
                "snapshots": self.snapshots,
                "selected": self.selected,
                "next_refresh": self.next_refresh,
                "rng": self.generator.get_state(),
            }
        )

    def validate(self, state):
        from holoboxing.training.rsl_rl.algorithms.ppo import require_finite
        from holoboxing.training.rsl_rl.modules.normalization import (
            validate_statistics,
        )
        from holoboxing.training.rsl_rl.runners.resume import (
            validate_module_state,
        )

        require_finite(state, "self-play pool")
        if (
            state["capacity"] != self.capacity
            or state["interval"] != self.interval
        ):
            raise ValueError("Self-play pool recipe differs")
        snapshots = state["snapshots"]
        selected = state["selected"]
        if not isinstance(snapshots, list) or len(snapshots) > self.capacity:
            raise ValueError("Invalid self-play pool size")
        if selected is None:
            if snapshots or state["next_refresh"] != 0:
                raise ValueError("Invalid uninitialized self-play pool")
        elif type(selected) is not int or not 0 <= selected < len(snapshots):
            raise ValueError("Invalid selected self-play opponent")
        iterations = []
        for snapshot in snapshots:
            validate_module_state(
                self.policy.taskpolicy_opponent,
                snapshot["actor"],
                "pool actor",
            )
            validate_module_state(
                self.normalizers["actor_opponent"],
                snapshot["normalizer"],
                "pool statistics",
            )
            validate_statistics(snapshot["normalizer"])
            digest = state_sha256(
                {
                    **snapshot["actor"],
                    **{
                        "norm." + k: v
                        for k, v in snapshot["normalizer"].items()
                    },
                }
            )
            if snapshot["sha256"] != digest:
                raise ValueError("Self-play snapshot hash differs")
            iteration = snapshot["iteration"]
            if type(iteration) is not int or iteration < 0:
                raise ValueError("Invalid self-play snapshot iteration")
            iterations.append(iteration)
        if iterations != sorted(set(iterations)):
            raise ValueError("Self-play snapshot order differs")
        if type(state["next_refresh"]) is not int or state["next_refresh"] < 0:
            raise ValueError("Invalid self-play refresh boundary")
        torch.Generator().set_state(state["rng"])

    def load_state_dict(self, state):
        self.validate(state)
        self.snapshots = copy.deepcopy(state["snapshots"])
        self.selected, self.next_refresh = (
            state["selected"],
            state["next_refresh"],
        )
        self.generator.set_state(state["rng"])
        if self.selected is not None:
            self._install()
