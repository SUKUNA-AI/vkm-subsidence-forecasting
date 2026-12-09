"""Single warmup and validation plateau schedule for a new HP run."""

from dataclasses import asdict, dataclass
from math import isfinite


REVISION = "hp-warmup-plateau-v2"


@dataclass(frozen=True)
class PlateauConfig:
    warmup_updates: int
    min_lr_ratio: float = 0.125
    reduce_factor: float = 0.5
    plateau_checks: int = 3
    cooldown_checks: int = 1
    stop_checks: int = 9
    stop_vetoes: int = 3

    def __post_init__(self):
        counts = (self.warmup_updates, self.plateau_checks, self.cooldown_checks,
                  self.stop_checks, self.stop_vetoes)
        if any(type(count) is not int for count in counts):
            raise ValueError("Schedule counts must be integers")
        if (self.warmup_updates < 0 or self.cooldown_checks < 0 or self.plateau_checks < 1
                or self.stop_vetoes < 1 or self.stop_checks <= self.plateau_checks):
            raise ValueError("Invalid warmup, plateau or stopping thresholds")
        if (type(self.min_lr_ratio) not in (int, float) or type(self.reduce_factor) not in (int, float)
                or not (0. < self.min_lr_ratio <= 1. and 0. < self.reduce_factor < 1.)):
            raise ValueError("Invalid schedule LR ratios")


class WarmupPlateau:
    """Track only successful optimizer steps and qualified development decisions."""

    def __init__(self, optimizer, config):
        self.optimizer = optimizer
        self.config = config
        self.base_lrs = tuple(float(group["lr"]) for group in optimizer.param_groups)
        if not self.base_lrs or any(not isfinite(lr) or lr <= 0. for lr in self.base_lrs):
            raise ValueError("Schedule needs positive finite learning rates")
        self.updates = 0
        self.last_observed_update = 0
        self.bad_checks = 0
        self.vetoes = 0
        self.cooldown = 0
        self.since_reduction = 0
        self.decay = 1.
        self.stop_reason = None
        self._apply()

    def _learning_rates(self):
        warmup = min(1., (self.updates + 1) / max(self.config.warmup_updates, 1))
        return [base * warmup * self.decay for base in self.base_lrs]

    def _apply(self):
        for group, lr in zip(self.optimizer.param_groups, self._learning_rates(), strict=True):
            group["lr"] = lr

    def get_last_lr(self):
        return [group["lr"] for group in self.optimizer.param_groups]

    def step(self):
        if self.stop_reason is not None:
            raise RuntimeError("The scheduled run reached its stop criterion")
        self.updates += 1
        self._apply()

    def observe(self, *, improved, vetoed):
        if (type(improved) is not bool or type(vetoed) is not bool or (improved and vetoed)
                or self.updates <= self.last_observed_update or self.stop_reason is not None):
            raise ValueError("Expected one qualified development decision per update")
        self.last_observed_update = self.updates
        # Warmup grants patience for lack of improvement, but it does not
        # exempt consecutive violations of the fixed development vetoes.
        self.vetoes = self.vetoes + 1 if vetoed else 0
        if self.vetoes >= self.config.stop_vetoes:
            self.stop_reason = "CONSECUTIVE_VETOES"
            return
        if self.updates < self.config.warmup_updates:
            return

        if improved:
            self.bad_checks = self.since_reduction = 0
        else:
            self.bad_checks += 1
        if self.bad_checks >= self.config.stop_checks:
            self.stop_reason = "NO_ACCEPTED_IMPROVEMENT"
            return
        if self.cooldown:
            self.cooldown -= 1
        elif not improved:
            self.since_reduction += 1
            if self.since_reduction >= self.config.plateau_checks:
                self.decay = max(self.config.min_lr_ratio, self.decay * self.config.reduce_factor)
                self.since_reduction = 0
                self.cooldown = self.config.cooldown_checks
                self._apply()

    def state_dict(self):
        return dict(revision=REVISION, config=asdict(self.config), base_lrs=list(self.base_lrs),
                    updates=self.updates, last_observed_update=self.last_observed_update,
                    bad_checks=self.bad_checks, vetoes=self.vetoes, cooldown=self.cooldown,
                    since_reduction=self.since_reduction, decay=self.decay,
                    stop_reason=self.stop_reason)

    def load_state_dict(self, state):
        if (state["revision"] != REVISION or state["config"] != asdict(self.config)
                or tuple(state["base_lrs"]) != self.base_lrs):
            raise ValueError("Checkpoint schedule identity differs from the requested schedule")
        counters = ("updates", "last_observed_update", "bad_checks", "vetoes", "cooldown", "since_reduction")
        if (any(type(state[key]) is not int or state[key] < 0 for key in counters)
                or state["last_observed_update"] > state["updates"]
                or max(state["vetoes"], state["bad_checks"]) > state["last_observed_update"]
                or state["cooldown"] > self.config.cooldown_checks
                or state["since_reduction"] >= self.config.plateau_checks
                or state["since_reduction"] > state["bad_checks"]
                or type(state["decay"]) not in (int, float)
                or not self.config.min_lr_ratio <= state["decay"] <= 1.
                or state["vetoes"] > self.config.stop_vetoes
                or state["bad_checks"] > self.config.stop_checks):
            raise ValueError("Invalid schedule state")
        stop = ("CONSECUTIVE_VETOES" if state["vetoes"] == self.config.stop_vetoes
                else "NO_ACCEPTED_IMPROVEMENT" if state["bad_checks"] == self.config.stop_checks
                else None)
        if state["stop_reason"] != stop or (stop and state["last_observed_update"] != state["updates"]):
            raise ValueError("Checkpoint schedule has an inconsistent terminal decision")
        factor = min(1., (state["updates"] + 1) / max(self.config.warmup_updates, 1)) * state["decay"]
        if any(not isfinite(actual) or abs(actual - base * factor) > base * 1e-14
               for actual, base in zip(self.get_last_lr(), self.base_lrs, strict=True)):
            raise ValueError("Optimizer and scheduler checkpoint rates disagree")
        for key in (*counters, "decay", "stop_reason"):
            setattr(self, key, state[key])
        self._apply()
