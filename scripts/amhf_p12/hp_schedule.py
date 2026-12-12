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



COLD_REVISION = "hp-coverage-gated-adaptive-plateau-v2"


@dataclass(frozen=True)
class CommittedCoverage:
    """Coverage of successful optimizer updates only."""

    optimizer_updates: int
    presentations: int
    unique_parents: int
    operator_links: int

    def __post_init__(self):
        values = (self.optimizer_updates, self.presentations, self.unique_parents, self.operator_links)
        if (any(type(value) is not int or value < 0 for value in values)
                or self.presentations < max(self.optimizer_updates, self.unique_parents, self.operator_links)
                or (self.optimizer_updates == 0) != (self.presentations == 0)
                or (self.presentations == 0) != (self.unique_parents == 0)
                or (self.presentations == 0) != (self.operator_links == 0)):
            raise ValueError("Coverage must describe an exact committed training prefix")


@dataclass(frozen=True)
class CoveragePlateauConfig:
    warmup_updates: int = 256
    start_lr: float = 1e-5
    peak_lr: float = 2e-4
    floor_lr: float = 1e-5
    significant_fraction: float = 0.005
    patience_checks: int = 4
    reduce_factor: float = 0.5
    cooldown_checks: int = 2
    max_reductions: int = 2
    exhausted_stop_checks: int = 6
    min_presentations: int = 4096
    min_unique_parents: int = 1000
    min_operator_links: int = 24
    evaluation_interval: int = 2048

    def __post_init__(self):
        counts = (self.warmup_updates, self.patience_checks, self.cooldown_checks,
                  self.max_reductions, self.exhausted_stop_checks, self.min_presentations,
                  self.min_unique_parents, self.min_operator_links, self.evaluation_interval)
        if (any(type(count) is not int or count < 0 for count in counts)
                or self.warmup_updates == 1
                or min(self.patience_checks, self.exhausted_stop_checks, self.evaluation_interval) < 1):
            raise ValueError("Invalid cold schedule counts")
        values = (self.start_lr, self.peak_lr, self.floor_lr, self.significant_fraction, self.reduce_factor)
        if (any(type(value) not in (int, float) or not isfinite(value) for value in values)
                or not 0. < self.floor_lr <= self.start_lr < self.peak_lr
                or not 0. < self.significant_fraction < 1. or not 0. < self.reduce_factor < 1.):
            raise ValueError("Invalid cold schedule rates or thresholds")


class CoverageGatedAdaptivePlateau:
    """Cold schedule for a fixed monitor. Lower finite nonnegative scores are better."""

    _COUNTERS = ("updates", "last_observed_update", "last_cadence_index", "skipped_cadence_checks",
                 "invalid_checks", "plateau_bad_checks", "cooldown", "reductions", "exhausted_bad_checks")
    _STATE = (*_COUNTERS, "run_best", "run_best_update", "significant_reference",
              "significant_update", "last_scheduled_admissible", "terminal_admissible",
              "fatal_update", "stop_reason")

    def __init__(self, optimizer, config=None, *, group_lr_scales=None):
        self.optimizer = optimizer
        self.config = CoveragePlateauConfig() if config is None else config
        self.base_lrs = tuple(float(group["lr"]) for group in optimizer.param_groups)
        declared = (1.,) * len(self.base_lrs) if group_lr_scales is None else tuple(group_lr_scales)
        if (not self.base_lrs or len(declared) != len(self.base_lrs)
                or any(type(scale) not in (int, float) or not isfinite(scale)
                       or scale * self.config.floor_lr <= 0. for scale in declared)):
            raise ValueError("Cold optimizer group scales must be declared, positive and finite")
        self.scales = tuple(float(scale) for scale in declared)
        expected = tuple(self.config.peak_lr * scale for scale in self.scales)
        if any(not isfinite(lr) for lr in expected) or self.base_lrs != expected:
            raise ValueError("Cold optimizer group rates must match the configured peak and declared scales")
        self.updates = 0
        self.last_observed_update = -1
        self.last_cadence_index = 0
        self.skipped_cadence_checks = 0
        self.invalid_checks = 0
        self.last_scheduled_admissible = None
        self.last_coverage = None
        self.terminal_coverage = None
        self.terminal_admissible = None
        self.run_best = None
        self.run_best_update = None
        self.run_best_rank = None
        self.significant_reference = None
        self.significant_update = None
        self.plateau_bad_checks = 0
        self.cooldown = 0
        self.reductions = 0
        self.exhausted_bad_checks = 0
        self.fatal_update = None
        self.stop_reason = None
        self._apply()

    def _base_lr(self, updates, reductions):
        config = self.config
        if config.warmup_updates and updates + 1 < config.warmup_updates:
            return config.start_lr + (config.peak_lr - config.start_lr) * updates / (config.warmup_updates - 1)
        return max(config.floor_lr, config.peak_lr * config.reduce_factor ** reductions)

    def _learning_rates(self, updates, reductions):
        base_lr = self._base_lr(updates, reductions)
        return tuple(base_lr * scale for scale in self.scales)

    def _apply(self):
        for group, lr in zip(self.optimizer.param_groups, self._learning_rates(self.updates, self.reductions),
                             strict=True):
            group["lr"] = lr

    def get_last_lr(self):
        return [group["lr"] for group in self.optimizer.param_groups]

    def _can_reduce(self, reductions):
        return (reductions < self.config.max_reductions
                and self._base_lr(self.config.warmup_updates, reductions) > self.config.floor_lr)

    def _gate(self, coverage):
        cfg = self.config
        return (coverage.optimizer_updates >= cfg.warmup_updates
                and coverage.presentations >= cfg.min_presentations
                and coverage.unique_parents >= cfg.min_unique_parents
                and coverage.operator_links >= cfg.min_operator_links)

    def _ensure_running(self):
        if self.stop_reason is not None or self.terminal_coverage is not None:
            raise RuntimeError("The scheduled cold run reached its stop criterion")

    def step(self):
        """Advance only after a successful optimizer update."""
        self._ensure_running()
        self.updates += 1
        self._apply()

    def _decision(self, gate=False, best=False, significant=False, reduced=False,
                  *, kind="scheduled", skipped=0):
        return dict(coverage_gate_open=gate, run_best_updated=best, significant_improvement=significant,
                    reduced_lr=reduced, base_lr=self._base_lr(self.updates, self.reductions),
                    stop_reason=self.stop_reason, kind=kind, cadence_index=self.last_cadence_index,
                    skipped_cadence_checks=skipped)

    def _fatal(self):
        self.fatal_update = self.updates
        self.stop_reason = "FATAL_NUMERICAL"
        return self._decision(kind="fatal")

    @staticmethod
    def _validate_rank(rank, score):
        if (type(rank) not in (tuple, list) or len(rank) != 4
                or any(type(value) is not float or not isfinite(value) for value in rank)
                or rank[0] != score):
            raise ValueError("Invalid lexicographic monitor rank or primary score")
        return tuple(rank)

    def _update_best(self, score, admissible, rank):
        improved = admissible and (self.run_best is None or (
            score < self.run_best if rank is None else rank < self.run_best_rank))
        if improved:
            self.run_best, self.run_best_update = score, self.updates
            self.run_best_rank = rank
        return improved

    def observe(self, score=None, coverage=None, admissible=False, fatal=False, *, is_terminal=False, rank=None):
        """Record one crossed presentation cadence, a terminal readback, or a fatal condition."""
        self._ensure_running()
        if type(fatal) is not bool:
            raise ValueError("A fatal monitor signal must be a boolean")
        if fatal:
            return self._fatal()
        if score is not None:
            if type(score) not in (float, int):
                raise ValueError("A monitor score must be a real scalar")
            try:
                score = float(score)
            except OverflowError:
                score = float("inf")
            if not isfinite(score):
                return self._fatal()
            if score < 0.:
                raise ValueError("A monitor score must be nonnegative")
        if type(admissible) is not bool or type(is_terminal) is not bool or admissible and score is None:
            raise ValueError("An admissible monitor check needs a finite score")
        if rank is not None:
            rank = self._validate_rank(rank, score)
        if admissible and self.run_best is not None and (rank is None) != (self.run_best_rank is None):
            raise ValueError("Cannot switch monitor ranking policy during a run")
        if (not isinstance(coverage, CommittedCoverage) or coverage.optimizer_updates != self.updates
                or self.updates <= self.last_observed_update):
            raise ValueError("Expected one monitor check at the exact committed boundary")
        if self.last_coverage is not None and any(
            getattr(coverage, field) < previous for field, previous in asdict(self.last_coverage).items()
        ):
            raise ValueError("Committed monitor coverage cannot decrease")

        cadence_index = coverage.presentations // self.config.evaluation_interval
        if is_terminal:
            if cadence_index != self.last_cadence_index:
                raise ValueError("A crossed cadence must use a scheduled monitor check")
            self.terminal_coverage = coverage
            self.terminal_admissible = admissible
            return self._decision(best=self._update_best(score, admissible, rank), kind="terminal")
        if cadence_index <= self.last_cadence_index:
            raise ValueError("No new committed presentation cadence was crossed")

        skipped = cadence_index - self.last_cadence_index - 1
        self.last_cadence_index = cadence_index
        self.skipped_cadence_checks += skipped
        self.last_observed_update = self.updates
        self.last_coverage = coverage
        self.last_scheduled_admissible = admissible
        gate = self._gate(coverage)
        if not admissible:
            self.invalid_checks += 1
            return self._decision(gate=gate, kind="inadmissible", skipped=skipped)
        best = self._update_best(score, admissible, rank)
        if not gate:
            return self._decision(best=best, skipped=skipped)

        in_cooldown = self.cooldown > 0
        if in_cooldown:
            self.cooldown -= 1
        if self.significant_reference is None:
            self.significant_reference, self.significant_update = self.run_best, self.run_best_update
            return self._decision(gate=True, best=best, skipped=skipped)
        if (score < self.significant_reference
                and score <= self.significant_reference * (1. - self.config.significant_fraction)):
            self.significant_reference, self.significant_update = score, self.updates
            self.plateau_bad_checks = self.exhausted_bad_checks = 0
            return self._decision(gate=True, best=best, significant=True, skipped=skipped)
        if not self._can_reduce(self.reductions):
            self.exhausted_bad_checks += 1
            if self.exhausted_bad_checks == self.config.exhausted_stop_checks:
                self.stop_reason = "NO_SIGNIFICANT_PROGRESS"
            return self._decision(gate=True, best=best, skipped=skipped)
        if not in_cooldown:
            self.plateau_bad_checks += 1
            if self.plateau_bad_checks == self.config.patience_checks:
                self.reductions += 1
                self.plateau_bad_checks = 0
                self.cooldown = self.config.cooldown_checks
                self._apply()
                return self._decision(gate=True, best=best, reduced=True, skipped=skipped)
        return self._decision(gate=True, best=best, skipped=skipped)

    def state_dict(self):
        return dict(revision=COLD_REVISION, config=asdict(self.config), base_lrs=list(self.base_lrs),
                    group_lr_scales=list(self.scales),
                    **({"run_best_rank": self.run_best_rank} if self.run_best_rank is not None else {}),
                    last_coverage=None if self.last_coverage is None else asdict(self.last_coverage),
                    terminal_coverage=None if self.terminal_coverage is None else asdict(self.terminal_coverage),
                    **{field: getattr(self, field) for field in self._STATE})

    @staticmethod
    def _unpack_coverage(payload):
        if payload is None:
            return None
        if not isinstance(payload, dict) or payload.keys() != CommittedCoverage.__dataclass_fields__.keys():
            raise ValueError("Checkpoint coverage is not an exact committed prefix")
        return CommittedCoverage(**payload)

    def load_state_dict(self, state):
        fields = {*self._STATE, "revision", "config", "base_lrs", "group_lr_scales",
                  "last_coverage", "terminal_coverage"}
        rank = None
        if isinstance(state, dict) and "run_best_rank" in state:
            fields.add("run_best_rank")
            rank = self._validate_rank(state["run_best_rank"], state.get("run_best"))
        expected_config = asdict(self.config)
        if (not isinstance(state, dict) or state.keys() != fields or state["revision"] != COLD_REVISION
                or state["config"] != expected_config
                or any(type(state["config"][key]) is not type(value) for key, value in expected_config.items())
                or state["base_lrs"] != list(self.base_lrs) or state["group_lr_scales"] != list(self.scales)
                or any(type(value) is not float for value in (*state["base_lrs"], *state["group_lr_scales"]))):
            raise ValueError("Checkpoint cold schedule identity differs from the requested schedule")
        config = self.config
        if (any(type(state[key]) is not int for key in self._COUNTERS)
                or not -1 <= state["last_observed_update"] <= state["updates"] or state["updates"] < 0
                or not 0 <= state["invalid_checks"] <= state["last_cadence_index"] - state["skipped_cadence_checks"]
                or not 0 <= state["skipped_cadence_checks"] <= max(0, state["last_cadence_index"] - 1)
                or not 0 <= state["reductions"] <= config.max_reductions
                or not 0 <= state["cooldown"] <= config.cooldown_checks
                or not 0 <= state["plateau_bad_checks"] < config.patience_checks
                or not 0 <= state["exhausted_bad_checks"] <= config.exhausted_stop_checks):
            raise ValueError("Invalid cold schedule counters")
        coverage = self._unpack_coverage(state["last_coverage"])
        terminal = self._unpack_coverage(state["terminal_coverage"])
        cadence = state["last_cadence_index"]
        if (coverage is None and (cadence != 0 or state["last_observed_update"] != -1
                                 or state["last_scheduled_admissible"] is not None)
                or coverage is not None and (cadence < 1 or coverage.optimizer_updates != state["last_observed_update"]
                                             or coverage.presentations // config.evaluation_interval != cadence
                                             or type(state["last_scheduled_admissible"]) is not bool
                                             or not state["last_scheduled_admissible"] and not state["invalid_checks"])
                or terminal is None and state["terminal_admissible"] is not None
                or terminal is not None and (terminal.optimizer_updates != state["updates"]
                                             or terminal.optimizer_updates <= state["last_observed_update"]
                                             or terminal.presentations // config.evaluation_interval != cadence
                                             or type(state["terminal_admissible"]) is not bool
                                             or coverage is not None and any(
                                                 getattr(terminal, k) < value for k, value in asdict(coverage).items()))):
            raise ValueError("Checkpoint coverage differs from its monitor boundary")
        monitor_end = state["updates"] if terminal is not None and state["terminal_admissible"] else state["last_observed_update"]
        for key, update_key, upper in (("run_best", "run_best_update", monitor_end),
                                      ("significant_reference", "significant_update", state["last_observed_update"])):
            value, update = state[key], state[update_key]
            if ((value is None) != (update is None)
                    or value is not None and (type(value) is not float or not isfinite(value) or value < 0.
                                             or type(update) is not int or not 0 <= update <= upper)):
                raise ValueError("Invalid cold monitor score history")
        can_reduce = self._can_reduce(state["reductions"])
        gated = coverage is not None and self._gate(coverage)
        exhausted = state["exhausted_bad_checks"] == config.exhausted_stop_checks
        stop = state["stop_reason"]
        fatal_update = state["fatal_update"]
        if (state["significant_reference"] is not None
                and (state["run_best"] is None or state["run_best"] > state["significant_reference"]
                     or state["significant_update"] > state["run_best_update"])
                or state["significant_reference"] is None and (state["reductions"] or state["plateau_bad_checks"]
                                                               or state["cooldown"] or state["exhausted_bad_checks"])
                or not gated and state["significant_reference"] is not None
                or state["cooldown"] and not state["reductions"]
                or can_reduce and state["exhausted_bad_checks"]
                or not can_reduce and state["plateau_bad_checks"]
                or stop not in (None, "FATAL_NUMERICAL", "NO_SIGNIFICANT_PROGRESS")
                or (stop == "NO_SIGNIFICANT_PROGRESS") != exhausted
                or exhausted and state["last_observed_update"] != state["updates"]
                or stop == "FATAL_NUMERICAL" and (type(fatal_update) is not int or fatal_update != state["updates"])
                or stop != "FATAL_NUMERICAL" and fatal_update is not None
                or terminal is not None and stop is not None):
            raise ValueError("Checkpoint cold schedule has inconsistent monitor decisions")
        expected_lrs = self._learning_rates(state["updates"], state["reductions"])
        if tuple(self.get_last_lr()) != expected_lrs:
            raise ValueError("Optimizer and cold schedule checkpoint rates disagree")
        for key in self._STATE:
            setattr(self, key, state[key])
        self.run_best_rank = rank
        self.last_coverage = coverage
        self.terminal_coverage = terminal
