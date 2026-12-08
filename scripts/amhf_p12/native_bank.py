"""Bind independent pre-origin full native systems and stream their numerical tasks."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from shutil import copyfile
import sys
from time import perf_counter
import json

import numpy as np
from scipy import sparse
from scipy.io import loadmat

from scripts.amhf_p11.train_native_teachers import checked, native_mesh, read, sha
from vkm_world.representations.world0.global_mechanics import native_operator_digest
from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch
from vkm_world.representations.world0.solver_capability import CholeskyBinding, classify


SCHEMA = "vkm.amhf.p12.full-native-bank/1"
STREAMING_SCHEMA = "vkm.amhf.p12.full-native-bank/2"
TYPED_SCHEMA = "vkm.amhf.p12.full-native-bank/3"
HP_SCHEMA = "vkm.amhf.p12.full-native-bank/4"
CUTOFF = 2240589600
FAMILY_GROUP = {
    "B05": "B06_B07_RETAINED", "B09": "B09_B10_B11_RETAINED", "B10": "B09_B10_B11_RETAINED",
    "B11": "B09_B10_B11_RETAINED",
    "B06": "B06_B07_RETAINED", "B07": "B06_B07_RETAINED", "B08": "B08_RETAINED",
    "B12": "B12_RETAINED", "B13": "B13_B14_RETAINED", "B14": "B13_B14_RETAINED",
    "B15": "B16_B17_RETAINED",
    "B16": "B16_B17_RETAINED", "B17": "B16_B17_RETAINED",
    "B18": "B18_B19_COMMON", "B19": "B18_B19_COMMON", "B20": "B20_RETAINED",
}
FAMILY_SPLIT = {
    "B05": "train", "B09": "train", "B10": "train", "B11": "train",
    "B06": "train", "B07": "train", "B08": "dev", "B12": "train", "B13": "train", "B14": "train",
    "B15": "train", "B16": "train", "B17": "train", "B18": "train", "B19": "train",
    "B20": "independent",
}
STREAMED_ARRAYS = ("additional_rhs", "additional_solution", "predictor_u", "predictor_q")
SOLVER_STAGES = ("protected", "global", "local", 0, 4, 12, 24, 48)


def pin(path):
    resolved = Path(path).resolve()
    return {"path": str(resolved), "sha256": sha(resolved)}


def put(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def carrier_xyz(trace, raw, coordinates, matrix):
    """Use geometric centroids of the original lift; tag inferred layout centroids."""
    inherited = np.flatnonzero(raw < trace.shape[1])
    lift = abs(trace[:, raw[inherited]])
    weights = np.asarray(lift.sum(axis=0)).ravel()
    physical = weights > 0
    xyz = np.zeros((len(raw), 3))
    xyz[inherited[physical]] = (lift[:, physical].T @ np.repeat(coordinates, 3, axis=0)) / weights[physical, None]
    known = np.zeros(len(raw), dtype=bool)
    known[inherited[physical]] = True
    located = known.copy()
    while not located.all():
        # These centroids guide clustering and wave sampling only. The restored
        # direction remains a native operator coordinate with its exact address.
        coupling = abs(matrix[~located, :][:, located])
        weight = np.asarray(coupling.sum(axis=1)).ravel()
        attached = weight > 0
        if not np.any(attached):
            raise ValueError("Isolated restored coordinate lacks a geometric anchor")
        rows = np.flatnonzero(~located)[attached]
        xyz[rows] = (coupling[attached] @ xyz[located]) / weight[attached, None]
        located[rows] = True
    return xyz, known


def factor_witness(matrix, record):
    ref = record["source"]["RESTART_CHOLESKY.mat"]
    data = loadmat(checked(ref), squeeze_me=True, spmatrix=True, variable_names=("L", "d", "p"))
    lower, order, scale = data["L"].tocsc(), data["p"] - 1, data["d"]
    factor = NativeFactorBatch(lower, order, scale, compact=True)
    ordered_scale = scale[order]
    rng = np.random.default_rng(116903)
    defects = []
    for _ in range(3):
        sample = rng.normal(size=matrix.shape[0])
        vector = np.empty_like(sample)
        vector[order] = ordered_scale * sample
        expected = ordered_scale * (matrix @ vector)[order]
        applied = lower @ (lower.T @ sample)
        defects.append(float(np.linalg.norm(applied - expected) / np.linalg.norm(expected)))
    minimum = float(np.min(factor.diagonal))
    if max(defects) > 1e-11 or minimum <= 0:
        raise ValueError("Original native matrix and Cholesky congruence disagree")
    return factor, minimum, defects


@dataclass(frozen=True)
class NativeKinematics:
    """Signed physical nodal trace L = T[:, free] diag(D[free]), in original solver order."""

    lift: sparse.csr_matrix
    axis: np.ndarray
    kind: np.ndarray

    @classmethod
    def bind(cls, trace, raw, scale, nodes):
        trace = trace.tocsc(copy=True)
        trace.sum_duplicates()
        trace.eliminate_zeros()
        raw, scale = np.asarray(raw), np.asarray(scale, dtype=np.float64)
        if (trace.shape[0] != 3 * nodes or raw.ndim != 1 or raw.dtype.kind not in "iu"
                or scale.shape != raw.shape or np.unique(raw).size != len(raw) or np.any(raw < 0)
                or not np.isfinite(trace.data).all() or not np.isfinite(scale).all() or np.any(scale <= 0.)):
            raise ValueError("Invalid signed native trace, address map or coordinate scale")
        n = len(raw)
        present = np.flatnonzero(raw < trace.shape[1])
        cols = trace[:, raw[present]].tocoo()
        lift = sparse.csr_matrix((cols.data * scale[present[cols.col]], (cols.row, present[cols.col])),
                                 shape=(3 * nodes, n))
        sizes = np.diff(lift.tocsc().indptr)
        kind = np.where(sizes == 0, "algebraic_untraced", "mapped_shape")
        axis = np.full(n, -1, dtype=np.int8)
        unit = (sizes[present[cols.col]] == 1) & (np.abs(cols.data) == 1.)
        exactly_one = present[cols.col[unit]]
        kind[exactly_one] = "signed_unit_nodal"
        # Modulo uses the physical row codec, never the solver's raw address.
        axis[exactly_one] = cols.row[unit] % 3
        return cls(lift, axis, kind)

    def pull(self, forces):
        forces = np.asarray(forces, dtype=np.float64)
        if forces.size != self.lift.shape[0] or not np.isfinite(forces).all():
            raise ValueError("Nodal force must match the signed XYZ row codec")
        return self.lift.T @ forces.reshape(-1)

    def work_witness(self, seed):
        rng = np.random.default_rng(seed)
        q = rng.normal(size=self.lift.shape[1])
        f = rng.normal(size=self.lift.shape[0])
        left, right = float(f @ (self.lift @ q)), float(self.pull(f) @ q)
        error = abs(left - right) / max(np.linalg.norm(f)*np.linalg.norm(self.lift @ q), 1e-300)
        if error > 2e-14:
            raise ValueError("Signed native trace violates discrete virtual work")
        return error


def legacy_pattern(xyz, raw, u, q, seed, index):
    """Replay the frozen V1/V2 algebraic generator. Slot parity is not physical XYZ."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    length = max(float(np.max(np.ptp(xyz, axis=0))), 1.)
    angle = rng.normal(size=3)
    phase = rng.uniform(-np.pi, np.pi)
    if index % 4 == 0:
        value = np.sin((xyz @ angle) / length * rng.uniform(2., 9.) + phase) * rng.normal(size=3)[raw % 3]
    elif index % 4 == 1:
        distance = np.linalg.norm(xyz - xyz[rng.integers(len(xyz))], axis=1)
        value = np.exp(-(distance / (length * rng.uniform(.04, .2)))**2) * rng.choice((-1., 1.), size=3)[raw % 3]
    elif index % 4 == 2:
        value = rng.choice((-1., 1.), size=len(raw))
    else:
        scale = max(float(np.max(np.abs(u))), float(np.max(np.abs(q))), 1e-20)
        value = np.sin((xyz @ angle) / length * 11. + phase) + (u - q) / scale
    return value * (10. ** ((index // 4) % 4 - 2) / np.linalg.norm(value))


@dataclass(frozen=True)
class NativeFamily:
    record: dict
    matrix: sparse.csr_matrix
    raw_addresses: np.ndarray
    coordinate_scale: np.ndarray
    xyz: np.ndarray
    U: np.ndarray
    Q: np.ndarray
    goals: np.ndarray
    protected: sparse.csr_matrix
    direct_rhs: np.ndarray
    direct_solution: np.ndarray
    diagonal_scale: np.ndarray
    capability: object
    material_context: object = None
    additional_rhs: np.ndarray | None = None
    additional_solution: np.ndarray | None = None
    predictor_u: np.ndarray | None = None
    predictor_q: np.ndarray | None = None
    hp_data: object = None

    @property
    def task_count(self):
        return self.record["tasks"]

    @property
    def dt_s(self):
        return self.record["dt_s"]

    def sample_parent_index(self, index):
        if self.hp_data is not None:
            return self.hp_data.recipe(index)[0]
        if not 0 <= index < self.task_count:
            raise IndexError("RHS index outside the bound native family")
        parents = self.record.get("parent_tasks", self.task_count)
        return index if index < parents else (index - parents) // len(SOLVER_STAGES)

    def sample_solver_stage(self, index):
        """A child shares the parent's teacher and states. Runtime builds its residual from d_k."""
        if self.hp_data is not None:
            return self.hp_data.metadata(index)["stage"]
        self.sample_parent_index(index)
        parents = self.record.get("parent_tasks", self.task_count)
        return None if index < parents else SOLVER_STAGES[(index - parents) % len(SOLVER_STAGES)]

    def sample(self, index):
        index = self.sample_parent_index(index)
        if self.hp_data is not None:
            return self.hp_data.sample_parent(index)
        additional = index - self.record.get("original_tasks", self.record.get("parent_tasks", self.task_count))
        if additional >= 0:
            return self.additional_rhs[additional].copy(), self.additional_solution[additional].copy()
        if index < len(self.direct_rhs):
            return self.direct_rhs[index].copy(), self.direct_solution[index].copy()
        # d is prescribed in scaled solver coordinates. A*d is the exactly
        # compatible load on the original constrained system.
        profile = legacy_pattern(self.xyz, self.raw_addresses, self.U, self.Q, self.record["seed"], index)
        target = self.diagonal_scale * profile
        return self.matrix @ target, target

    def sample_batch(self, indices):
        """Return one bounded FP64 batch without staging a full teacher shard."""
        rhs = np.empty((len(indices), self.matrix.shape[0]), np.float64)
        target = np.empty_like(rhs)
        for i, index in enumerate(indices):
            rhs[i], target[i] = self.sample(int(index))
        return rhs, target

    def sample_state(self, index):
        index = self.sample_parent_index(index)
        if self.hp_data is not None:
            state = self.hp_data.sample_state(index)
            return (self.U, self.Q) if state is None else state
        extra = index - self.record.get("original_tasks", self.task_count)
        if self.predictor_u is not None and 0 <= extra < len(self.predictor_u):
            return self.predictor_u[extra], self.predictor_q[extra]
        return self.U, self.Q

    def sample_class(self, index):
        if self.hp_data is not None:
            row = self.hp_data.metadata(index)
            return row["origin"] if row["stage"] is None else "derived_residual"
        stage = self.sample_solver_stage(index)
        if stage is not None:
            return "derived_residual"
        extra = index - self.record.get("original_tasks", self.task_count)
        if extra < 0:
            return "compatible"
        parents = self.record.get("parent_tasks", self.task_count)
        if self.record.get("spectral_tasks", 0) and index >= parents - self.record["spectral_tasks"]:
            return "spectral_motion"
        return "accepted_predictor" if extra < len(self.predictor_u) else "prescribed_force"

    def sample_metadata(self, index):
        return None if self.hp_data is None else self.hp_data.metadata(index)

    def sample_cached_iterate(self, index):
        return None if self.hp_data is None else self.hp_data.stage_iterate(index)

    def supervised_indices(self):
        """Roots in HP manifests bind physical parents for derivation and inspection."""
        first = 0 if self.hp_data is None else self.record["parent_tasks"]
        return range(first, self.task_count)


def validate_split(doc):
    schema = doc.get("schema")
    if schema not in (SCHEMA, STREAMING_SCHEMA, TYPED_SCHEMA, HP_SCHEMA):
        raise ValueError("Use a registered P12 pre-origin split")
    seen = set()
    provenance_split = {}
    for row in doc["families"]:
        family = row["family"]
        split = row["split"]
        variant = (family, row["dt_s"]) if schema != SCHEMA and split == "train" else family
        if schema == HP_SCHEMA:
            variant = row["operator_id"]
            if split != "train" or type(row["tasks"]) is not int or type(row["parent_tasks"]) is not int:
                raise ValueError("An HP manifest exposes only its supervised TRAIN index")
            if (not 0 < row["parent_tasks"] <= row["tasks"] or row["original_tasks"] != 0
                    or tuple(row["solver_stages"]) != SOLVER_STAGES or row["dt_s"] <= 0):
                raise ValueError("HP derivative recipes do not close on their parent scope")
        if (variant in seen or FAMILY_SPLIT.get(family) != split or row["clock_s"] >= CUTOFF
                or FAMILY_GROUP.get(family) != row["group"]
                or schema not in (TYPED_SCHEMA, HP_SCHEMA) and family in {
                    "B05", "B06", "B07", "B09", "B10", "B11", "B12", "B13", "B14", "B15"}
                or schema == SCHEMA and family in {"B16", "B17"}):
            raise ValueError("A source family crosses a physical split or origin")
        seen.add(variant)
        if schema == TYPED_SCHEMA and split == "train":
            parents = row.get("parent_tasks")
            if (type(parents) is not int or parents <= 0 or row["tasks"] != parents * (1 + len(SOLVER_STAGES))
                    or row["original_tasks"] != 0 or tuple(row.get("solver_stages", ())) != SOLVER_STAGES):
                raise ValueError("Typed derivative recipes do not close on their parent split")
        states = [row["state"]["sha256"], *row.get("predictor_state_sha256", ())]
        related = row.get("related_physical_state")
        if related is not None:
            related_family = related["family"]
            if (schema == SCHEMA or FAMILY_SPLIT.get(related_family) != split
                    or FAMILY_GROUP.get(related_family) != row["group"] or related["clock_s"] >= CUTOFF):
                raise ValueError("Related physical state crosses a physical split or origin")
            states.append(related["state"]["sha256"])
        for key in (("operator", row["matrix"]["matrix_digest"]), ("group", row["group"]),
                    *(("state", state_sha) for state_sha in states)):
            previous = provenance_split.setdefault(key, split)
            if previous != split:
                raise ValueError("Physical provenance crosses an operator-family split")


def _read_streaming_arrays(path, row):
    shards = row.get("array_shards")
    if not shards:
        return {}
    if set(shards) != set(STREAMED_ARRAYS):
        raise ValueError("Streaming teacher record has missing or unknown array shards")
    arrays = {}
    for key in STREAMED_ARRAYS:
        reference = shards[key]
        name = reference["name"]
        if Path(name).name != name or Path(name).suffix != ".npy":
            raise ValueError("Streaming teacher shards must be local immutable NPY files")
        shard = checked({"path": path.parent / name, "sha256": reference["sha256"]})
        array = np.load(shard, mmap_mode="r", allow_pickle=False)
        if array.dtype != np.float64 or tuple(reference["shape"]) != array.shape or array.ndim != 2:
            raise ValueError("Streaming teacher shard changed its declared shape or FP64 layout")
        arrays[key] = array
    return arrays


def load_family(path, split, *, operator_keys=None):
    path = Path(path).resolve()
    doc = read(path)
    if split not in ("train", "dev", "independent"):
        raise ValueError("Use a registered P12 pre-origin split")
    validate_split(doc)
    selected = None if operator_keys is None else set(operator_keys)
    for row in doc["families"]:
        if row["split"] != split:
            continue
        if selected is not None and (row["family"], row["dt_s"]) not in selected:
            continue
        pin_path = path.parent / row["payload"]["name"]
        hp = None
        if doc["schema"] == HP_SCHEMA:
            from scripts.amhf_p12.hp_storage import HPFamilyData, _ref

            pin_path = _ref(path.parent, row["payload"])
            hp = HPFamilyData(path.parent, row)
        elif sha(pin_path) != row["payload"]["sha256"]:
            raise ValueError("Native task payload was modified")
        matrix = sparse.load_npz(checked(row["matrix"])).tocsr()
        if native_operator_digest(matrix) != row["matrix"]["matrix_digest"]:
            raise ValueError("Source matrix changed")
        witness = dict(row["cholesky"], shape=tuple(matrix.shape))
        capability = classify(matrix, cholesky=CholeskyBinding(**witness), dt_s=row["dt_s"])
        if capability.system_class != "SPD":
            raise ValueError("No valid SPD evidence for this native objective")
        with np.load(pin_path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        streamed = _read_streaming_arrays(path, row)
        if streamed.keys() & arrays.keys():
            raise ValueError("Duplicated inline and streamed teacher arrays")
        arrays.update(streamed)
        context = None
        if "history_active" in arrays:
            from vkm_world.representations.world0.pse_full_domain import NativeMaterialContext

            context = NativeMaterialContext(
                arrays["history_active"], arrays["history_known"], arrays["shear_modulus_pa"],
                arrays["maxwell_rate_s"])
        parents = row.get("parent_tasks", row["tasks"])
        original_tasks = row.get("original_tasks", parents)
        new_tasks = parents - original_tasks
        if hp is None and new_tasks and (
            split != "train"
            or arrays["additional_rhs"].shape != (new_tasks, matrix.shape[0])
            or arrays["additional_solution"].shape != arrays["additional_rhs"].shape
            or arrays["predictor_u"].shape != arrays["predictor_q"].shape
            or arrays["predictor_u"].shape[1:] != (matrix.shape[0],)
            or not len(arrays["predictor_u"]) <= new_tasks
        ):
            raise ValueError("Additional training tasks do not match the admitted native coordinates")
        yield NativeFamily(row, matrix, arrays["raw"], arrays["D"], arrays["xyz"], arrays["U"], arrays["Q"],
                           arrays["goals"], sparse.csr_matrix(arrays["protected"]), arrays["rhs"],
                           arrays["reference"], 1. / np.sqrt(matrix.diagonal()), capability, context,
                           arrays.get("additional_rhs"), arrays.get("additional_solution"),
                           arrays.get("predictor_u"), arrays.get("predictor_q"), hp)


def admitted_interval(source):
    """Reconstruct the read-only linear context from an accepted PRE descriptor."""
    pre_path = checked(source["state_receipt"])
    branch = pre_path.parent
    pre = read(pre_path)
    family = source["family"]
    early = family in {"B06", "B07"}
    next_tag = f"B{int(family[1:]) + 1:02d}"
    ledger_path = (checked(pin(branch / f"{next_tag}_INTERVAL_LEDGER.json")) if early
                   else checked(pre["interval_ledger"]))
    ledger = read(ledger_path)
    if early:
        # The early archive recorded admitted steps and the B05 recipe, but not
        # per-factor pins. Fingerprint those originals and prove exact A below.
        original_rate = pin(branch.parent / "global_causal_adaptive_02" / "RESUME.json")
        ledger["rock_operator"] = ledger["post_B05_operator"]
        interval = dict(rock=ledger["rock_operator"], program=pre["program"], dependencies=[original_rate],
                        fill_bindings={}, tau_s=1. / read(checked(original_rate))["rate_per_s"])
        dt_s = {step["clock_s"] - step["parent_clock_s"] for step in ledger["steps"]}
        if len(dt_s) != 1:
            raise ValueError("The early native step archive is not uniform")
        full = next(iter(dt_s))
        ledger["factors"] = {
            str(dt): {name: pin(branch / f"{next_tag}_{mode}_STEP_FACTORS" / name)
                      for name in ("MATRIX.mat", "COMPLIANCE.mat", "RESTART_CHOLESKY.mat")}
            for mode, dt in (("FULL", full), ("HALF", full // 2))
        }
        interval["ledger_source"] = pin(ledger_path)
    else:
        interval = read(checked(ledger["program"]))
    entry = checked(interval["program"])
    dependencies = [checked(ref) for ref in interval["dependencies"]]
    rate = float(read(dependencies[0])["rate_per_s"])
    if (family not in {"B06", "B07", "B16", "B17", "B18", "B19"} or pre["status"] != "READY_AT_PRE"
            or pre["research_cursor"] != int(family[1:]) or pre["clock_s"] >= CUTOFF
            or pre["clock_s"] != source["clock_s"] or pre["state"] != source["state"]
            or interval["rock"] != ledger["rock_operator"]
            or (ledger["steps"] and any(row["status"] != "PASS" for row in ledger["steps"]))):
        raise ValueError("The factor and state do not belong to an admitted historical interval")
    if not np.isclose(rate * interval["tau_s"], 1., atol=0., rtol=1e-12):
        raise ValueError("Native Maxwell rate changed")

    prior = sys.path.copy()
    try:
        sys.path.insert(0, str(entry.parent))
        modern = __import__(entry.stem)
        if Path(modern.__file__).resolve() != entry:
            raise ValueError("The archived physical recipe did not resolve to its pinned implementation")
        checkpoint = pre["checkpoint"]["sha256"]
        end_ref = {"path": branch / (checkpoint + ".json"), "sha256": checkpoint}
        end = read(checked(end_ref))
        if (end["lineage"] != "research" or end["historical_cursor"] != 0 or end["clock_s"] != pre["clock_s"]
                or end["state"]["sha256"] != pre["state"]["sha256"]):
            raise ValueError("The retained PRE and immutable descriptor disagree")
        end_state = dict(end["state"], path=branch / end["state"]["path"])
        with np.load(checked(end_state), allow_pickle=False) as fields:
            state_fields = {key[6:]: fields[key] for key in fields.files if key.startswith("field_")}
            if early:
                root, _, _, _, _, d, active, k, s, force, admitted = modern.operator(branch, int(next_tag[1:]))
                np.testing.assert_array_equal(state_fields["D"], d)
                np.testing.assert_array_equal(np.flatnonzero(state_fields["active_global"]), active)
                context = dict(K=k, S=s, D=d, active=active, F_total=force, mesh=root["mesh"],
                               post_cut_operator=admitted["operator_recipe"], installed_cohort_bindings={})
            elif family in {"B16", "B17"}:
                context = modern.installed_context(branch, end, state_fields, family)
                context["post_cut_operator"] = context["bindings"]["post_B15_operator"]
            else:
                if not any(path.name == "compute_b18_b19_own.py" for path in dependencies):
                    raise ValueError("The accepted rock and fill recipe is not pinned")
                context = modern.actual_post_rock(branch, family, end, state_fields)
    finally:
        sys.path[:] = prior

    if (context["post_cut_operator"] != ledger["rock_operator"]
            or context["installed_cohort_bindings"] != interval["fill_bindings"]):
        raise ValueError("The reconstructed rock or installed fill register changed")
    return branch, end_ref, end, ledger, rate, dict(context, interval_program=interval)


def admitted_predictors(source, operator, matrix, raw, coordinate_scale, dt_s, *,
                        prepared_interval=None, sample_limit=6):
    """Read the archived rock predictor at accepted interval parents. No state advance."""
    data = admitted_interval(source) if prepared_interval is None else prepared_interval
    branch, end_ref, end, ledger, rate, context = data
    checkpoint = end_ref["sha256"]
    if ledger["factors"][str(dt_s)] != operator["source"]:
        raise ValueError("The archived interval uses a different native factor")
    if (not np.array_equal(context["active"], raw)
            or not np.array_equal(context["D"][raw], coordinate_scale)):
        raise ValueError("The native coordinates or inherited fill register changed")
    k, s, scale, total = (context[key] for key in ("K", "S", "D", "F_total"))
    time_ratio = rate * dt_s
    a = k - s * (time_ratio / (1. + time_ratio))
    expected = a[raw, :][:, raw].tocsr()
    if native_operator_digest(expected) != native_operator_digest(matrix):
        raise ValueError("The physical predictor does not use this exact native operator")
    eligible = {row["parent_clock_s"]: row["clock_s"] for row in ledger["steps"]
                if row["status"] == "PASS" and row["clock_s"] - row["parent_clock_s"] in (dt_s, 2 * dt_s)}
    if not eligible:
        raise ValueError("No accepted whole or first half steps match this operator")
    clocks = sorted(eligible)
    chosen = (set(clocks) if sample_limit is None else
              set(np.array(clocks)[np.linspace(0, len(clocks) - 1, min(sample_limit, len(clocks)), dtype=int)]))
    loads, u, q, rows = [], [], [], []
    current = end
    while current["clock_s"] >= clocks[0]:
        if (current["inputs"] != end["inputs"] or current["committed_ids"] != end["committed_ids"]
                or current["research_cursor"] != int(source["family"][1:])):
            raise ValueError("An interval parent crosses the accepted physical history")
        if current["clock_s"] in chosen:
            state = dict(current["state"], path=str(branch / current["state"]["path"]))
            with np.load(checked(state), allow_pickle=False) as fields:
                up, qp = fields["field_U"], fields["field_Q"]
                np.testing.assert_array_equal(fields["field_D"], scale)
            loads.append((total + s @ (qp / scale / (1. + time_ratio)) - a @ (up / scale))[raw])
            u.append(up[raw])
            q.append(qp[raw])
            rows.append(dict(family=source["family"], parent_clock_s=current["clock_s"], native_state=state, dt_s=dt_s,
                             descriptor=dict(path=str(branch / (checkpoint + ".json")), sha256=checkpoint),
                             paired_accepted_row_end_s=eligible[current["clock_s"]]))
        if current["clock_s"] == clocks[0]:
            break
        checkpoint = current["parent_checkpoint_sha256"]
        current = read(checked({"path": branch / (checkpoint + ".json"), "sha256": checkpoint}))
    if len(rows) != len(chosen):
        raise ValueError("The accepted interval parent chain is incomplete")
    return np.stack(loads), np.stack(u), np.stack(q), rows, context


def legacy_force_patterns(xyz, raw, scale, exact_xyz, amplitudes, seed):
    """Recreate frozen V1/V2 algebraic directions and explicitly retain their legacy semantics."""
    length = max(float(np.max(np.ptp(xyz, axis=0))), 1.)
    rng = np.random.default_rng(seed)
    for strength in amplitudes:
        for axis in range(3):
            selected = np.flatnonzero(exact_xyz & (raw % 3 == axis))
            coordinate = xyz[selected]
            angle = rng.normal(size=3)
            phase = rng.uniform(-np.pi, np.pi)
            envelope = np.exp(-np.sum((coordinate-coordinate[rng.integers(len(selected))])**2, axis=1)
                              / (length * .15)**2)
            for label, direction in (
                ("local_dipole", envelope * np.sin(20. * (coordinate @ angle) / length + phase)),
                ("long_wave", np.sin(3. * (coordinate @ angle) / length + phase)),
                ("alternating", rng.choice((-1., 1.), size=len(selected))),
            ):
                direction = direction - direction.mean()
                force = np.zeros(len(xyz))
                force[selected] = strength * direction / np.linalg.norm(direction)
                yield force * scale, dict(kind=label, nominal_force_l2_N=strength, native_address_slot=axis)


def qualified_teacher(matrix, factor, rhs, tolerance=1e-8):
    rhs = rhs.T
    norms = np.linalg.norm(rhs, axis=0)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("The teacher requires finite nonzero native loads")
    best = factor.solve(rhs)
    remainder = rhs - matrix @ best
    errors = np.linalg.norm(remainder, axis=0) / norms
    for _ in range(4):
        failing = np.flatnonzero(errors > tolerance)
        if not len(failing):
            break
        trial = best[:, failing] + factor.solve(remainder[:, failing])
        on_original = rhs[:, failing] - matrix @ trial
        revised = np.linalg.norm(on_original, axis=0) / norms[failing]
        improve = revised < errors[failing]
        keep = failing[improve]
        best[:, keep] = trial[:, improve]
        remainder[:, keep] = on_original[:, improve]
        errors[keep] = revised[improve]
    return best.T.copy(), errors


def residual_pair(matrix, rhs, teacher, iterate):
    """Derive a correction in the same constrained coordinates without another solve."""
    residual = np.asarray(rhs, dtype=np.float64) - matrix @ np.asarray(iterate, dtype=np.float64)
    correction = np.asarray(teacher, dtype=np.float64) - np.asarray(iterate, dtype=np.float64)
    if not np.isfinite(residual).all() or not np.isfinite(correction).all():
        raise ValueError("A derived physical residual pair is nonfinite")
    return residual, correction


def augment(bank_path, output):
    from scripts.amhf_p12.native_material_context import build_material_context

    document = read(bank_path)
    program = read(checked(document["source_program"]))
    specs = {row["family"]: row for row in program["families"]}
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for row in document["families"]:
        if FAMILY_SPLIT.get(row["family"]) != row["split"] or row["clock_s"] >= CUTOFF:
            raise ValueError("A source family crosses a physical split or origin")
        for key in ("payload", "evidence"):
            part = row[key]
            origin = checked({"path": bank_path.parent / part["name"], "sha256": part["sha256"]})
            if row["split"] == "independent" or key == "evidence":
                copyfile(origin, output / part["name"])
        if row["split"] == "independent":
            records.append(row)
            continue
        spec = specs[row["family"]]
        archive = read(checked(spec["bank"]))
        family = next((f for f in archive.get("families", []) if f["id"].startswith(row["family"] + "_")), archive)
        operator = next(op for op in family["operators"] if op["dt_s"] == row["dt_s"])
        matrix = sparse.load_npz(checked(row["matrix"])).tocsr()
        if native_operator_digest(matrix) != row["matrix"]["matrix_digest"] or operator["matrix"] != row["matrix"]:
            raise ValueError("The augmented bank must use the exact original native operator")
        with np.load(bank_path.parent / row["payload"]["name"], allow_pickle=False) as payload:
            arrays = {key: payload[key] for key in payload.files}
        count, context = 0, None
        proof = {}
        if row["split"] == "train":
            predictor, pu, pq, sources, context = admitted_predictors(
                row, operator, matrix, arrays["raw"], arrays["D"], row["dt_s"])
            factor, _, _ = factor_witness(matrix, operator)
            force, specs_force = zip(*legacy_force_patterns(arrays["xyz"], arrays["raw"], arrays["D"],
                arrays["exact_xyz"], (1e3, 1e5), row["seed"]), strict=True)
            all_loads = np.concatenate((predictor, force))
            ref, errors = qualified_teacher(matrix, factor, all_loads)
            keep = np.isfinite(errors) & (errors <= 1e-8)
            if not np.all(keep[:len(predictor)]) or not np.any(keep[len(predictor):]):
                raise ValueError(f"No qualified diversified teacher for {row['family']}: {errors.tolist()}")
            arrays.update(additional_rhs=all_loads[keep], additional_solution=ref[keep],
                          predictor_u=pu, predictor_q=pq)
            count = int(keep.sum())
            proof.update(original_relative_tolerance=1e-8, max_accepted_original_relative=float(errors[keep].max()),
                         predictor_rows=sources, predictor_original_relative=errors[:len(predictor)].tolist(),
                         force_rows=[dict(row, original_relative=float(err), included=bool(valid))
                                     for row, err, valid in zip(specs_force, errors[len(predictor):],
                                                                keep[len(predictor):], strict=True)],
                         predictor_definition="F_total + S Q_n/(D(1+rate*dt)) - A U_n/D (rock predictor, before interface corrector)")
            del factor
        material, material_proof = build_material_context(row, operator, row["family"], matrix,
            arrays["raw"], arrays["D"], row["dt_s"], retained_context=context, geometry=program["geometry"])
        arrays.update(material)
        destination = output / row["payload"]["name"]
        np.savez(destination, **arrays)
        evidence = output / f"{row['family']}_CORRECTION.json"
        put(evidence, dict(proof, material=material_proof, old_payload=row["payload"], matrix=row["matrix"]))
        records.append(dict(row, original_tasks=row["tasks"], tasks=row["tasks"] + count,
                            payload=dict(name=destination.name, sha256=sha(destination)),
                            correction=dict(name=evidence.name, sha256=sha(evidence))))
        print(row["family"], "tasks", row["tasks"] + count, "additional", count, flush=True)
    put(output / "BANK.json", dict(document, families=records, parent=pin(bank_path), policy="p12-full-dev",
                                   builder=pin(__file__)))


def build(program, output):
    from vkm_world.representations.world0.solver_capability import matrix_fingerprint

    document = read(program)
    output.mkdir(parents=True, exist_ok=False)
    trace, coordinates, d_mesh = native_mesh(document["geometry"])
    records = []
    for source in document["families"]:
        start = perf_counter()
        archive = read(checked(source["bank"]))
        which = source["family"]
        if archive["status"] != "SCOPED_PASS" or FAMILY_SPLIT.get(which) != source["split"]:
            raise ValueError("Full source is outside the qualified pre-origin banks")
        family = next((f for f in archive.get("families", []) if f["id"].startswith(which + "_")), archive)
        operator = next(op for op in family["operators"] if op["dt_s"] == source["dt_s"])
        matrix = sparse.load_npz(checked(operator["matrix"])).tocsr()
        if native_operator_digest(matrix) != operator["matrix"]["matrix_digest"]:
            raise ValueError("Full carrier source digest changed")
        state = read(checked(source["state"]))
        clock, cursor = state["clock_s"], state["research_cursor"]
        if clock >= CUTOFF or cursor != int(which[1:]) or not state["status"].startswith("READY"):
            raise ValueError("Native context is outside the accepted chronological scope")
        with (np.load(checked(source["map"]), allow_pickle=False) as mapping,
              np.load(checked(state["state"]), allow_pickle=False) as fields,
              np.load(checked(operator["goals"]), allow_pickle=False) as objective):
            raw, raw_d = mapping["free_raw"], mapping["D_raw"]
            if (not np.array_equal(raw_d, fields["field_D"]) or not np.array_equal(raw_d[:len(d_mesh)], d_mesh)
                    or len(raw) != matrix.shape[0]):
                raise ValueError("State and operator use different constrained mechanical addresses")
            u, q, d = fields["field_U"][raw], fields["field_Q"][raw], raw_d[raw]
            goals = objective["goals_free"].T.copy()
            interface = objective["interface_free"]
        xyz, exact_xyz = carrier_xyz(trace, raw, coordinates, matrix)
        factor, pivot, defects = factor_witness(matrix, operator)
        profiles = np.stack([legacy_pattern(xyz, raw, u, q, source["seed"], i) for i in range(document["direct_tasks"])])
        manufactured = profiles / np.sqrt(matrix.diagonal())
        probes = (matrix @ manufactured.T).T
        full_rhs = np.column_stack((goals.T, probes.T, profiles[:4].T))
        solutions = factor.solve(full_rhs)
        direct_stop = len(goals) + len(probes)
        rhs_norm = np.linalg.norm(full_rhs, axis=0)
        for _ in range(2):
            remainder = full_rhs - matrix @ solutions
            failing = np.flatnonzero(np.linalg.norm(remainder[:, :direct_stop], axis=0) > 1e-8 * rhs_norm[:direct_stop])
            if not len(failing):
                break
            trial = solutions[:, failing] + factor.solve(remainder[:, failing])
            improve = np.linalg.norm(full_rhs[:, failing] - matrix @ trial, axis=0) < np.linalg.norm(remainder[:, failing], axis=0)
            solutions[:, failing[improve]] = trial[:, improve]
        error = np.linalg.norm(matrix @ solutions - full_rhs, axis=0) / rhs_norm
        teacher_error = error[len(goals):direct_stop]
        if not np.isfinite(teacher_error).all() or np.max(teacher_error) > 1e-8:
            raise ValueError(f"Native compatible teacher failed original-A readback: {teacher_error.tolist()}")
        # Fix the two original ordering-anchored native interface directions.
        # Goal correctness is separately measured with G on original vectors.
        # Inexact dual solutions are never silently substituted as protected modes.
        protected_rows = np.unique(interface[[0, -1]])
        protected = np.zeros((len(raw), len(protected_rows)))
        protected[protected_rows, np.arange(len(protected_rows))] = 1.
        payload = output / f"{which}_{source['dt_s']}.npz"
        np.savez(payload, xyz=xyz, exact_xyz=exact_xyz, raw=raw, U=u, Q=q, D=d, goals=goals,
                 protected=protected, rhs=probes, reference=solutions[:, len(goals):direct_stop].T)
        evidence = payload.with_suffix(".json")
        put(evidence, dict(matrix=operator["matrix"], exact_factor=operator["source"],
                           original_residuals=teacher_error.tolist(), minimum_scaled_pivot=pivot,
                           goal_dual_diagnostics=error[:len(goals)].tolist(), protected_rows=protected_rows.tolist(),
                           additional_arbitrary_rhs_residuals=error[direct_stop:].tolist(),
                           additional_arbitrary_rhs_scope="Readback only; unused for teacher targets",
                           congruence_errors=defects, geometric_coordinates=int(exact_xyz.sum()),
                           algebraic_layout_coordinates=int((~exact_xyz).sum()), elapsed_s=perf_counter()-start))
        bound = CholeskyBinding(matrix_fingerprint(matrix), operator["source"]["RESTART_CHOLESKY.mat"]["sha256"],
                                source["bank"]["sha256"], sha(evidence), source["dt_s"], matrix.shape,
                                pivot, max(defects), 1e-11)
        records.append(dict(family=which, group=FAMILY_GROUP[which], split=source["split"], seed=source["seed"],
                            dt_s=source["dt_s"], clock_s=clock, tasks=source["tasks"], state=state["state"],
                            state_receipt=source["state"], matrix=operator["matrix"], cholesky=asdict(bound),
                            payload=dict(name=payload.name, sha256=sha(payload)),
                            evidence=dict(name=evidence.name, sha256=sha(evidence))))
        del factor
        print(which, source["dt_s"], matrix.shape[0], matrix.nnz, float(np.max(teacher_error)), flush=True)
    put(output / "BANK.json", dict(schema=SCHEMA, status="SCOPED_PASS", families=records,
                                   source_program=pin(program), cutoff_s=CUTOFF,
                                   original_carrier_not_modified=True, no_field_targets=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--augment", action="store_true", help="Extend a frozen P12 bank under the correction contract")
    args = cli.parse_args()
    (augment if args.augment else build)(args.program, args.output)
