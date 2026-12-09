"""Immutable FP64 shards and parent/stage lineage for the P12 HP bank."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from contextlib import contextmanager
import csv
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import json
import os
import re
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Callable

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.hp_checkpoint import CHECKPOINT_STEP, matches_selected_checkpoint
from scripts.amhf_p12.hp_shard_verification import ShardVerifier

STRICT_LIMIT = 1e-10
MODEL_STAGES = ("model_1", "model_2", "model_4", "model_8")
ADMISSION = {"STRICT_TEACHER", "RESIDUAL_ONLY", "NUMERICALLY_UNRESOLVED", "INVALID_PHYSICS"}


def _encode(data):
    return json.dumps(data, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _id(*values):
    return sha256(_encode(values)).hexdigest()


def _vector_sha(value):
    return sha256(memoryview(np.ascontiguousarray(value, dtype="<f8"))).hexdigest()


def _vector(value, shape):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError("An HP vector is outside its finite FP64 operator space")
    return value


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _ref(root, reference):
    name = reference["name"]
    path = (root / name).resolve()
    if Path(name).name != name or path.parent != root.resolve():
        raise ValueError("HP shard references must be local names")
    return bank.checked({"path": path, "sha256": reference["sha256"]})


def _atomic(root, prefix, suffix, write, *, name=None):
    """Publish a flushed file before any manifest can reference its contents."""
    temporary = None
    try:
        with NamedTemporaryFile(dir=root, suffix=".partial", delete=False) as out:
            temporary = Path(out.name)
            write(out)
            out.flush()
            os.fsync(out.fileno())
        digest = bank.sha(temporary)
        path = root / (name or f"{prefix}-{digest}{suffix}")
        if path.exists():
            if bank.sha(path) != digest:
                raise ValueError(f"Immutable HP object has different bytes: {path.name}")
        else:
            os.replace(temporary, path)
        return {"name": path.name, "sha256": digest}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _json(root, prefix, payload, *, name=None):
    return _atomic(root, prefix, ".json", lambda stream: stream.write(_encode(payload) + b"\n"), name=name)


def _npy(root, prefix, rows):
    data = np.stack(rows)
    reference = _atomic(root, prefix, ".npy", lambda stream: np.save(stream, data, allow_pickle=False))
    return dict(reference, shape=list(data.shape))


def _read_bound(root, reference):
    return bank.read(_ref(root, reference))


def _link_ref(source, target, reference):
    original = _ref(source, reference)
    destination = target / reference["name"]
    if destination.exists():
        if destination.resolve().parent != target.resolve() or not destination.samefile(original):
            _ref(target, reference)
    else:
        os.link(original, destination)


@contextmanager
def _exclusive(root):
    # A dead writer cannot leave a stale owner.
    with (root / "HP_WRITER.lock").open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if not handle.tell():
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@dataclass
class ParentCandidate:
    rhs: np.ndarray | None
    teacher: np.ndarray | None
    metadata: dict
    state_u: np.ndarray | None = field(default=None, kw_only=True)
    state_q: np.ndarray | None = field(default=None, kw_only=True)
    stages: dict | Callable[[], dict] | None = field(default=None, kw_only=True)


class _Mmaps:
    def __init__(self, root, limit=24):
        self.root, self.limit = root, limit
        self.open = OrderedDict()
        self.lock = RLock()
        self.verifier = ShardVerifier()

    def get(self, reference):
        key = (reference["name"], reference["sha256"], tuple(reference["shape"]))
        with self.lock:
            array = self.verifier.get(self.root, reference, self.open.get(key))
            if getattr(array, "_hp_shard_pin", None) is None:
                # The portable path is a private snapshot. Do not retain it in
                # the mmap LRU, since it is reverified on every access.
                self.open.pop(key, None)
                return array
            self.open[key] = array
            self.open.move_to_end(key)
            if len(self.open) > self.limit:
                self.open.popitem(last=False)
            return array


class _Directions:
    """Compare sketches in the same context, then verify candidates in full space."""

    def __init__(self, scale):
        self.scale = scale
        rng = np.random.default_rng(81471)
        self.buckets = rng.integers(96, size=len(scale))
        self.signs = rng.choice([-1., 1.], size=len(scale))
        self.exact = {}
        self.bands = defaultdict(list)
        self.gram = np.zeros((96, 96))

    def sketch(self, rhs):
        value = rhs * self.scale
        length = np.linalg.norm(value)
        if not np.isfinite(length) or length <= 0:
            raise ValueError("A nonzero load is required for scaled direction indexing")
        value /= length
        sketch = np.bincount(self.buckets, weights=value * self.signs, minlength=96)
        return value, sketch

    def _keys(self, context, sketch):
        for band, bits in enumerate(np.split(sketch >= 0, 8)):
            key = int.from_bytes(np.packbits(bits).tobytes(), "big") >> 4
            yield context, band, min(key, key ^ 4095)

    def equivalent(self, context, rhs_sha, value, sketch, lookup):
        exact = self.exact.get((context, rhs_sha))
        if exact is not None:
            return exact, "EXACT_RHS"
        near = set()
        for key in self._keys(context, sketch):
            near.update(self.bands[key])
        for parent_id in sorted(near):
            other = lookup(parent_id, sketch)
            if other is None:
                continue
            scaled = other * self.scale
            cosine = abs(float(np.dot(value, scaled) / np.linalg.norm(scaled)))
            if cosine >= 1. - 1e-8:
                return parent_id, "SCALE_OR_NEAR_COLLINEAR"
        return None, None

    def add(self, context, rhs_sha, parent_id, sketch):
        self.exact[context, rhs_sha] = parent_id
        for key in self._keys(context, sketch):
            self.bands[key].append(parent_id)
        self.gram += np.outer(sketch, sketch)

    def effective_rank(self):
        spectrum = np.maximum(np.linalg.eigvalsh(self.gram), 0.)
        power = float(np.dot(spectrum, spectrum))
        return float(spectrum.sum() ** 2 / power) if power else 0.


def _allowed_row(source):
    name = source["family"]
    if (bank.FAMILY_SPLIT.get(name) != "train" or source["split"] != "train"
            or bank.FAMILY_GROUP.get(name) != source["group"]
            or not 0 <= source["clock_s"] < bank.CUTOFF or source["dt_s"] <= 0
            or not _digest(source["matrix"]["matrix_digest"]) or not _digest(source["state"]["sha256"])):
        raise ValueError("HP generation is restricted to registered pre-origin TRAIN families")
    related = source.get("related_physical_state")
    if related is not None and (bank.FAMILY_SPLIT.get(related["family"]) != "train"
                                or bank.FAMILY_GROUP.get(related["family"]) != source["group"]
                                or not 0 <= related["clock_s"] < bank.CUTOFF):
        raise ValueError("HP related physical state is outside its TRAIN lineage")


def _operator_id(row):
    return _id(row["group"], row["family"], row["state"]["sha256"], row["dt_s"],
               row["matrix"]["matrix_digest"])


def _arithmetic_flags(reference):
    if reference is None:
        return {}
    result = {}
    with bank.checked(reference).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["compensated_below_threshold"] == "True":
                continue
            original = float(row["original_fp64_relative"])
            compensated = float(row["compensated_full_relative"])
            index = int(row["v3_parent_index"])
            key = row["family"], int(row["dt_s"]), row["operator_digest"], index
            if (row["compensated_below_threshold"] != "False" or row["original_fp64_pass"] != "True"
                    or row["formal_teacher_status"] != "STRICT_TEACHER"
                    or not _digest(key[2]) or index < 0 or not 0 <= original < STRICT_LIMIT
                    or not np.isfinite(compensated) or compensated < STRICT_LIMIT or key in result):
                raise ValueError("Arithmetic holdback does not contain a unique verified FP64 diagnostic key")
            result[key] = dict(original_fp64_relative=original, compensated_full_relative=compensated)
    return result


def _arithmetic_match(operator, parent, flags):
    if not parent.get("recovery_receipt") or parent.get("arithmetic_robustness") != "DIAGNOSTIC_PENDING":
        return None
    key = operator["family"], operator["dt_s"], operator["matrix"]["matrix_digest"], parent.get("archive_parent_index")
    return flags.get(key)


def _stage_certificate(matrix, b, dstar, iterate):
    residual, target = bank.residual_pair(matrix, b, dstar, iterate)
    bnorm = float(np.linalg.norm(b))
    rnorm = float(np.linalg.norm(residual))
    tnorm = float(np.linalg.norm(target))
    closure = float(np.linalg.norm(residual - matrix @ target))
    stage_relative = closure / rnorm if rnorm > 0 else None
    resolved = bool(np.isfinite([bnorm, rnorm, tnorm, closure]).all() and bnorm > 0 and
                    rnorm > 0 and tnorm > 0 and stage_relative is not None and stage_relative < STRICT_LIMIT)
    return dict(parent_rhs_norm=bnorm, stage_rhs_norm=rnorm, correction_norm=tnorm,
                original_closure_absolute=closure, original_closure_parent_relative=closure / bnorm,
                original_closure_stage_relative=stage_relative, resolved=resolved)


def _stage_rows(matrix, b, dstar, parent_id, stages):
    if callable(stages):
        stages = stages()
    seen = {}
    for stage, item in (stages or {}).items():
        if isinstance(stage, bool) or stage not in (*bank.SOLVER_STAGES, *MODEL_STAGES):
            raise ValueError(f"Unsupported HP stage {stage!r}")
        iterate, details = item if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], dict) else (item, {})
        iterate = _vector(iterate, b.shape).copy()
        if stage in MODEL_STAGES and (not matches_selected_checkpoint(details.get("checkpoint_sha256"))
                                      or details.get("checkpoint_step") != CHECKPOINT_STEP):
            raise ValueError("HP learned stages require the exact frozen selected checkpoint")
        proof = _stage_certificate(matrix, b, dstar, iterate)
        stage_id, iterate_sha = _id(parent_id, stage), _vector_sha(iterate)
        row = dict(parent_id=parent_id, stage=stage, stage_id=stage_id,
                   iterate_sha256=iterate_sha, certificate=proof, details=details)
        if stage in MODEL_STAGES:
            row["layer"] = "HARD"
        if proof["resolved"]:
            previous = seen.setdefault(iterate_sha, stage_id)
            if previous != stage_id:
                row.update(duplicate_of=previous)
        yield row, iterate


class HPBankWriter:
    """Serial, restartable publisher. Each operator and append has its own receipt."""

    def __init__(self, output, source_bank, *, configuration, shard_rows=16):
        self.root = Path(output).resolve()
        self.source = Path(source_bank).resolve()
        self.configuration = configuration
        self.shard_rows = int(shard_rows)
        if not 1 <= self.shard_rows <= 64:
            raise ValueError("HP shards must hold 1 to 64 rows")
        self.lock = None

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = _exclusive(self.root)
        self.lock.__enter__()
        try:
            binding = dict(schema=bank.HP_SCHEMA, source=bank.pin(self.source), configuration=self.configuration,
                           shard_rows=self.shard_rows)
            _json(self.root, "binding", binding, name="HP_BINDING.json")
        except BaseException:
            self.lock.__exit__(None, None, None)
            self.lock = None
            raise
        return self

    def __exit__(self, *exc):
        self.lock.__exit__(*exc)
        self.lock = None

    def _writeable(self):
        if self.lock is None or (self.root / "BANK.json").exists():
            raise ValueError("HP publication requires an active writer and an unpublished bank")

    def committed_family(self, source_row):
        _allowed_row(source_row)
        operator = _operator_id(source_row)
        path = self.root / f"HP_OPERATOR-{operator}.json"
        if path.exists():
            receipt = bank.read(path)
            if receipt["operator_id"] != operator:
                raise ValueError("HP operator receipt changed its physical binding")
            return receipt
        return None

    def _source(self, row, manifest):
        receipt = bank.pin(manifest)
        document = bank.read(manifest)
        bank.validate_split(document)
        if not any(other == row for other in document["families"] if other["split"] == "train"):
            raise ValueError("HP writer requires the exact source TRAIN row in its bound bank")
        protected = {foreign["state"]["sha256"] for foreign in document["families"] if foreign["split"] != "train"}
        protected.update(state for foreign in document["families"] if foreign["split"] != "train"
                         for state in foreign.get("predictor_state_sha256", ()))
        return receipt, protected

    def commit_family(self, source_row, candidates, *, source_bank=None):
        self._writeable()
        _allowed_row(source_row)
        manifest = self.source if source_bank is None else Path(source_bank).resolve()
        source_ref, protected = self._source(source_row, manifest)
        if manifest != self.source:
            protected.update(foreign["state"]["sha256"] for foreign in bank.read(self.source)["families"]
                             if foreign["split"] != "train")
        previous = self.committed_family(source_row)
        if previous is not None:
            if previous["source_bank"] != source_ref:
                raise ValueError("HP operator resume changed its pinned source bank")
            return previous
        op = _operator_id(source_row)
        prior_shards = set(self.root.glob(f"HP_SHARD-{op}-*.json"))
        matrix = sparse.load_npz(bank.checked(source_row["matrix"])).tocsr()
        if bank.native_operator_digest(matrix) != source_row["matrix"]["matrix_digest"]:
            raise ValueError("Original HP operator digest changed")
        if np.any(matrix.diagonal() <= 0):
            raise ValueError("HP direction scaling requires a positive diagonal")
        widths = (matrix.shape[0],)
        directions = _Directions(1. / np.sqrt(matrix.diagonal()))
        maps = _Mmaps(self.root)
        existing, staged, state_pins = {}, {}, {}
        pieces, pending = [], []
        completed = 0

        payload_path = _ref(manifest.parent, source_row["payload"])
        with np.load(payload_path, allow_pickle=False) as data:
            static = {key: data[key] for key in data.files if key not in bank.STREAMED_ARRAYS}
        payload = _atomic(self.root, "payload", ".npz", lambda out: np.savez(out, **static))

        legacy_proof = None
        legacy_rows = source_row.get("array_shards", {})
        if legacy_rows and source_row.get("evidence"):
            proof_path = _ref(manifest.parent, source_row["evidence"])
            legacy_proof = bank.read(proof_path).get("predictor_rows", ())

        def get_candidate(parent_id, probe):
            row, value = staged.get(parent_id, (None, None))
            if row is None:
                row, shard = existing[parent_id]
                value = None
            other = np.asarray(row["direction_sketch"])
            if np.linalg.norm(probe - other) > 0.1 and np.linalg.norm(probe + other) > 0.1:
                return None
            return value if value is not None else maps.get(shard["rhs"])[row["vector_row"]]

        def flush():
            nonlocal completed
            rows, rhs, teachers, stages, stage_vectors, states, state_vectors = ([] for _ in range(7))
            diagnostic_rhs = []
            for row, b, dstar, stage_items, state in pending:
                rows.append(row)
                if dstar is None:
                    if row["status"] == "RESIDUAL_ONLY" and b is not None:
                        row["diagnostic_rhs_row"] = len(diagnostic_rhs)
                        diagnostic_rhs.append(b)
                    continue
                row["vector_row"] = len(rhs)
                rhs.append(b)
                teachers.append(dstar)
                if state is not None:
                    state_slot, u, q = state
                    states.append({"state_slot": state_slot, "vector_row": len(state_vectors)})
                    state_vectors.append((u, q))
                for stage, iterate in stage_items:
                    if _materialize(stage):
                        stage["vector_row"] = len(stage_vectors)
                        stage_vectors.append(iterate)
                    stages.append(stage)
            references = {}
            if rhs:
                references["rhs"] = _npy(self.root, "rhs", rhs)
                references["teacher"] = _npy(self.root, "teacher", teachers)
            if state_vectors:
                references["u"] = _npy(self.root, "state-u", [u for u, _ in state_vectors])
                references["q"] = _npy(self.root, "state-q", [q for _, q in state_vectors])
            if stage_vectors:
                references["iterate"] = _npy(self.root, "iterate", stage_vectors)
            if diagnostic_rhs:
                references["diagnostic_rhs"] = _npy(self.root, "diagnostic-rhs", diagnostic_rhs)
            piece = dict(schema="vkm.amhf.hp-operator-shard/1", operator_id=op,
                         candidate_start=completed, parents=rows, stages=stages, states=states, arrays=references)
            ref = _json(self.root, "operator-shard", piece,
                        name=f"HP_SHARD-{op}-{len(pieces):06d}.json")
            pieces.append(ref)
            completed += len(pending)
            for row in rows:
                if "vector_row" in row:
                    existing[row["parent_id"]] = (row, references)
            pending.clear()
            staged.clear()

        for candidate in candidates:
            metadata = dict(candidate.metadata)
            status = metadata.get("status")
            if status not in ADMISSION:
                raise ValueError("Unknown HP teacher admission status")
            if not isinstance(metadata.get("origin"), str) or not isinstance(metadata.get("certificate"), dict):
                raise ValueError("HP admission requires explicit origin and numerical certificate")
            state_sha = metadata.get("state_sha256", source_row["state"]["sha256"])
            clock_s = metadata.get("clock_s", source_row["clock_s"])
            if not _digest(state_sha) or state_sha in protected or not 0 <= clock_s < bank.CUTOFF:
                raise ValueError("HP parent requires a pinned causal pre-origin state")
            if status == "STRICT_TEACHER" and metadata.get("layer", "CORE") not in {"CORE", "EXTENDED", "HARD"}:
                raise ValueError("Strict HP parents must declare a supported supervised layer")
            source_family = metadata.get("family", source_row["family"])
            if (bank.FAMILY_SPLIT.get(source_family) != "train"
                    or bank.FAMILY_GROUP.get(source_family) != source_row["group"]):
                raise ValueError("HP parent state crosses an operator-family split")
            row = dict(metadata, status=status, state_sha256=state_sha, clock_s=clock_s,
                       lineage=source_row["group"], operator_sha256=source_row["matrix"]["matrix_digest"],
                       dt_s=source_row["dt_s"], carrier=source_row["family"], split="train",
                       complexity=metadata.get("complexity", "unspecified"),
                       direction=metadata.get("direction", "unspecified"))
            rhs = teacher = state = None
            stage_items = ()
            if candidate.rhs is not None:
                rhs = _vector(candidate.rhs, widths).copy()
                rhs_sha = _vector_sha(rhs)
                row["rhs_sha256"] = rhs_sha
            if status == "STRICT_TEACHER":
                if rhs is None or candidate.teacher is None:
                    raise ValueError("A supervised HP parent requires native RHS and target")
                dstar = _vector(candidate.teacher, widths).copy()
                bnorm = float(np.linalg.norm(rhs))
                if not np.isfinite(bnorm) or bnorm <= 0:
                    raise ValueError("A supervised HP parent requires finite positive original RHS norm")
                original_abs = float(np.linalg.norm(rhs - matrix @ dstar))
                original_rel = original_abs / bnorm
                if not np.isfinite(original_rel) or original_rel >= STRICT_LIMIT:
                    raise ValueError("An HP parent marked STRICT_TEACHER failed original operator readback")
                row["readback"] = dict(rhs_norm=bnorm, original_absolute=original_abs, original_relative=original_rel)
                context = (source_row["group"], state_sha)
                vector, sketch = directions.sketch(rhs)
                duplicate, reason = directions.equivalent(context, rhs_sha, vector, sketch, get_candidate)
                if duplicate:
                    row.update(storage_status="DUPLICATE", duplicate_of=duplicate, duplicate_reason=reason)
                else:
                    parent_id = _id(op, state_sha, rhs_sha)
                    row.update(parent_id=parent_id, teacher_sha256=_vector_sha(dstar),
                               direction_sketch=sketch.tolist())
                    directions.add(context, rhs_sha, parent_id, sketch)
                    staged[parent_id] = (row, rhs)
                    teacher = dstar
                    if candidate.state_u is not None or candidate.state_q is not None:
                        if candidate.state_u is None or candidate.state_q is None:
                            raise ValueError("HP context needs the causal U/Q pair")
                        u = _vector(candidate.state_u, widths).copy()
                        q = _vector(candidate.state_q, widths).copy()
                        state_slot = _id(op, state_sha)
                        field_hashes = (_vector_sha(u), _vector_sha(q))
                        if state_slot not in state_pins:
                            state = state_slot, u, q
                            state_pins[state_slot] = field_hashes
                        elif state_pins[state_slot] != field_hashes:
                            raise ValueError("A causal state SHA was bound to inconsistent U/Q fields")
                        row["state_slot"] = state_slot
                    elif "v3_parent_index" in metadata:
                        index = metadata["v3_parent_index"]
                        if (type(index) is not int or legacy_proof is None or not 0 <= index < len(legacy_proof)
                                or legacy_proof[index]["native_state"]["sha256"] != state_sha):
                            raise ValueError("Legacy predictor index does not bind to the same causal state")
                        row["legacy_predictor_index"] = index
                    elif state_sha != source_row["state"]["sha256"]:
                        raise ValueError("A nondefault physical state needs pinned U/Q or a legacy predictor binding")
                    stage_items = tuple(_stage_rows(matrix, rhs, dstar, parent_id, candidate.stages))
            candidate_id = _id(op, completed + len(pending), state_sha, metadata,
                               row.get("rhs_sha256"), row.get("teacher_sha256"),
                               [stage["iterate_sha256"] for stage, _ in stage_items])
            row["candidate_id"] = candidate_id
            pending.append((row, rhs, teacher, stage_items, state))
            if len(pending) >= self.shard_rows:
                flush()
        if pending:
            flush()
        if not prior_shards <= {self.root / reference["name"] for reference in pieces}:
            raise ValueError("Resumed HP parent stream ended before an existing checkpoint")

        bound = dict(source_row)
        for key in ("array_shards", "teacher_summary", "evidence", "predictor_state_sha256", "tasks"):
            bound.pop(key, None)
        bound.update(payload=payload, operator_id=op, original_tasks=0, spectral_tasks=0,
                     parent_tasks=len(existing), solver_stages=bank.SOLVER_STAGES,
                     legacy_predictor_shards={key: dict(legacy_rows[key], root=str(manifest.parent))
                                               for key in ("predictor_u", "predictor_q") if key in legacy_rows},
                     hp_shards=pieces, hp_stage_appends=[])
        receipt = dict(operator_id=op, source_bank=source_ref, row=bound, candidates=completed,
                       rank_sketch_96=directions.effective_rank())
        _json(self.root, "operator", receipt, name=f"HP_OPERATOR-{op}.json")
        return receipt

    def append_stages(self, source_row, items, *, append_id="frozen"):
        self._writeable()
        receipt = self.committed_family(source_row)
        if receipt is None:
            raise ValueError("HP stage append requires a committed parent operator")
        if re.fullmatch(r"[a-z0-9_-]+", append_id) is None:
            raise ValueError("HP stage append ID must be portable")
        op = receipt["operator_id"]
        append_receipt = f"HP_APPEND-{op}-{append_id}.json"
        if (self.root / append_receipt).exists():
            result = bank.read(self.root / append_receipt)
            for reference in result["references"]:
                _read_bound(self.root, reference)
            return result
        prior_shards = set(self.root.glob(f"HP_STAGE_SHARD-{op}-{append_id}-*.json"))
        data = HPFamilyData(self.root, self._bound_row(receipt))
        row = receipt["row"]
        matrix = sparse.load_npz(bank.checked(row["matrix"])).tocsr()
        if bank.native_operator_digest(matrix) != row["matrix"]["matrix_digest"]:
            raise ValueError("HP model stage append original operator digest changed")
        seen = set(data.stage_ids)
        stage_vectors = dict(data.stage_directions)
        pending, pieces = [], []

        def flush():
            rows, values = [], []
            for entry, iterate in pending:
                if _materialize(entry):
                    entry["vector_row"] = len(values)
                    values.append(iterate)
                rows.append(entry)
            arrays = {"iterate": _npy(self.root, "iterate", values)} if values else {}
            piece = dict(operator_id=op, stages=rows, arrays=arrays)
            ref = _json(self.root, "stage-shard", piece,
                        name=f"HP_STAGE_SHARD-{op}-{append_id}-{len(pieces):06d}.json")
            pieces.append(ref)
            pending.clear()

        for parent_id, stages in items:
            b, teacher = data.sample_parent(data.parent_by_id[parent_id])
            for entry, iterate in _stage_rows(matrix, b, teacher, parent_id, stages):
                if entry["stage_id"] in seen:
                    raise ValueError("A parent stage recipe cannot be appended more than once")
                seen.add(entry["stage_id"])
                if entry["certificate"]["resolved"]:
                    key = (entry["parent_id"], entry["iterate_sha256"])
                    previous = stage_vectors.setdefault(key, entry["stage_id"])
                    if previous != entry["stage_id"]:
                        entry["duplicate_of"] = previous
                pending.append((entry, iterate))
                if len(pending) >= self.shard_rows:
                    flush()
        if pending:
            flush()
        if not prior_shards <= {self.root / reference["name"] for reference in pieces}:
            raise ValueError("Resumed HP stage stream ended before an existing checkpoint")
        result = dict(operator_id=op, append_id=append_id, references=pieces)
        _json(self.root, "append", result, name=append_receipt)
        return result

    def import_operator(self, source_output, source_row, *, stage_refs=None):
        """Publish an independently committed operator by same-volume immutable links."""
        self._writeable()
        _allowed_row(source_row)
        source = Path(source_output).resolve()
        binding = bank.read(source / "HP_BINDING.json")
        if (binding["schema"] != bank.HP_SCHEMA or binding["source"] != bank.pin(self.source)
                or binding["configuration"] != json.loads(_encode(self.configuration))):
            raise ValueError("An imported HP operator must share the exact campaign configuration")
        operator = _operator_id(source_row)
        name = f"HP_OPERATOR-{operator}.json"
        receipt_path = source / name
        receipt = bank.read(receipt_path)
        receipt_ref = {"name": name, "sha256": bank.sha(receipt_path)}
        if receipt["operator_id"] != operator or _operator_id(receipt["row"]) != operator:
            raise ValueError("Imported HP receipt does not bind to the requested operator")
        if (self.root / name).exists():
            _ref(self.root, receipt_ref)
        _link_ref(source, self.root, receipt["row"]["payload"])

        def link_shard(reference):
            shard = _read_bound(source, reference)
            if shard["operator_id"] != operator:
                raise ValueError("Imported HP shard belongs to another operator")
            for vector_ref in shard["arrays"].values():
                _link_ref(source, self.root, vector_ref)
            _link_ref(source, self.root, reference)

        for reference in receipt["row"]["hp_shards"]:
            link_shard(reference)
        remaining = ({(record["name"], record["sha256"]) for record in stage_refs}
                     if stage_refs is not None else None)
        for path in sorted(source.glob(f"HP_APPEND-{operator}-*.json")):
            item = bank.read(path)
            if item["operator_id"] != operator:
                raise ValueError("Imported HP append belongs to another operator")
            if remaining is not None:
                references = {(record["name"], record["sha256"]) for record in item["references"]}
                if not references or not references <= remaining:
                    continue
                remaining.difference_update(references)
            for reference in item["references"]:
                link_shard(reference)
            _link_ref(source, self.root, {"name": path.name, "sha256": bank.sha(path)})
        if remaining:
            raise ValueError("Pinned HP snapshot stage references are missing from the source")
        _link_ref(source, self.root, receipt_ref)
        return receipt

    def _bound_row(self, receipt, layers=None, arithmetic_flags=None):
        op = receipt["operator_id"]
        stage_refs = []
        for path in sorted(self.root.glob(f"HP_APPEND-{op}-*.json")):
            item = bank.read(path)
            if item["operator_id"] != op:
                raise ValueError("HP append references another operator")
            stage_refs.extend(item["references"])
        row = dict(receipt["row"], hp_stage_appends=stage_refs, hp_layer_policy="STAGE_AWARE")
        if layers is not None:
            row["hp_layers"] = list(layers)
        if arithmetic_flags:
            holdback = []
            for reference in row["hp_shards"]:
                shard = _read_bound(self.root, reference)
                holdback.extend(parent["parent_id"] for parent in shard["parents"]
                                if "vector_row" in parent and _arithmetic_match(row, parent, arithmetic_flags))
            if holdback:
                row["excluded_parent_ids"] = sorted(holdback)
        if layers is not None or "excluded_parent_ids" in row:
            row["source_parent_tasks"] = row.pop("parent_tasks")
        dataset = HPFamilyData(self.root, row)
        row.update(tasks=len(dataset.recipes), parent_tasks=len(dataset.parents),
                   predictor_state_sha256=sorted({parent["state_sha256"] for parent, _ in dataset.parents}),
                   stage_certificates=dict(qualified=dataset.qualified, rejected=dataset.rejected,
                                           aliases=dataset.aliases),
                   direction_effective_rank_sketch=receipt["rank_sketch_96"])
        return row

    def _manifest(self, layers=None, arithmetic_diagnostics=None):
        source = bank.pin(self.source)
        arithmetic_flags = _arithmetic_flags(arithmetic_diagnostics)
        commits = [bank.read(path) for path in sorted(self.root.glob("HP_OPERATOR-*.json"))]
        rows = [self._bound_row(receipt, layers, arithmetic_flags) for receipt in commits]
        held_back = sum(len(row.get("excluded_parent_ids", ())) for row in rows)
        operator_receipts = [{"name": path.name, "sha256": bank.sha(path)}
                             for path in sorted(self.root.glob("HP_OPERATOR-*.json"))]
        rows = [row for row in rows if row["parent_tasks"]]
        manifest = dict(schema=bank.HP_SCHEMA, status="DATA_ONLY", cutoff_s=bank.CUTOFF, previous_bank=source,
                        configuration=self.configuration, families=rows, no_field_targets=True,
                        operator_receipts=operator_receipts, selected_layers=layers,
                        operator_variants=len({row["matrix"]["matrix_digest"] for row in rows}),
                        training_parent_groups=sorted({row["group"] for row in rows}),
                        total_train_tasks=sum(row["tasks"] for row in rows),
                        supervised_recipes=sum(row["stage_certificates"]["qualified"] for row in rows),
                        parent_tasks=sum(row["parent_tasks"] for row in rows),
                        split_manifest=dict(train=[row["operator_id"] for row in rows],
                                            development=[], independent=[], protected=["B08", "B20", "B23"]))
        manifest["diagnostic_index"] = self._diagnostics(commits, arithmetic_flags)
        if arithmetic_diagnostics is not None:
            manifest["arithmetic_holdback"] = dict(source=arithmetic_diagnostics, flagged_csv_rows=len(arithmetic_flags),
                                                   excluded_strict_parents=held_back)
        bank.validate_split(manifest)
        return manifest

    def _diagnostics(self, commits, arithmetic_flags):
        index = []
        for receipt in commits:
            for reference in receipt["row"]["hp_shards"]:
                shard = _read_bound(self.root, reference)
                for row in shard["parents"]:
                    arithmetic = _arithmetic_match(receipt["row"], row, arithmetic_flags)
                    if "vector_row" in row and arithmetic is None:
                        continue
                    entry = dict(candidate_id=row["candidate_id"], operator_id=receipt["operator_id"],
                                 source_shard=reference, admission=row["status"],
                                 reason=row.get("duplicate_reason", row.get("reason")),
                                 supervised_target_available=False, eligible_for_training=False)
                    if "diagnostic_rhs_row" in row:
                        entry.update(rhs=shard["arrays"]["diagnostic_rhs"], rhs_row=row["diagnostic_rhs_row"])
                    if arithmetic is not None:
                        entry.update(arithmetic=arithmetic, reason="COMPENSATED_GE_STRICT_THRESHOLD")
                        if "vector_row" in row:
                            entry.update(parent_id=row["parent_id"], rhs=shard["arrays"]["rhs"], rhs_row=row["vector_row"])
                    index.append(entry)
        residual = [entry for entry in index if entry["admission"] == "RESIDUAL_ONLY"]
        return dict(exclusions=_json(self.root, "HP_EXCLUSIONS", index),
                    residual_only=_json(self.root, "HP_RESIDUAL_ONLY", residual))

    def snapshot(self, *, layers=None, arithmetic_diagnostics=None):
        """Write an immutable manifest view without copying any parent/stage shards."""
        self._writeable()
        layers = tuple(layers) if layers is not None else None
        if layers is not None and (not layers or not set(layers) <= {"CORE", "EXTENDED", "HARD"}):
            raise ValueError("HP views must select supported supervised layers")
        manifest = self._manifest(layers, arithmetic_diagnostics)
        if not manifest["parent_tasks"]:
            raise ValueError("HP snapshot contains no strict parent")
        return self.root / _json(self.root, "HP_SNAPSHOT", manifest)["name"]

    def finish(self, *, arithmetic_diagnostics=None):
        self._writeable()
        manifest = self._manifest(arithmetic_diagnostics=arithmetic_diagnostics)
        if not manifest["parent_tasks"]:
            raise ValueError("HP bank contains no strict parent")
        return self.root / _json(self.root, "bank", manifest, name="BANK.json")["name"]


def _materialize(stage):
    return stage["certificate"]["resolved"] and "duplicate_of" not in stage and (
        stage["stage"] in MODEL_STAGES or stage["details"].get("materialize", True))


class HPFamilyData:
    """Read only the requested FP64 rows; the index contains metadata and byte pins."""

    def __init__(self, root, row):
        self.root, self.row = Path(root), row
        self.maps = _Mmaps(self.root)
        self.legacy_maps = {}
        self.states, self.parents, self.parent_by_id = {}, [], {}
        self.stage_ids = set()
        self.stage_directions = {}
        self.qualified = self.rejected = self.aliases = 0
        stages = defaultdict(list)
        parents, stage_rows = {}, []
        excluded = set(row.get("excluded_parent_ids", ()))
        layers = set(row["hp_layers"]) if "hp_layers" in row else None
        stage_aware = row.get("hp_layer_policy") == "STAGE_AWARE"
        for reference in (*row["hp_shards"], *row["hp_stage_appends"]):
            shard = _read_bound(self.root, reference)
            if shard["operator_id"] != row["operator_id"]:
                raise ValueError("HP shard has a different physical operator binding")
            arrays = shard["arrays"]
            for parent in shard.get("parents", ()):
                if "vector_row" not in parent:
                    continue
                parent_id = parent["parent_id"]
                if (parent["status"] != "STRICT_TEACHER" or parent["split"] != "train"
                        or parent["operator_sha256"] != row["matrix"]["matrix_digest"]
                        or parent["lineage"] != row["group"] or parent["dt_s"] != row["dt_s"]
                        or not 0 <= parent["clock_s"] < bank.CUTOFF
                        or parent_id in parents):
                    raise ValueError("HP parent is duplicated or outside strict original provenance")
                parents[parent_id] = parent, arrays
            for state in shard.get("states", ()):
                slot = state["state_slot"]
                if slot in self.states:
                    raise ValueError("Duplicated HP causal context")
                self.states[slot] = (state["vector_row"], arrays)
            stage_rows.extend((stage, arrays) for stage in shard["stages"])
        all_stages = set()
        for stage, arrays in stage_rows:
            stage_id, parent_id = stage["stage_id"], stage["parent_id"]
            if stage_id in all_stages or parent_id not in parents:
                raise ValueError("HP stage does not reference a unique strict parent")
            all_stages.add(stage_id)
            parent_layer = parents[parent_id][0].get("layer", "CORE")
            view_layer = _stage_layer(stage, parent_layer) if stage_aware else parent_layer
            if parent_id in excluded or layers is not None and view_layer not in layers:
                continue
            self.stage_ids.add(stage_id)
            if stage["certificate"]["resolved"]:
                if "duplicate_of" in stage:
                    self.aliases += 1
                    continue
                self.stage_directions[parent_id, stage["iterate_sha256"]] = stage_id
                self.qualified += 1
                stages[parent_id].append((stage, arrays))
            else:
                self.rejected += 1
        for parent_id, (parent, arrays) in parents.items():
            if parent_id in excluded:
                continue
            if layers is None or parent.get("layer", "CORE") in layers or parent_id in stages:
                self.parent_by_id[parent_id] = len(self.parents)
                self.parents.append((parent, arrays))
        self.recipes = [(idx, None, None) for idx in range(len(self.parents))]
        for idx, (parent, _) in enumerate(self.parents):
            self.recipes.extend((idx, item, arrays) for item, arrays in stages[parent["parent_id"]])
        if "tasks" in row and row["tasks"] != len(self.recipes):
            raise ValueError("HP recipe count changed after commit")
        if "parent_tasks" in row and len(self.parents) != row["parent_tasks"]:
            raise ValueError("HP parent count changed after commit")
        if "source_parent_tasks" in row and len(parents) != row["source_parent_tasks"]:
            raise ValueError("HP view changed its source parent count")

    def recipe(self, index):
        if not 0 <= index < len(self.recipes):
            raise IndexError("HP recipe index outside its bound native family")
        return self.recipes[index]

    def sample_parent(self, index):
        parent, arrays = self.parents[index]
        slot = parent["vector_row"]
        return self.maps.get(arrays["rhs"])[slot].copy(), self.maps.get(arrays["teacher"])[slot].copy()

    def sample_state(self, index):
        parent, _ = self.parents[index]
        slot = parent.get("state_slot")
        if slot is not None:
            offset, arrays = self.states[slot]
            return self.maps.get(arrays["u"])[offset].copy(), self.maps.get(arrays["q"])[offset].copy()
        if "legacy_predictor_index" in parent:
            offset = parent["legacy_predictor_index"]
            fields = []
            for key in ("predictor_u", "predictor_q"):
                ref = self.row["legacy_predictor_shards"][key]
                mmap = self.legacy_maps.setdefault(ref["root"], _Mmaps(Path(ref["root"]), limit=2))
                fields.append(mmap.get(ref)[offset].copy())
            return tuple(fields)
        return None

    def metadata(self, index):
        parent_index, stage, _ = self.recipe(index)
        parent, _ = self.parents[parent_index]
        fields = ("lineage", "operator_sha256", "dt_s", "carrier", "split", "origin", "complexity", "direction",
                  "parent_id", "state_sha256", "clock_s", "certificate", "readback")
        return dict({name: parent[name] for name in fields},
                    layer=_stage_layer(stage, parent.get("layer", "CORE")),
                    eligible_for_training=stage is not None,
                    stage=None if stage is None else stage["stage"],
                    stage_id=None if stage is None else stage["stage_id"],
                    stage_certificate=None if stage is None else stage["certificate"],
                    recipe_id=_id(parent["parent_id"], None if stage is None else stage["stage_id"]))

    def stage_iterate(self, index):
        _, stage, arrays = self.recipe(index)
        return None if stage is None or "vector_row" not in stage else self.maps.get(arrays["iterate"])[stage["vector_row"]].copy()


def _stage_layer(stage, parent_layer):
    return "HARD" if stage is not None and stage["stage"] in MODEL_STAGES else parent_layer


def classical_stage_trajectory(batch, rhs):
    """Run one legacy-equivalent FP64 CG trajectory and capture its four checkpoints."""
    from vkm_world.representations.world0.forecast_learning import best_residual_line

    _, _, (seed, pcg) = batch._host_workset()
    mechanics = seed.mechanics
    protected, remaining = mechanics.complement_rhs(rhs)
    global_trial = seed.global_action(rhs, operator_sha256=seed.operator_sha256)
    local_trial = protected + mechanics.local_precondition(remaining)
    anchor = seed(rhs, operator_sha256=seed.operator_sha256)
    iterations = (4, 12, 24, 48)
    captured = {}
    count = 0

    def checkpoint(value):
        nonlocal count
        count += 1
        if count in iterations:
            captured[count], _ = mechanics.complement_rhs(rhs, value / pcg.scale)

    last, info = cg(pcg.matrix, rhs / pcg.scale, x0=anchor * pcg.scale,
                    M=pcg.preconditioner, rtol=2e-12, atol=0., maxiter=48, callback=checkpoint)
    if info < 0 or not np.isfinite(last).all():
        raise ValueError("HP shared PCG did not produce finite compatible snapshots")
    last, _ = mechanics.complement_rhs(rhs, last / pcg.scale)
    projected_global, _ = mechanics.complement_rhs(rhs, global_trial)
    projected_local, _ = mechanics.complement_rhs(rhs, local_trial)
    return {
        "protected": protected,
        "global": best_residual_line(mechanics.decoder.matrix, rhs, protected, projected_global - protected),
        "local": best_residual_line(mechanics.decoder.matrix, rhs, protected, projected_local - protected),
        0: anchor,
        **{stage: captured.get(stage, last) for stage in iterations},
    }
