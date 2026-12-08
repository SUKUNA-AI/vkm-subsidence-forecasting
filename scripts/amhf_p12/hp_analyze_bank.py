"""Compare immutable TRAIN bank metadata and numerical readback for AMHF HP."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import csv
import json
import math
import re

import numpy as np


HP_SCHEMA = "vkm.amhf.p12.full-native-bank/4"
STRICT_LIMIT = 1e-10
PROTECTED = {"B08", "B20", "B23"}
STAGES = ("protected", "global", "local", "0", "4", "12", "24", "48",
          "model_1", "model_2", "model_4", "model_8")
ORIGIN_LABELS = {
    "accepted_predictor": "Причинный предиктор",
    "distributed": "Распределённые",
    "local_dipole": "Локальные и дипольные",
    "interface": "Интерфейсные",
    "manufactured": "С заданным перемещением",
    "spectral": "Спектральные",
    "krylov_spectral": "Спектральные Крылова",
    "goal": "Чувствительные к цели",
}
STAGE_LABELS = {"protected": "Защ.", "global": "Глоб.", "local": "Лок.",
                **{str(n): f"PCG{n}" for n in (0, 4, 12, 24, 48)},
                **{f"model_{n}": f"AMHF {n}" for n in (1, 2, 4, 8)}}
RHS_BINS = (0., .1, 1., 10., 100., 1e3, 1e4, 1e5, 1e6, math.inf)
NUMERICAL_KEYS = (
    "original_absolute_residual", "original_relative_residual", "scaled_relative_residual",
    "normwise_backward_error", "componentwise_backward_error", "response_amplification",
    "cancellation_amplification", "scaled_response_rayleigh", "refinement_iterations",
    "initial_original_relative_residual",
)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pin(path):
    return dict(path=str(path.resolve()), sha256=sha(path), bytes=path.stat().st_size)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def checked_ref(root, ref, *, verify=True):
    name = ref["name"]
    path = (root / name).resolve()
    if Path(name).name != name or path.parent != root.resolve():
        raise ValueError(f"Shard reference must be local: {name}")
    if not path.is_file() or verify and sha(path) != ref["sha256"]:
        raise ValueError(f"Missing or altered shard {name}")
    return path


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def finite(value):
    if value in (None, ""):
        return None
    result = float(value)
    if not math.isfinite(result):
        return None
    return result


def fraction(count, total):
    return dict(count=count, total=total, percent=(100. * count / total if total else None))


def frequencies(counter):
    total = sum(counter.values())
    return {key: fraction(count, total) for key, count in sorted(counter.items())}


def stats(values, population):
    result = dict(availability=fraction(len(values), population))
    if not values:
        return result
    quantiles = np.quantile(values, (0., .05, .5, .95, .99, 1.)).tolist()
    return dict(result, **dict(zip(("min", "p05", "median", "p95", "p99", "max"), quantiles, strict=True)))


def sketch_gram(sketches):
    values = np.asarray(sketches, dtype=np.float64)
    if not values.size:
        return np.zeros((96, 96), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 96 or not np.isfinite(values).all():
        raise ValueError("Invalid signed 96-component direction sketch")
    return values.T @ values


def effective_rank(gram):
    spectrum = np.maximum(np.linalg.eigvalsh(gram), 0.)
    power = float(spectrum @ spectrum)
    return float(spectrum.sum() ** 2 / power) if power else None


def train_scope(family, split="train"):
    if split != "train" or family in PROTECTED or not re.fullmatch(r"B[0-9]{2}", family):
        raise ValueError(f"Non-TRAIN evidence is outside the comparison: {family}")


def v3_origin(row):
    if row["sample_class"] == "accepted_predictor":
        return "accepted_predictor"
    if row["sample_class"] == "spectral_motion":
        return "spectral"
    kind = row["load_type"]
    if kind in {"local_nodal", "dipole", "balanced_dipole"}:
        return "local_dipole"
    return "interface" if kind.startswith("interface") else "distributed"


def _bin_label(left, right):
    return f"[{left:g}; {right:g})"


class Population:
    """Keep scalar observations and unique metadata only, never training vectors."""

    def __init__(self):
        self.offered = self.strict = self.admitted = 0
        self.origin = Counter()
        self.states, self.predictor_states, self.groups, self.operators = set(), set(), set(), set()
        self.by_origin = defaultdict(Counter)
        self.by_operator = defaultdict(Counter)
        self.statuses = Counter()
        self.directions, self.complexity, self.duplicates, self.layers = Counter(), Counter(), Counter(), Counter()
        self.spectral = Counter()
        self.numerical, self.spatial, self.refinement_stops = defaultdict(list), defaultdict(list), Counter()
        self.offered_numerical = defaultdict(lambda: defaultdict(list))
        self.refinement_transitions = Counter()
        self.bins = defaultdict(Counter)
        self.new_origins = Counter()
        self.admitted_generation = defaultdict(Counter)
        self.stage_stats, self.qualified_stage_stats = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
        self.observed_stages, self.qualified_stages = Counter(), Counter()
        self.aliased_stages = Counter()

    def parent(self, row, *, offered=True, admitted=False, strict=False):
        kind, origin = row["direction"], row["origin"]
        op = row["operator_sha256"]
        status = row["status"]
        cert = row["certificate"]
        numerical = dict(cert)
        numerical.update({f"{key}_residual": value
                          for key, value in row.get("readback", {}).items() if key.startswith("original_")})
        numerical = {name: finite(numerical.get(name)) for name in NUMERICAL_KEYS}
        operator = self.by_operator[op]
        provenance = self.by_origin[origin]
        if offered:
            self.offered += 1
            self.strict += strict
            self.statuses[status] += 1
            for counts in (operator, provenance):
                counts.update(offered=1, strict=int(strict))
            if cert.get("stop_reason"):
                self.refinement_stops[cert["stop_reason"]] += 1
            for name, value in numerical.items():
                if value is not None:
                    self.offered_numerical[status][name].append(value)
            initial, final = numerical["initial_original_relative_residual"], numerical["original_relative_residual"]
            if initial is not None and final is not None:
                self.refinement_transitions["initial_and_final_measured"] += 1
                self.refinement_transitions["relative_decreased"] += final < initial
                self.refinement_transitions["crossed_strict_original_threshold"] += final < STRICT_LIMIT <= initial
        norm = finite(row.get("readback", {}).get("rhs_norm", cert.get("rhs_norm")))
        if offered and norm is not None and norm >= 0.:
            for left, right in zip(RHS_BINS[:-1], RHS_BINS[1:], strict=True):
                if left <= norm < right:
                    self.bins[_bin_label(left, right)].update(offered=1, strict=int(strict), admitted=int(admitted))
                    break
        if offered and row.get("storage_status") == "DUPLICATE":
            self.duplicates[row["duplicate_reason"]] += 1
        if not admitted:
            return
        self.admitted += 1
        self.origin[origin] += 1
        self.directions[kind] += 1
        self.complexity[row.get("complexity", "unspecified")] += 1
        self.layers[row.get("layer", "CORE")] += 1
        self.states.add(row["state_sha256"])
        if origin == "accepted_predictor":
            self.predictor_states.add(row["state_sha256"])
        self.groups.add(row["lineage"])
        self.operators.add(op)
        for counts in (operator, provenance):
            counts["admitted"] += 1
        if origin != "accepted_predictor" and row.get("archive_parent_index") is None:
            self.new_origins[origin] += 1
        self.admitted_generation[str(row.get("generator_revision", "not_recorded"))][origin] += 1
        if origin in {"spectral", "krylov_spectral"}:
            self.spectral[str(row.get("spectral_band", row.get("band", "unclassified")))] += 1
        for name in ("radius_m", "wavelength_m", "span_m", "nominal_force_l2_N", "ritz_value",
                     "original_adjoint_relative_residual"):
            value = finite(row.get(name))
            if value is not None:
                self.spatial[name].append(value)
        for name, value in numerical.items():
            if value is not None:
                self.numerical[name].append(value)

    def stage(self, stage, certificate, *, qualified, alias=False):
        stage = str(stage).removeprefix("pcg")
        if stage not in STAGES:
            raise ValueError(f"Unknown stage {stage}")
        self.observed_stages[stage] += 1
        self.qualified_stages[stage] += qualified
        self.aliased_stages[stage] += alias
        metrics = {
            "closure_absolute": certificate.get("original_closure_absolute"),
            "closure_stage_relative": certificate.get("original_closure_stage_relative"),
            "closure_parent_relative": certificate.get("original_closure_parent_relative"),
            "stage_rhs_norm": certificate.get("stage_rhs_norm"),
            "correction_norm": certificate.get("correction_norm"),
            "stage_over_parent_rhs": certificate.get("stage_over_parent_rhs"),
        }
        if metrics["stage_over_parent_rhs"] is None:
            stage_norm = finite(certificate.get("stage_rhs_norm"))
            parent_norm = finite(certificate.get("parent_rhs_norm"))
            if stage_norm is not None and parent_norm and parent_norm > 0.:
                metrics["stage_over_parent_rhs"] = stage_norm / parent_norm
        for key, value in metrics.items():
            value = finite(value)
            if value is not None:
                self.stage_stats[stage][key].append(value)
                if qualified:
                    self.qualified_stage_stats[stage][key].append(value)

    @staticmethod
    def admission(counter):
        return dict(strict=fraction(counter["strict"], counter["offered"]),
                    admitted=fraction(counter["admitted"], counter["offered"]))

    def report(self):
        binned = {label: self.admission(self.bins[label]) for label in (
            _bin_label(left, right) for left, right in zip(RHS_BINS[:-1], RHS_BINS[1:], strict=True))}
        stages = {
            stage: dict(qualified=fraction(self.qualified_stages[stage], self.observed_stages[stage]),
                        alias=fraction(self.aliased_stages[stage], self.observed_stages[stage]),
                        separate_objective_stages=str(stage).startswith("model_"),
                        measured={key: stats(values, self.observed_stages[stage])
                                  for key, values in sorted(self.stage_stats[stage].items())},
                        qualified_metrics={key: stats(values, self.qualified_stages[stage])
                                           for key, values in sorted(self.qualified_stage_stats[stage].items())})
            for stage in STAGES if stage in self.observed_stages
        }
        return dict(
            offered_parents=self.offered, strict_parents=self.strict, admitted_parents=self.admitted,
            aggregate_admission=self.admission(Counter(offered=self.offered, strict=self.strict, admitted=self.admitted)),
            candidate_status=frequencies(self.statuses), admitted_origin=frequencies(self.origin),
            origin_admission={key: self.admission(value) for key, value in sorted(self.by_origin.items())},
            operator_admission={key: self.admission(value) for key, value in sorted(self.by_operator.items())},
            admitted_directions=frequencies(self.directions), admitted_complexity=frequencies(self.complexity),
            admitted_layers=frequencies(self.layers), admitted_spectral_band=frequencies(self.spectral),
            introduced_non_predictor_by_origin=dict(self.new_origins),
            admitted_origins_by_generator={key: frequencies(counter) for key, counter in self.admitted_generation.items()},
            admitted_state_shas=len(self.states), admitted_predictor_state_shas=len(self.predictor_states),
            operator_fingerprints=len(self.operators), training_groups=sorted(self.groups),
            rhs_admission_bins=binned,
            rhs_norm_unknown=self.offered - sum(row["strict"]["total"] for row in binned.values()),
            numerical_certificates={key: stats(self.numerical[key], self.admitted) for key in NUMERICAL_KEYS},
            numerical_certificates_by_offer_status={status: {name: stats(values, self.statuses[status])
                                                              for name, values in fields.items()}
                                                    for status, fields in self.offered_numerical.items()},
            refinement_stop_reasons=frequencies(self.refinement_stops),
            refinement_observed_transitions=dict(self.refinement_transitions) or None,
            spatial_and_spectral_metrics={key: stats(values, self.admitted) for key, values in sorted(self.spatial.items())},
            duplicates_by_reason=dict(self.duplicates), duplicate_share_of_strict=fraction(sum(self.duplicates.values()), self.strict),
            tested_stage_recipes=stages,
        )


def v3_baseline(audit_dir, matched_operators=None):
    audit = audit_dir / "V3_AUDIT_MANIFEST.json"
    refs = {item["file"]: item["sha256"] for item in read(audit)["files"]}
    used = ("V3_PARENT_READBACK.csv", "V3_PREBANK_FORCE_EXCLUSIONS.csv", "V3_DERIVED_INDEX.csv",
            "V3_STAGE_NUMERICAL.csv", "V3_STAGE_NUMERICAL_DIPOLE.csv", "V3_STAGE_AUDIT.json")
    paths = {name: checked_ref(audit_dir, dict(name=name, sha256=refs[name])) for name in used}
    population, archived_parents, approved_parents = Population(), set(), set()
    for row in csv_rows(paths["V3_PARENT_READBACK.csv"]):
        train_scope(row["family"])
        if matched_operators is not None and row["matrix_digest"] not in matched_operators:
            continue
        key = (row["family"], row["dt_s"], row["parent_index"])
        relative = finite(row["rhs_relative"])
        strict = row["strict_eligible"].casefold() == "true"
        if key in archived_parents or strict != (relative is not None and relative < STRICT_LIMIT):
            raise ValueError("V3 parent index or original strict comparison disagrees with custody")
        archived_parents.add(key)
        if strict:
            approved_parents.add(key)
        cert = {"original_relative_residual": relative, "rhs_norm": row["rhs_l2"],
                "response_amplification": row["response_amplification"],
                "cancellation_amplification": row["cancellation_amplification"]}
        population.parent(dict(origin=v3_origin(row), direction=row["load_type"], state_sha256=row["state_sha256"],
                               operator_sha256=row["matrix_digest"], lineage=row["physical_group"],
                               archive_parent_index=row["parent_index"], layer="V3", generator_revision="V3", ritz_value=row["ritz_value"],
                               nominal_force_l2_N=row["nominal_force_l2_N"], certificate=cert,
                               status="STRICT_TEACHER" if strict else "REJECTED_ORIGINAL_THRESHOLD"),
                          strict=strict, admitted=strict)
    early = Counter()
    for row in csv_rows(paths["V3_PREBANK_FORCE_EXCLUSIONS.csv"]):
        train_scope(row["family"])
        if matched_operators is not None and row["matrix_digest"] not in matched_operators:
            continue
        early[row["load_type"]] += 1
    stage_catalog = Counter()
    stage_keys = set()
    for row in csv_rows(paths["V3_DERIVED_INDEX.csv"]):
        train_scope(row["family"])
        if matched_operators is not None and row["matrix_digest"] not in matched_operators:
            continue
        parent = (row["family"], row["dt_s"], row["parent_index"])
        key = (*parent, row["stage"])
        if parent not in approved_parents or key in stage_keys:
            raise ValueError("V3 catalog repeats a recipe or refers to a parent outside strict admission")
        stage_keys.add(key)
        stage_catalog[row["stage"].removeprefix("pcg")] += 1
    observed = set()
    for name in ("V3_STAGE_NUMERICAL.csv", "V3_STAGE_NUMERICAL_DIPOLE.csv"):
        for row in csv_rows(paths[name]):
            train_scope(row["family"])
            if matched_operators is not None and row["matrix_digest"] not in matched_operators:
                continue
            key = row["family"], row["dt_s"], row["parent"], row["stage"]
            if key not in stage_keys:
                raise ValueError("V3 numerical stage probe is outside the strict-parent catalog")
            if key in observed:
                raise ValueError("V3 numerical stage probe appears twice")
            observed.add(key)
            stage_relative = finite(row["closure_over_stage_residual"])
            population.stage(row["stage"], dict(original_closure_stage_relative=stage_relative,
                                               original_closure_parent_relative=row["closure_over_parent_rhs"],
                                               stage_over_parent_rhs=row["stage_residual_over_parent_rhs"]),
                             qualified=stage_relative is not None and stage_relative < STRICT_LIMIT)
    results = population.report()
    # V3 did not run R1-style duplicate/complexity qualification. Preserve that as absent evidence.
    results.pop("duplicate_share_of_strict")
    results.pop("duplicates_by_reason")
    return dict(results, inputs=[pin(audit), *[pin(paths[name]) for name in used]],
                bank_sha256=read(paths["V3_STAGE_AUDIT.json"])["bank_sha256"],
                early_exclusions=sum(early.values()), early_exclusions_by_kind=dict(early),
                offered_including_early_exclusions=population.offered + sum(early.values()),
                classical_recipe_catalog=dict(stage_catalog), classical_recipes=sum(stage_catalog.values()),
                stage_evidence_scope="numerical probes only; catalog counts are not stage qualification",
                duplicates_by_reason=None, direction_effective_rank_by_operator=None)


def v3_direction_ranks(path, audit_dir, baseline, *, verify_arrays=False):
    from scipy import sparse

    source = pin(path)
    if source["sha256"] != baseline["bank_sha256"]:
        raise ValueError("V3 vectors do not match the baseline numeric receipt")
    indices = defaultdict(list)
    for row in csv_rows(audit_dir / "V3_PARENT_READBACK.csv"):
        if row["strict_eligible"].casefold() == "true":
            indices[(row["family"], int(row["dt_s"]))].append(int(row["parent_index"]))
    families = read(path)["families"]
    ranks, referenced = {}, {path.resolve()}
    started = perf_counter()
    for row in families:
        if row["split"] != "train":
            continue
        train_scope(row["family"], row["split"])
        selected = indices.pop((row["family"], row["dt_s"]))
        reference = row["matrix"]
        matrix_path = Path(reference["path"]).resolve()
        if sha(matrix_path) != reference["sha256"]:
            raise ValueError("V3 training matrix differs from the baseline receipt")
        matrix = sparse.load_npz(matrix_path).tocsr()
        scale = np.reciprocal(np.sqrt(matrix.diagonal()))
        if not np.isfinite(scale).all() or np.any(scale <= 0.):
            raise ValueError("V3 baseline sketch needs a finite positive Jacobi scale")
        referenced.update((matrix_path, checked_ref(path.parent, row["payload"], verify=False),
                           checked_ref(path.parent, row["evidence"], verify=False)))
        arrays = {key: checked_ref(path.parent, ref, verify=verify_arrays) for key, ref in row["array_shards"].items()}
        referenced.update(arrays.values())
        forces = np.load(arrays["additional_rhs"], mmap_mode="r", allow_pickle=False)
        if row["original_tasks"] != 0 or forces.shape != (row["parent_tasks"], len(scale)) or forces.dtype != np.float64:
            raise ValueError("V3 parent vectors are outside their source coordinate layout")
        rng = np.random.default_rng(81471)
        buckets = rng.integers(96, size=len(scale))
        signs = rng.choice([-1., 1.], size=len(scale))
        sketches = []
        for index in selected:
            vector = forces[index] * scale
            norm = np.linalg.norm(vector)
            if not np.isfinite(norm) or norm <= 0.:
                raise ValueError("V3 strict load has no finite direction")
            sketches.append(np.bincount(buckets, weights=(vector / norm) * signs, minlength=96))
        ranks[row["matrix"]["matrix_digest"]] = effective_rank(sketch_gram(sketches))
        del forces
    if indices:
        raise ValueError("V3 vector projection missed some strict operator records")
    baseline.update(direction_effective_rank_by_operator=ranks, direction_baseline_input=source,
                    direction_analysis_elapsed_s=perf_counter() - started,
                    storage=dict(train_referenced_bytes=sum(item.stat().st_size for item in referenced),
                                 verified_vector_sha=verify_arrays))


def _recipe_counts(population):
    classical, learned = Counter(), Counter()
    for key in STAGES:
        if key in population.qualified_stages:
            (learned if key.startswith("model_") else classical)[key] = population.qualified_stages[key]
    return dict(classical_recipe_catalog=dict(classical), classical_recipes=sum(classical.values()),
                frozen_recipe_catalog=dict(learned), frozen_recipes=sum(learned.values()))


def hp_population(manifest, *, verify_arrays=False, baseline_operators=None):
    started = perf_counter()
    doc, population = read(manifest), Population()
    on_shared_operators = Population()
    if doc["schema"] != HP_SCHEMA or doc.get("status") != "DATA_ONLY":
        raise ValueError("Compare only a published immutable HP snapshot or manifest")
    root = manifest.parent.resolve()
    bank_files = {manifest.resolve()}
    array_files = set()
    referenced_external = set()
    all_parents, all_operators, all_candidates, all_stages = set(), set(), set(), set()
    operators = {row["operator_id"]: row for row in doc["families"]}
    if len(operators) != len(doc["families"]):
        raise ValueError("The manifest repeats an operator binding")
    split = doc["split_manifest"]
    if (set(split["train"]) != set(operators) or set(split["protected"]) != PROTECTED
            or set(operators) & (set(split["development"]) | set(split["independent"]))):
        raise ValueError("Published data scope disagrees with the immutable split index")
    held_back = defaultdict(set)
    diagnostics = {}
    for kind, ref in doc.get("diagnostic_index", {}).items():
        path = checked_ref(root, ref)
        bank_files.add(path)
        rows = read(path)
        diagnostics[kind] = len(rows)
        for item in rows:
            if item["eligible_for_training"] or item["supervised_target_available"]:
                raise ValueError("Diagnostic records must not expose supervised targets")
            if kind == "exclusions" and item.get("arithmetic") and item.get("parent_id"):
                held_back[item["operator_id"]].add(item["parent_id"])
    layers = doc.get("selected_layers")
    rank_grams = defaultdict(lambda: np.zeros((96, 96), dtype=np.float64))
    verified_aliases = forward_aliases = 0
    for ref in doc["operator_receipts"]:
        path = checked_ref(root, ref)
        bank_files.add(path)
        receipt = read(path)
        row = receipt["row"]
        op = receipt["operator_id"]
        train_scope(row["family"], row["split"])
        if op in all_operators or row["operator_id"] != op:
            raise ValueError("The bank repeats a distinct operator receipt")
        all_operators.add(op)
        projected = operators.get(op)
        operator_sha = row["matrix"]["matrix_digest"]
        groups = [population]
        if baseline_operators and operator_sha in baseline_operators:
            groups.append(on_shared_operators)
        if projected is not None:
            if any(row[key] != projected[key] for key in ("family", "dt_s", "matrix", "hp_shards", "group", "split")):
                raise ValueError("Projected bank row changes an immutable operator binding")
            bank_files.add(checked_ref(root, projected["payload"]))
            matrix = Path(row["matrix"]["path"]).resolve()
            if not matrix.is_file():
                raise ValueError("Candidate's admitted external matrix is unavailable")
            referenced_external.add(matrix)
            for item in row.get("legacy_predictor_shards", {}).values():
                referenced_external.add(checked_ref(Path(item["root"]), item, verify=False))
        withheld = held_back.get(op, set())
        if projected and withheld != set(projected.get("excluded_parent_ids", [])):
            raise ValueError("Published arithmetic holdback differs from the diagnostic index")
        source_parents, stage_index, candidates = {}, {}, []
        for shard_ref in (*row["hp_shards"], *(projected or {}).get("hp_stage_appends", [])):
            shard_path = checked_ref(root, shard_ref)
            bank_files.add(shard_path)
            shard = read(shard_path)
            if shard["operator_id"] != op:
                raise ValueError("Shard belongs to another operator")
            for array_ref in shard["arrays"].values():
                array_path = checked_ref(root, array_ref, verify=False)
                if array_path not in array_files:
                    if verify_arrays and sha(array_path) != array_ref["sha256"]:
                        raise ValueError("Immutable vector shard failed SHA-256 readback")
                    array_files.add(array_path)
            for parent in shard.get("parents", []):
                train_scope(parent["carrier"], parent["split"])
                if (parent["operator_sha256"] != row["matrix"]["matrix_digest"] or parent["lineage"] != row["group"]
                        or parent["dt_s"] != row["dt_s"] or not 0 <= parent["clock_s"] < doc["cutoff_s"]):
                    raise ValueError("Candidate points outside the operator's pre-origin TRAIN scope")
                candidate_id = parent["candidate_id"]
                # Byte-identical proposals may be counted as repeated generation attempts.
                all_candidates.add(candidate_id)
                candidates.append(parent)
                if "vector_row" in parent:
                    parent_id = parent["parent_id"]
                    original = finite(parent["readback"]["original_relative"])
                    if (parent_id in all_parents or parent["status"] != "STRICT_TEACHER"
                            or original is None or not 0 <= original < STRICT_LIMIT):
                        raise ValueError("Published HP supervised target fails uniqueness or original strict evidence")
                    all_parents.add(parent_id)
                    source_parents[parent_id] = parent
            for stage in shard["stages"]:
                stage_id = stage["stage_id"]
                if stage_id in all_stages:
                    raise ValueError("The bank repeats a stage identifier")
                all_stages.add(stage_id)
                stage_index[stage_id] = (len(stage_index), stage)
        if len(candidates) != receipt["candidates"]:
            raise ValueError("Published operator receipt has the wrong count of generation attempts")
        stage_aware = bool(projected and projected.get("hp_layer_policy") == "STAGE_AWARE")
        selected_parents, stage_parents = set(), set()
        observed_tasks = rejected = aliases = 0
        # Appends are ordered by shard names. An alias can rely on a canonical row
        # that sorts later, or a canonical row in a layer excluded from this view.
        for position, stage in stage_index.values():
            parent_id = stage["parent_id"]
            if parent_id not in source_parents:
                raise ValueError("Stage does not close on a unique strict parent of the operator")
            certificate = stage["certificate"]
            resolved = certificate["resolved"]
            relative = finite(certificate["original_closure_stage_relative"])
            if resolved and (relative is None or not 0 <= relative < STRICT_LIMIT):
                raise ValueError("Resolved stage fails its own original-scale relative closure")
            alias = stage.get("duplicate_of")
            if alias is not None:
                anchor_position, anchor = stage_index.get(alias, (None, {}))
                if (not resolved or not anchor.get("certificate", {}).get("resolved") or "duplicate_of" in anchor
                        or anchor.get("parent_id") != parent_id or anchor.get("iterate_sha256") != stage["iterate_sha256"]
                        or "vector_row" in stage):
                    raise ValueError("Aliased stage does not point to the same resolved parent and iterate")
                verified_aliases += 1
                forward_aliases += anchor_position > position
            layer = source_parents[parent_id].get("layer", "CORE")
            if stage_aware and str(stage["stage"]).startswith("model_"):
                layer = "HARD"
            if parent_id in withheld or layers is not None and layer not in layers:
                continue
            qualified = resolved and alias is None
            for group in groups:
                group.stage(stage["stage"], certificate, qualified=qualified, alias=alias is not None)
            if qualified:
                stage_parents.add(parent_id)
            observed_tasks += qualified
            rejected += not resolved
            aliases += alias is not None
        sketches = []
        for parent in candidates:
            parent_id = parent.get("parent_id")
            if layers is not None and parent.get("layer", "CORE") not in layers and parent_id not in stage_parents:
                continue
            is_admitted = "vector_row" in parent and parent_id not in withheld
            if is_admitted:
                selected_parents.add(parent_id)
                sketches.append(parent["direction_sketch"])
            for group in groups:
                group.parent(parent, strict=parent["status"] == "STRICT_TEACHER", admitted=is_admitted)
        if projected is not None:
            expected_counts = {"aliases": 0} | projected["stage_certificates"]
            if (len(selected_parents) != projected["parent_tasks"]
                    or len(selected_parents) + observed_tasks != projected["tasks"]
                    or expected_counts != {"qualified": observed_tasks, "rejected": rejected, "aliases": aliases}):
                raise ValueError("Published HP operator counts do not match its indexed vectors and stages")
            rank_grams[row["matrix"]["matrix_digest"]] += sketch_gram(sketches)
        elif selected_parents or observed_tasks:
            raise ValueError("Published bank omitted a qualified operator from its training index")
    if set(operators) - all_operators:
        raise ValueError("Some operators have no committed receipt")
    expected_held_back = doc.get("arithmetic_holdback", {}).get("excluded_strict_parents", 0)
    if sum(map(len, held_back.values())) != expected_held_back:
        raise ValueError("Arithmetic holdback does not match the manifest count")
    counts = _recipe_counts(population)
    classical_count, learned_count = counts["classical_recipes"], counts["frozen_recipes"]
    if (doc["parent_tasks"] != population.admitted
            or doc["total_train_tasks"] != population.admitted + classical_count + learned_count
            or doc.get("supervised_recipes", classical_count + learned_count) != classical_count + learned_count
            or doc["operator_variants"] != len(population.operators)
            or sorted(doc["training_parent_groups"]) != sorted(population.groups)):
        raise ValueError("Published aggregate does not match operator shard readback")
    local_bytes = sum(path.stat().st_size for path in bank_files | array_files)
    matched = None
    if on_shared_operators.operators and population.operators != baseline_operators:
        matched = dict(on_shared_operators.report(), **_recipe_counts(on_shared_operators))
    return dict(population.report(), **counts, inputs=[pin(manifest)], selected_layers=layers,
                observed_operator_receipts=len(all_operators), candidate_metadata_ids=len(all_candidates),
                aliased_stage_directions=sum(population.aliased_stages.values()), diagnostic_records=diagnostics or None,
                verified_stage_aliases=verified_aliases, forward_stage_aliases=forward_aliases,
                strict_parents_held_back_for_arithmetic=expected_held_back,
                matched_operator_population=matched,
                loader_recipe_count=doc["total_train_tasks"], supervised_recipe_count=classical_count + learned_count,
                direction_effective_rank_by_operator={key: effective_rank(gram) for key, gram in rank_grams.items()},
                storage=dict(local_referenced_bytes=local_bytes, local_metadata_files=len(bank_files),
                             local_vector_files=len(array_files), verified_vector_sha=verify_arrays,
                             external_operator_and_legacy_predictor_bytes=sum(path.stat().st_size for path in referenced_external)),
                analysis_elapsed_s=perf_counter() - started,
                stage_evidence_scope="published recipes after individual original stage closure; direct parents separate")


def sampler(path, bank_sha256):
    doc = read(path)
    if doc["bank_sha256"] != bank_sha256:
        raise ValueError("Sampler receipt belongs to a different bank manifest")
    modes = {}
    keys = ("optimizer_updates", "scheduled_updates", "scheduled_presentations", "eligible_unique_recipes",
            "eligible_unique_parents", "full_coverage", "effective_epoch", "operator_switches",
            "static_replay_presentations", "resume_checked_through_updates", "windows")
    for name in ("hierarchical", "v3_baseline"):
        item = doc.get(name)
        if item is not None:
            if item.get("optimizer_updates") != 0:
                raise ValueError("This comparison accepts sampler schedules without optimizer updates")
            modes[name] = {key: item[key] for key in keys if key in item}
    return dict(source=pin(path), modes=modes)


def measured_runtime(path):
    doc = read(path)
    keys = ("status", "elapsed_s", "elapsed_seconds", "parents_per_second", "recipes_per_second",
            "presentations_per_second", "loader_presentations_per_s", "generation_throughput", "peak_ram_bytes",
            "peak_rss_bytes", "peak_worker_rss_bytes", "peak_vram_bytes", "torch", "optimizer_updates",
            "generation", "loader", "worker_benchmark", "cpu_workers", "telemetry", "counts", "timings",
            "proposed", "strict_unique", "family", "dt_s", "stage_trajectories", "combined_observed_presentations_per_s",
            "training_gpu_peak", "min_board_free_mib", "sampled_recipes", "vector_reads_s", "operator_and_index_open_s",
            "manifest")
    observed = {key: doc[key] for key in keys if key in doc}
    elapsed = finite(observed.get("elapsed_s"))
    if elapsed and elapsed > 0. and type(observed.get("proposed")) is int:
        observed["proposals_per_s"] = observed["proposed"] / elapsed
        if type(observed.get("strict_unique")) is int:
            observed["strict_unique_per_s"] = observed["strict_unique"] / elapsed
    if "worker_trials" in doc:
        fields = ("mode", "workers", "wall_s", "operators_per_second")
        observed["worker_trials"] = [{key: trial[key] for key in fields if key in trial}
                                      for trial in doc["worker_trials"]]
    return dict(source=pin(path), scope=doc.get("method", doc.get("scope")), limitations=doc.get("limitations"),
                observed=observed)


def _show_count(item):
    if item is None or item["percent"] is None:
        return "—"
    return f'{item["count"]:,} / {item["total"]:,} ({item["percent"]:.2f} %)'.replace(",", " ")


def _show_number(value):
    return "—" if value is None else f"{value:,}".replace(",", " ")


def _markdown(result):
    v3, r1 = result["v3"], result.get("r1")
    version = r1["selected_layers"] if r1 is not None else None
    lines = ["# Численные показатели банка AMHF HP", "",
             f"Выборка R1 — {', '.join(version) if version else ('опубликованный состав снимка' if r1 else 'снимок отсутствует')}.",
             *([result["scope_note"]] if result.get("scope_note") else []),
             "Сравнение ограничено TRAIN. Группы относятся к разбиению банка и не измеряют независимые истории.",
             "Знак «—» означает отсутствие результата или знаменателя.", "",
             "| Показатель | V3 | R1 |", "|---|---:|---:|"]
    fields = (
        ("Сохранённые родители V3 / предложения R1", "offered_parents"),
        ("Строгий допуск до дедупликации", "strict_parents"),
        ("Родители, доступные загрузчику", "admitted_parents"),
        ("Хеши нативных состояний у допущенных родителей", "admitted_state_shas"),
        ("Хеши состояний причинного предиктора", "admitted_predictor_state_shas"),
        ("Уникальные исходные операторы", "operator_fingerprints"),
        ("Классические рецепты по каталогу V3 / с проверенной невязкой R1", "classical_recipes"),
        ("Рецепты замороженной модели", "frozen_recipes"),
    )
    for label, key in fields:
        lines.append(f"| {label} | {_show_number(v3.get(key))} | {_show_number(r1.get(key) if r1 else None)} |")
    matched = result.get("v3_matched_operator_reference")
    if matched is not None:
        current = r1["matched_operator_population"]
        lines.extend(("", f"На общих операторах ({matched['operator_fingerprints']}) V3 содержит "
                      f"{_show_number(matched['admitted_parents'])} родителей и R1 содержит "
                      f"{_show_number(current['admitted_parents'])}. "
                      "Графики используют общий срез операторов. В таблицах указан весь опубликованный состав каждой версии."))
    lines.extend(("", f"Ранняя фильтрация V3 отклонила {v3['early_exclusions']} физических нагрузок. "
                  "Эти строки входят в общий итог предложений и учитываются отдельно от таблицы норм RHS.", "",
                  "## Допуск по диапазону исходной нормы RHS", "",
                  "| Диапазон | V3 строгий | R1 строгий | R1 после дедупликации |", "|---|---:|---:|---:|"))
    for label, base in v3["rhs_admission_bins"].items():
        candidate = r1["rhs_admission_bins"][label] if r1 else {}
        lines.append(f"| {label} | {_show_count(base['strict'])} | {_show_count(candidate.get('strict'))} | "
                     f"{_show_count(candidate.get('admitted'))} |")
    lines.extend(("", "## Родители по происхождению", "", "| Категория | V3 | R1 |", "|---|---:|---:|"))
    keys = set(v3["admitted_origin"]) | set(r1["admitted_origin"] if r1 else {})
    for label in sorted(keys):
        baseline = v3["admitted_origin"].get(label, fraction(0, v3["admitted_parents"]))
        actual = r1["admitted_origin"].get(label, fraction(0, r1["admitted_parents"])) if r1 else None
        lines.append(f"| {ORIGIN_LABELS.get(label, label)} | {_show_count(baseline)} | {_show_count(actual)} |")
    probes = sum(item["qualified"]["total"] for item in v3["tested_stage_recipes"].values())
    lines.extend(("", f"Для V3 доступны {probes} численных проб стадий. Приёмка отдельных стадий R1 учитывается по "
                  "проверке исходного остаточного уравнения для каждого рецепта.", ""))
    if r1:
        observed = r1["storage"]["local_referenced_bytes"] / 1024**3
        lines.extend((f"Локальные объекты, на которые ссылается снимок R1, занимают {observed:.2f} ГиБ. "
                      "Внешние матрицы и унаследованные поля предиктора считаются отдельно.",
                      f"Повторы среди строгих кандидатов R1 — {_show_count(r1['duplicate_share_of_strict'])}.",
                      f"Повторяющиеся стадии с проверенным исходным остатком — {r1['aliased_stage_directions']}.", ""))
    lines.extend(("В JSON сохранены допуск по операторам и происхождению, численные квантили, распределения стадий, "
                  "размер хранилища и переданные квитанции измерений.", ""))
    return "\n".join(lines)


def _plots(result, path, numerical_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, LogFormatterMathtext, NullLocator

    v3, r1 = result.get("v3_matched_operator_reference") or result["v3"], result.get("r1")
    shared = result.get("v3_matched_operator_reference") is not None
    if shared:
        r1 = r1["matched_operator_population"]
    baseline_label = "V3 на общих операторах" if shared else "V3"
    current_label = "R1 на общих операторах" if shared else "R1"
    banks = {baseline_label: v3, **({current_label: r1} if r1 is not None else {})}
    colors = {baseline_label: "#566574", current_label: "#167C71"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    legend = [Line2D([], [], color=colors[key], lw=3, label=key) for key in banks]
    labels = list(v3["rhs_admission_bins"])
    for bank, data in banks.items():
        bins = data["rhs_admission_bins"]
        percent = [bins[key]["strict"]["percent"] for key in labels]
        axes[0, 0].plot(range(len(labels)), [float("nan") if value is None else value for value in percent],
                        "o-", label=bank, color=colors[bank])
    axes[0, 0].set(xticks=range(len(labels)), xticklabels=labels, title="Строгий допуск по норме RHS", ylabel="Допущено, %")
    axes[0, 0].tick_params(axis="x", labelrotation=40)

    def counts(ax, klass, title, *, vertical=False):
        positions = np.arange(len(klass))
        width = .7 / len(banks)
        for i, (name, data) in enumerate(banks.items()):
            shift = width * (i - (len(banks) - 1) / 2.)
            values = [value(data) for value in klass.values()]
            drawn = [float("nan") if value is None else value for value in values]
            if vertical:
                ax.bar(positions + shift, drawn, width, label=name, color=colors[name])
            else:
                ax.barh(positions + shift, drawn, height=width, label=name, color=colors[name])
        ax.set_title(title)
        if vertical:
            ax.set(xticks=positions, xticklabels=list(klass), ylabel="Число рецептов")
        else:
            ax.set(yticks=positions, yticklabels=list(klass), xlabel="Число родителей")
            ax.invert_yaxis()

    counts(axes[0, 1], {"Предложено": lambda data: data["offered_parents"],
                       "Строгий допуск": lambda data: data["strict_parents"],
                       "В индексе": lambda data: data["admitted_parents"]}, "Популяция родителей")
    origins = {ORIGIN_LABELS.get(key, key): (lambda data, key=key: data["admitted_origin"].get(key, {"count": 0})["count"])
               for key in sorted({key for data in banks.values() for key in data["admitted_origin"]})}
    counts(axes[1, 0], origins, "Допущенные родители по происхождению")
    stages = {STAGE_LABELS[key]: (lambda data, key=key: data["classical_recipe_catalog"].get(key)
                                if data is v3 else data["classical_recipe_catalog"].get(key, 0))
              for key in STAGES if not key.startswith("model_")}
    counts(axes[1, 1], stages, "Каталог стадий V3 и квалифицированные стадии R1", vertical=True)
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=legend, frameon=False, loc="outside lower center", ncols=len(legend))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")

    def intervals(ax, values, names, title, *, limit=None, original_row_only=False):
        values_on_axis = []
        for i, key in enumerate(names):
            for offset, (label, data) in enumerate(banks.items()):
                item = values(data, key)
                if not item or "median" not in item:
                    continue
                low, median, high = (item[field] for field in ("p05", "median", "p95"))
                y = i + .19 * (offset - (len(banks) - 1) / 2.)
                ax.hlines(y, low, high, color=colors[label], lw=2)
                ax.plot(median, y, "o", color=colors[label])
                values_on_axis.extend((low, median, high))
        if limit is not None and values_on_axis:
            last_row = .36 if original_row_only else len(names) - .55
            ax.vlines(limit, -.36, last_row, color="#A34436", linestyle="--")
            values_on_axis.append(limit)
        ax.set(yticks=range(len(names)), yticklabels=list(names.values()), title=title)
        ax.grid(axis="x", alpha=.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.invert_yaxis()
        positive = [value for value in values_on_axis if value > 0.]
        if not positive:
            if not values_on_axis:
                ax.text(.5, .5, "Нет численных измерений", transform=ax.transAxes, ha="center")
            return
        left, right = math.floor(math.log10(min(positive))), math.ceil(math.log10(max(positive)))
        decades = np.unique(np.linspace(left, right, 6).round().astype(int)).tolist()
        tick_values = [10.**decade for decade in decades]
        if min(values_on_axis) == 0.:
            ax.set_xscale("symlog", linthresh=10. ** left)
            ax.set_xlim(0., 10. ** (right + .1))
            tick_values = [0.] + tick_values[1:]
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        else:
            ax.set_xscale("log")
            ax.set_xlim(10. ** (left - .15), 10. ** (right + .15))
            ax.xaxis.set_major_formatter(LogFormatterMathtext())
        ax.xaxis.set_major_locator(FixedLocator(tick_values))
        ax.xaxis.set_minor_locator(NullLocator())

    def certificate(data, key):
        return data["numerical_certificates"].get(key)

    def stage_metric(metric):
        def locate(data, key):
            return data["tested_stage_recipes"].get(key, {}).get("measured", {}).get(metric)
        return locate

    intervals(axes[0, 0], certificate, {
        "original_relative_residual": "Исходная относительная",
        "scaled_relative_residual": "Масштабированная относительная",
        "normwise_backward_error": "Нормовая обратная ошибка",
        "componentwise_backward_error": "Покомпонентная обратная ошибка",
    }, "Численные сертификаты родителей", limit=STRICT_LIMIT, original_row_only=True)
    intervals(axes[0, 1], certificate, {"response_amplification": "Усиление отклика",
                                       "cancellation_amplification": "Сокращение при действии A"},
              "Усиление и сокращение")
    stages = {key: STAGE_LABELS[key] for key in STAGES if any(key in data["tested_stage_recipes"] for data in banks.values())}
    intervals(axes[1, 0], stage_metric("closure_stage_relative"), stages,
              "Замыкание остаточного уравнения по стадиям", limit=STRICT_LIMIT)
    intervals(axes[1, 1], stage_metric("stage_over_parent_rhs"), stages,
              "Норма остатка стадии / норма RHS родителя")
    fig.suptitle("Квантили P05, медиана и P95 по имеющимся измерениям")
    fig.legend(handles=[*legend, Line2D([], [], color="#A34436", ls="--", label="Строгий порог")],
               frameon=False, loc="outside lower center", ncols=len(legend) + 1)
    fig.savefig(numerical_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-audit", required=True, type=Path)
    parser.add_argument("--v3-bank", type=Path, help="Use the frozen TRAIN vectors for a matched directional rank and byte comparison.")
    parser.add_argument("--r1", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sampler-v3", type=Path)
    parser.add_argument("--sampler-r1", type=Path)
    parser.add_argument("--runtime", type=Path, action="append", default=[])
    parser.add_argument("--scope-note", help="Describe the acceptance boundary of the published snapshot.")
    parser.add_argument("--verify-array-pins", action="store_true", help="Read and hash all referenced FP64 array bytes.")
    args = parser.parse_args(argv)
    if args.sampler_r1 and args.r1 is None:
        parser.error("--sampler-r1 requires --r1")
    if args.output.exists():
        parser.error("Use a fresh output directory to preserve prior evidence")
    base = v3_baseline(args.v3_audit)
    if args.v3_bank:
        v3_direction_ranks(args.v3_bank, args.v3_audit, base, verify_arrays=args.verify_array_pins)
    baseline_operators = set(base["operator_admission"])
    r1 = (hp_population(args.r1, verify_arrays=args.verify_array_pins, baseline_operators=baseline_operators)
          if args.r1 else None)
    matched = None
    if r1 is not None:
        current_operators = set(r1["direction_effective_rank_by_operator"])
        shared = baseline_operators & current_operators
        if shared and baseline_operators != current_operators:
            matched = v3_baseline(args.v3_audit, shared)
    schedulers = {}
    if args.sampler_v3:
        schedulers["v3"] = sampler(args.sampler_v3, base["bank_sha256"])
    if args.sampler_r1:
        schedulers["r1"] = sampler(args.sampler_r1, r1["inputs"][0]["sha256"])
    result = dict(schema="amhf.hp.r1.bank-comparison/1", scope="TRAIN metadata and detached receipts", scope_note=args.scope_note,
                  v3=base, r1=r1,
                  v3_matched_operator_reference=matched,
                  samplers=schedulers or None, runtime=[measured_runtime(path) for path in args.runtime] or None,
                  limitations=["V3 stage qualification covers a numerical probe, not the entire recipe catalog.",
                               "Immutable split groups do not establish independent history trajectories.",
                               "A stored strict vector and a closed stage say nothing about later model quality."])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    # Stage report creation on the same volume before exposing a complete report.
    with TemporaryDirectory(prefix=".bank-analysis-", dir=args.output.parent) as temp:
        staging = Path(temp) / "report"
        staging.mkdir()
        (staging / "BANK_ANALYTICS.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                                     encoding="utf-8")
        (staging / "BANK_ANALYTICS_RU.md").write_text(_markdown(result), encoding="utf-8")
        _plots(result, staging / "BANK_DISTRIBUTIONS.png", staging / "BANK_NUMERICS.png")
        staging.rename(args.output)
    print(json.dumps({"report": str(args.output), "v3_strict": base["strict_parents"],
                      "r1_admitted": r1["admitted_parents"] if r1 else None}, ensure_ascii=False))


if __name__ == "__main__":
    main()
