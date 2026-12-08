"""Build bounded HARD stage shards from a curated CORE snapshot using frozen AMHF."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import os
import re
from pathlib import Path
from shutil import disk_usage
import sys
from time import perf_counter, time

import numpy as np
from scipy.linalg import norm
import torch

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.hp_residuals import iter_guarded_rollout, load_frozen_model
from scripts.amhf_p12.hp_storage import _vector_sha
from scripts.amhf_p12.sparse_train import NATIVE_CURRICULUM, NativeSparseBatch, ResidentCache
from vkm_world.representations.world0.correction_contract import _relative


COLLINEAR = 1. - 1e-8
GIB = 1024**3


def _selected_parents(family, seed, cap, *, layers=("CORE",), excluded=frozenset()):
    """Cover available origins round-robin with a stable random order inside each origin."""
    strata = defaultdict(list)
    for index in range(family.record["parent_tasks"]):
        metadata = family.sample_metadata(index)
        if metadata["split"] != "train" or metadata["layer"] not in layers:
            raise ValueError("Frozen mining requires explicit TRAIN parents in the selected source layers")
        if metadata.get("parent_id") not in excluded:
            strata[metadata["origin"]].append(index)
    rng = np.random.default_rng(seed)
    ready = deque(deque(rng.permutation(strata[key]).tolist()) for key in sorted(strata))
    proposed = []
    while ready and len(proposed) < cap:
        current = ready.popleft()
        proposed.append(current.popleft())
        if current:
            ready.append(current)
    return proposed


def _normalized_residual(residual, scale):
    work = residual * scale
    magnitude = norm(work)
    return None if magnitude == 0 or not np.isfinite(magnitude) else work / magnitude


def _cached_pcg_recipes(family, parents):
    """Use cached deterministic PCG stages if present without recomputing them."""
    out = {parent: [] for parent in parents}
    for recipe, (parent, stage, _) in enumerate(family.hp_data.recipes):
        if parent not in out or stage is None or stage["stage"] not in (0, 4, 12, 24, 48):
            continue
        out[parent].append((stage["stage"], recipe))
    return out


def _compare_references(family, selected, pcg_recipes):
    """Read only the cached comparator vectors for the current two parents."""
    out = {}
    for parent in selected:
        refs = []
        load, _ = family.sample(parent)
        for label, recipe in pcg_recipes[parent]:
            iterate = family.sample_cached_iterate(recipe)
            if iterate is None:
                continue
            residual = load - family.matrix @ iterate
            direction = _normalized_residual(residual, family.diagonal_scale)
            if direction is not None:
                refs.append((label, direction))
        out[parent] = refs
    return out


def _cosines(value, references):
    return {str(key): float(np.clip(abs(value @ reference), 0., 1.))
            for key, reference in references}


def _stop_requested():
    stop = os.environ.get("P03_STOP_FILE")
    deadline = os.environ.get("P03_JOB_DEADLINE_UNIX_S")
    return ((stop is not None and Path(stop).exists()) or
            (deadline is not None and time() >= float(deadline) - 5.))


def _bound_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    bank.put(temporary, value)
    temporary.replace(path)


def _write_vectors(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, rows, allow_pickle=False)
    temporary.replace(path)
    return bank.pin(path)


def _batch_items(family, batch, frozen, selected, raw_parent, pcg_recipes):
    references = _compare_references(family, selected, pcg_recipes)
    observed = {parent: [] for parent in selected}
    report, vectors, raw_probe = [], [], {}

    def diagnostics(parent, step, residual, fine, coarse, action):
        if parent != raw_parent or step != 1 or not np.isfinite([fine, coarse]).all():
            return
        a_f, a_c = family.matrix @ fine, family.matrix @ coarse
        images = np.column_stack((a_f, a_c))
        magnitudes = np.linalg.norm(images, axis=0)
        enabled = magnitudes > 0
        if np.any(enabled):
            basis = images[:, enabled] / magnitudes[enabled]
            coefficients, _, rank, singular = np.linalg.lstsq(basis, residual, rcond=1e-10)
            span = residual - basis @ coefficients
        else:
            rank, singular, span = 0, np.zeros(0), residual
        scales = action.get("mode_scales", {})
        cone = residual - scales.get("fine_weight", 0.) * a_f - scales.get("coarse_weight", 0.) * a_c
        raw_probe.update(parent_index=parent, step=step, rank=int(rank), singular_values=singular.tolist(),
                         raw_relative=_relative(residual - a_f - a_c, residual), cone_relative=_relative(cone, residual),
                         span_relative=_relative(span, residual), vectors=np.stack((residual, fine, coarse)))

    for item in iter_guarded_rollout(batch, frozen, selected, diagnostics=diagnostics if raw_parent is not None else None):
        metadata = family.sample_metadata(item.parent_index)
        row = dict(parent_id=metadata["parent_id"], origin=metadata["origin"], ancestry=metadata["state_sha256"],
                   horizon=item.step, loader_eligible=item.loader_eligible, certificate=item.certificate, vector_row=None)
        if item.loader_eligible:
            scaled = _normalized_residual(item.residual, family.diagonal_scale)
            if scaled is None:
                raise ValueError("An admitted model residual has no representable scaled norm")
            paired = _cosines(scaled, references[item.parent_index])
            learned = _cosines(scaled, observed[item.parent_index])
            row.update(pcg_absolute_cosine=paired, learned_absolute_cosine=learned)
            if (metadata["parent_id"], _vector_sha(item.iterate)) in family.hp_data.stage_directions:
                row.update(loader_eligible=False, selection_reason="EXACT_ALIAS_OF_BOUND_STAGE")
            elif max((*paired.values(), *learned.values()), default=0.) >= COLLINEAR:
                row.update(loader_eligible=False, selection_reason="COLLINEAR_AT_FIXED_PARENT_CONTEXT")
            else:
                observed[item.parent_index].append((item.step, scaled))
                row["vector_row"] = len(vectors)
                vectors.append(item.iterate)
        report.append(row)
    width = family.matrix.shape[0]
    return report, np.stack(vectors) if vectors else np.empty((0, width), dtype=np.float64), raw_probe


def run_hard(args):
    """Write bounded microshards and a per-operator commit ledger with exact resume."""
    args.output.mkdir(parents=True, exist_ok=args.resume)
    values = {name: bank.pin(getattr(args, name)) for name in ("bank", "plan", "checkpoint")}
    source = bank.read(args.bank)
    layers = tuple(args.source_layer or ("CORE",))
    if (len(set(layers)) != len(layers) or not set(layers) <= {"CORE", "EXTENDED"}
            or source.get("schema") != bank.HP_SCHEMA or not source["families"]
            or set(source.get("selected_layers") or ()) != set(layers)
            or any(set(row.get("hp_layers") or ()) != set(layers) for row in source["families"])):
        raise ValueError("The HARD program requires exactly the requested immutable CORE or EXTENDED source layers")
    excluded = frozenset()
    if args.exclude_parent_json is not None:
        exclusion = bank.read(args.exclude_parent_json)
        if (type(exclusion) is not list or any(type(value) is not str or re.fullmatch(r"[a-f0-9]{64}", value) is None
                                               for value in exclusion) or len(exclusion) != len(set(exclusion))):
            raise ValueError("The HARD exclusion requires distinct lowercase stable parent IDs")
        values["excluded_parent_ids"] = bank.pin(args.exclude_parent_json)
        excluded = frozenset(exclusion)
    if args.device == "cuda":
        if args.native_library is None or bank.sha(args.native_library) != args.native_library_sha256:
            raise ValueError("The exact qualified native library is required for an admitted CUDA HARD program")
        values["native_library"] = bank.pin(args.native_library)
    bind = dict(inputs=values, program=bank.pin(__file__), seed=args.seed, parent_cap=args.parents_per_operator,
                max_output_bytes=args.output_gib * GIB, operators=args.operator, device=args.device,
                source_layers=list(layers), excluded_parents=len(excluded),
                raw_probe_per_operator=args.raw_probe, checkpoint_rule="explicit immutable shard then receipt",
                stop_rule="lease stop, output cap/reserve, qualification failure", optimizer_updates=0,
                authority="frozen guarded inference on strict CORE TRAIN parents")
    bind_path = args.output / "HARD_PROGRAM.json"
    if bind_path.exists():
        if not args.resume or bank.read(bind_path) != bind:
            raise ValueError("HARD resume cannot change its immutable generation program")
    else:
        _bound_json(bind_path, bind)
    if args.resume and (args.output / "HARD.json").exists():
        terminal = bank.read(args.output / "HARD.json")
        if terminal["status"] == "FINISHED":
            for item in terminal["operators"]:
                report = bank.read(bank.checked(item))
                for ref in report["batches"]:
                    checked = bank.read(bank.checked(ref))
                    bank.checked(checked["learned_iterates"])
                    if checked["raw_diagnostic"] is not None:
                        bank.checked(checked["raw_diagnostic"]["vectors"])
            return terminal
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    frozen = load_frozen_model(args.checkpoint, args.plan, device)
    frozen.verify()
    execution = "reference"
    if device.type == "cuda":
        from train_residual_pse import load_training_library

        native_sha = frozen.run_config.get("native_library_sha256")
        if not args.native_library or args.native_library_sha256 != native_sha:
            raise ValueError("CUDA HARD generation must match the frozen model's native runtime pin")
        load_training_library(args.native_library, native_sha, device)
        execution = frozen.run_config["execution_policy"]
        torch.cuda.reset_peak_memory_stats(device)
    plan = bank.read(args.plan)
    requested = None
    if args.operator:
        requested = {(item.split(":")[0], int(item.split(":")[1])) for item in args.operator}
    allowed_operators = {(row["family"], row["dt_s"]) for row in source["families"]}
    if requested is not None and not requested <= allowed_operators:
        raise ValueError("The HARD program requests an unavailable CORE train operator")
    cache = ResidentCache(1_500_000_000)
    began = perf_counter()
    operators = []
    parent_count = stage_count = 0
    written_bytes = sum(path.stat().st_size for path in args.output.glob("*.npy"))
    stopped = None
    for family in bank.load_family(args.bank, "train", operator_keys=requested):
        op = family.record["operator_id"]
        report = args.output / f"HARD-{op}.json"
        if report.exists():
            saved = bank.read(report)
            for item in saved["batches"]:
                check = bank.read(bank.checked(item))
                bank.checked(check["learned_iterates"])
                if check["raw_diagnostic"] is not None:
                    bank.checked(check["raw_diagnostic"]["vectors"])
            operators.append(bank.pin(report))
            parent_count += saved["parents"]
            stage_count += saved["strict_model_recipes"]
            continue
        selected = _selected_parents(family, args.seed ^ int(op[:12], 16), args.parents_per_operator,
                                     layers=layers, excluded=excluded)
        batch = NativeSparseBatch(
            family, frozen.model, device, plan, cache, partition_size=frozen.run_config["partition_size"],
            goal_floor_m=1e-4, native_curriculum=NATIVE_CURRICULUM, execution_policy=execution)
        pcg_recipes = _cached_pcg_recipes(family, selected)
        parts = []
        recipes = 0
        for offset in range(0, len(selected), 2):
            pair = selected[offset:offset+2]
            name = args.output / f"part-{op}-{offset:06d}.json"
            if name.exists():
                recorded = bank.read(name)
                if recorded["parents"] != pair:
                    raise ValueError("HARD checkpoint changed its selected parent indices")
                bank.checked(recorded["learned_iterates"])
                if recorded["raw_diagnostic"] is not None:
                    bank.checked(recorded["raw_diagnostic"]["vectors"])
                recipes += recorded["strict_model_recipes"]
                parts.append(bank.pin(name))
                continue
            if _stop_requested():
                stopped = "LEASE_STOP"
                break
            cap = min(disk_usage(args.output).free - 16 * GIB, bind["max_output_bytes"] - written_bytes)
            expected_vectors = len(pair) * 4 + (3 if offset == 0 and args.raw_probe else 0)
            if cap < family.matrix.shape[0] * expected_vectors * 8 + 65536:
                stopped = "OUTPUT_OR_DISK_LIMIT"
                break
            rows, stored, raw = _batch_items(family, batch, frozen, pair,
                                            pair[0] if offset == 0 and args.raw_probe else None, pcg_recipes)
            vector_file = name.with_suffix(".npy")
            vector_ref = _write_vectors(vector_file, stored)
            written_bytes += vector_file.stat().st_size
            if raw:
                diagnostic_file = name.with_name(f"raw-{op}.npy")
                raw["vectors"] = _write_vectors(diagnostic_file, raw["vectors"])
                written_bytes += diagnostic_file.stat().st_size
            _bound_json(name, dict(operator_id=op, parents=pair, models=rows, strict_model_recipes=len(stored),
                                   learned_iterates=vector_ref, raw_diagnostic=raw or None))
            recipes += len(stored)
            parts.append(bank.pin(name))
        del batch
        cache.clear()
        if stopped:
            break
        _bound_json(report, dict(operator_id=op, key=[family.record["family"], family.dt_s], parents=len(selected),
                                 strict_model_recipes=recipes, batches=parts, source=values["bank"]))
        operators.append(bank.pin(report))
        parent_count += len(selected)
        stage_count += recipes
        print(family.record["family"], family.dt_s, len(selected), recipes, flush=True)
    frozen.verify()
    terminal = dict(status="FINISHED" if stopped is None else stopped, operators=operators, strict_parents=parent_count,
                    strict_model_recipes=stage_count, execution=execution, optimizer_updates=0,
                    tensor_sha256_before_after=frozen.tensor_sha256, elapsed_s=perf_counter()-began)
    if device.type == "cuda":
        terminal.update(cuda_peak_bytes=torch.cuda.max_memory_allocated(device),
                        cuda_reserved_peak_bytes=torch.cuda.max_memory_reserved(device))
    _bound_json(args.output / "HARD.json", terminal)
    return terminal


def append_hard_stages(writer, snapshot, output):
    """Append read-back qualified stages to the existing writer in one operator at a time."""
    snapshot, output = Path(snapshot).resolve(), Path(output).resolve()
    identity = bank.pin(snapshot)
    source = {r["operator_id"]: r for r in bank.read(snapshot)["families"]}
    terminal = bank.read(output / "HARD.json")
    for item in terminal["operators"]:
        report = bank.read(bank.checked(item))
        if report["source"] != identity:
            raise ValueError("HARD stage source snapshot differs from the append target")
        op = report["operator_id"]
        append_id = f"frozen_{item['sha256'][:16]}"
        prior = writer.root / f"HP_APPEND-{op}-{append_id}.json"
        if not prior.exists():
            coordinates = source[op]["matrix"]["shape"][0]
            projected_bytes = 8 * coordinates * report["strict_model_recipes"]
            if disk_usage(writer.root).free - projected_bytes < 16 * GIB:
                raise OSError("Appending HARD iterates would consume the bank volume's storage reserve")

        def stage_rows():
            for piece in report["batches"]:
                record = bank.read(bank.checked(piece))
                vectors = np.load(bank.checked(record["learned_iterates"]), mmap_mode="r", allow_pickle=False)
                grouped = defaultdict(dict)
                for row in record["models"]:
                    if row["loader_eligible"]:
                        grouped[row["parent_id"]][f"model_{row['horizon']}"] = (
                            vectors[row["vector_row"]], dict(row["certificate"], layer="HARD"))
                yield from grouped.items()

        yield writer.append_stages(source[op], stage_rows(), append_id=append_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parents-per-operator", type=int, default=32, choices=range(2, 513))
    parser.add_argument("--output-gib", type=int, default=12, choices=range(1, 25))
    parser.add_argument("--seed", type=int, default=510015)
    parser.add_argument("--operator", action="append", metavar="FAMILY:DT")
    parser.add_argument("--source-layer", action="append", choices=("CORE", "EXTENDED"))
    parser.add_argument("--exclude-parent-json", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--native-library-sha256")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--raw-probe", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "amhf_p11"))
    terminal = run_hard(args)
    print(terminal["status"], terminal["strict_parents"], terminal["strict_model_recipes"], flush=True)
    return 0 if terminal["status"] == "FINISHED" else 3


if __name__ == "__main__":
    raise SystemExit(main())
