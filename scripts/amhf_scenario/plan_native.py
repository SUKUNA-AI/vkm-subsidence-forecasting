"""Create a private direct queue from existing detached AMHF stores. Never run a solver."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from vkm_world.representations.world0.checkpoint_generation import resolve_generation
from vkm_world.representations.world0.forecast_runtime import ForecastRuntime
from vkm_world.uncertainty.scenario_queue import Request, plan


def preview(stores, target_s, side):
    start = time.perf_counter()
    jobs = []
    for path in stores:
        generation = resolve_generation(path)
        if generation is None or generation.admission is None:
            raise ValueError(f"No native generation in {path}")
        identity = json.loads(generation.admission.read_bytes())["identity"]
        state = ForecastRuntime(path, trajectory_id=identity["trajectory_id"]).current()
        if state.manifest_sha256 != generation.manifest_sha256:
            raise ValueError("Store changed during planning")
        jobs.append(Request.from_state(state, target_s=target_s, side=side))
    loaded = time.perf_counter()
    queue = plan(jobs)
    end = time.perf_counter()
    return dict(status="DIRECT_ONLY", mechanics="NOT_RUN", estimator=None,
                load_s=loaded-start, ordering_s=end-loaded,
                source_index={j.parent_manifest_sha256: i for i, j in enumerate(jobs)},
                queue=asdict(queue))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--accepted", nargs="+", required=True, type=Path)
    cli.add_argument("--target-s", type=int, required=True)
    cli.add_argument("--side", choices=["PRE", "POST"], required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = preview(args.accepted, args.target_s, args.side)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(result["status"], len(result["queue"]["required"]), result["load_s"], result["ordering_s"])
