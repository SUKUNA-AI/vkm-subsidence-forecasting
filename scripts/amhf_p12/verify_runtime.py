"""Verify the CUDA numerical operations and pipeline under the shared P12 lease."""

import argparse
import os
from pathlib import Path
import sys

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "amhf_p11"))
from train_residual_pse import load_training_library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--native-library-sha256", required=True)
    parser.add_argument("--kernel-only", action="store_true")
    parser.add_argument("--deterministic", action="store_true", help="Check eager graph algebra under deterministic CUDA")
    args = parser.parse_args()
    if os.getenv("P12_CUDA_LEASE") != "ACTIVE":
        raise RuntimeError("The AMHF CUDA tests require an active shared GPU lease")
    if args.deterministic:
        if os.getenv("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            raise ValueError("Set CUBLAS_WORKSPACE_CONFIG before the leased CUDA child starts")
        torch.use_deterministic_algorithms(True)
    load_training_library(args.native_library, args.native_library_sha256, torch.device("cuda"))
    os.environ.update(AMHF_NATIVE_RESIDENT_LIBRARY=str(args.native_library), AMHF_NATIVE_GPU_TESTS="1",
                      AMHF_P12_HP_TEST_CUDA="1", AMHF_P12_TEST_DEVICE="cuda")
    import pytest

    tests = ["tests/world/test_p12_hp_native_pool.py"]
    if not args.kernel_only:
        tests.extend(["tests/world/test_p12_cuda_native.py", "tests/world/test_p12_hp_pipeline.py",
                      "tests/world/test_p12_carrier.py"])
    return pytest.main(["-q", *tests])


if __name__ == "__main__":
    raise SystemExit(main())
