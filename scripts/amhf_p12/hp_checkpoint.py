"""Verify the frozen R1 checkpoint without embedding its private file digest."""

from hashlib import sha256
import re

CHECKPOINT_STEP = 28_160
CHECKPOINT_COMMITMENT = "83be737c8cc1f1ceb36cf9d64f0e03cc4554199af41a0f97598b2efc9cf31582"


def matches_selected_checkpoint(digest):
    """Match the domain-separated commitment to the original SHA-256."""
    if not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None:
        return False
    binding = f"AMHF-HP-R1/selected/{CHECKPOINT_STEP}:{digest}".encode("ascii")
    return sha256(binding).hexdigest() == CHECKPOINT_COMMITMENT
