"""Publish exact legacy checkpoints through one detached, immutable pointer."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from uuid import uuid4

from .checkpoint_storage import write_raw_checkpoint


_POINTER = "CURRENT.json"
_PAYLOAD = "state.npz"
_BINDING = _PAYLOAD + ".binding.json"
_MANIFEST = "MANIFEST.json"
_ADMISSION = "ADMISSION.json"
_GENERATION = re.compile(r"gen-[0-9a-f]{32}")
_FILES = {"grouped": (_PAYLOAD, _BINDING), "native": (_PAYLOAD,)}


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def _sync_directory(path):
    # Windows offers no portable directory fsync in Python. This protocol
    # qualifies abrupt process exit there; a power-loss guarantee is separate.
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _exclusive_writer(root):
    with (root/"WRITER.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0, os.SEEK_END)
            if lock.tell() == 0:
                lock.write(b"\x00")
                lock.flush()
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("detached generation writer already active") from error
        else:
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("detached generation writer already active") from error
        # Closing the descriptor releases the lock, including process death.
        yield


@dataclass(frozen=True, slots=True)
class CheckpointGeneration:
    generation: str
    parent: str | None
    kind: str
    payload: Path
    manifest_sha256: str
    admission: Path | None = None


def _existing_generation(root, pointer):
    name = pointer.get("generation")
    if pointer.get("schema") != "vkm.detached-checkpoint-pointer/1" or not isinstance(name, str) or not _GENERATION.fullmatch(name):
        raise ValueError("invalid detached checkpoint pointer")
    directory = root/name
    manifest_path = directory/_MANIFEST
    if _sha(manifest_path) != pointer.get("manifest_sha256"):
        raise ValueError("detached checkpoint manifest hash mismatch")
    manifest = _read(manifest_path)
    parent = manifest.get("parent")
    kind = manifest.get("kind")
    if (manifest.get("schema") != "vkm.detached-checkpoint-generation/1" or
            manifest.get("generation") != name or manifest.get("accepted") is not True or
            (parent is not None and (not isinstance(parent, str) or not _GENERATION.fullmatch(parent) or parent == name)) or
            kind not in _FILES or not isinstance(manifest.get("files"), dict)):
        raise ValueError("invalid accepted detached checkpoint manifest")
    admission = directory/_ADMISSION if _ADMISSION in manifest["files"] else None
    expected = set(_FILES[kind])
    if kind == "native" and admission is not None:
        expected.add(_ADMISSION)
    if set(manifest["files"]) != expected:
        raise ValueError("invalid accepted detached checkpoint members")
    for member, digest in manifest["files"].items():
        if _sha(directory/member) != digest:
            raise ValueError(f"detached checkpoint file hash mismatch: {member}")
    return CheckpointGeneration(name, parent, kind, directory/_PAYLOAD, pointer["manifest_sha256"], admission)


def resolve_generation(root):
    """Resolve CURRENT once. Retained generations remain valid for older readers."""
    root = Path(root)
    try:
        pointer = _read(root/_POINTER)
    except FileNotFoundError:
        return None
    return _existing_generation(root, pointer)


def reopen_generation(root, generation, manifest_sha256):
    """Reopen an ancestor using its recorded identity without moving CURRENT."""
    return _existing_generation(Path(root), dict(schema="vkm.detached-checkpoint-pointer/1",
                                                  generation=generation, manifest_sha256=manifest_sha256))


def commit_generation(root, *, expected_parent, kind, write_payload, validate_payload, on_phase=None,
                      admission=None):
    """Publish a validated, detached checkpoint. A compare-and-swap checks lineage.

    The caller supplies the existing serializer and cold reader for `kind`.
    `write_payload(path, phase_callback)` writes into an unseen generation.
    Its payload and, for grouped history, the original sidecar stay unchanged.
    """
    root = Path(root)
    if kind not in _FILES:
        raise ValueError("unsupported detached checkpoint kind")
    if admission is not None and (kind != "native" or not isinstance(admission, dict)):
        raise ValueError("only a native generation can carry a structured admission receipt")
    if not root.is_dir():
        raise FileNotFoundError("create a dedicated detached generation directory first")
    notify = on_phase if on_phase is not None else lambda _: None

    with _exclusive_writer(root):
        current = resolve_generation(root)
        current_id = None if current is None else current.generation
        if current_id != expected_parent or (current is not None and current.kind != kind):
            raise ValueError("stale detached checkpoint parent or changed format")
        name = "gen-" + uuid4().hex
        directory = root/name
        directory.mkdir()
        notify("generation_allocated")
        payload = directory/_PAYLOAD
        write_payload(payload, notify)
        validate_payload(payload)

        members = _FILES[kind]
        if admission is not None:
            _write(directory/_ADMISSION, admission)
            members = (*members, _ADMISSION)
        files = {member: _sha(directory/member) for member in members}
        _write(directory/_MANIFEST, dict(schema="vkm.detached-checkpoint-generation/1",
                generation=name, parent=current_id, kind=kind, accepted=True, files=files))
        _sync_directory(directory)
        _sync_directory(root)
        notify("manifest_staged")
        manifest_sha = _sha(directory/_MANIFEST)
        pointer = dict(schema="vkm.detached-checkpoint-pointer/1", generation=name, manifest_sha256=manifest_sha)
        pending = root/("." + name + ".pointer")
        try:
            _write(pending, pointer)
            _existing_generation(root, pointer)
            notify("before_pointer_replace")
            os.replace(pending, root/_POINTER)
            _sync_directory(root)
            notify("after_pointer_replace")
        finally:
            notify("before_cleaning_pointer_temp")
            pending.unlink(missing_ok=True)
            notify("after_cleaning_pointer_temp")
        return CheckpointGeneration(name, current_id, kind, payload, manifest_sha,
                                    directory/_ADMISSION if admission is not None else None)


def write_history_generation(model, root, state, *, expected_parent, on_phase=None):
    """Keep the original grouped serializer, full material memory, and cold reader."""
    def writer(path, notify):
        write_raw_checkpoint(model, path, state, on_phase=notify)

    return commit_generation(root, expected_parent=expected_parent, kind="grouped",
                             write_payload=writer, validate_payload=model.reopen, on_phase=on_phase)
