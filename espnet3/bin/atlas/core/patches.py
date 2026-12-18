"""Validate and atomically apply a batch of agent-authored git patches.

A read-only agent cannot write files itself; it returns one or more
``<file path="relative/path">git patch</file>`` blocks and Python applies them.
The whole batch is validated before anything is written and applied all or
nothing: a malformed or out-of-scope batch raises :class:`PatchError` and leaves
every file untouched.

Rules enforced for every patch:

* the declared path and the path in the patch headers must agree;
* paths are relative, free of ``..``, ``.git``, backslashes and NUL, and must
  resolve (following symlinks) inside one of the allowed roots;
* an existing symlink is never a valid target;
* only creating or modifying a regular file is accepted: renames, copies,
  deletions, mode changes and binary patches are rejected;
* a path may appear once per batch.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

_BLOCK_RE = re.compile(
    r'<file\s+path="(?P<path>[^"]*)">\n?(?P<body>.*?)</file>', re.DOTALL
)
_OPEN_RE = re.compile(r"<file[\s>]")
_ALLOWED_EXTENDED = re.compile(
    r"^(index [0-9a-f]+\.\.[0-9a-f]+( 100644)?|new file mode 100644)$"
)
_DEV_NULL = "/dev/null"


PATCH_SCHEMA = {
    "type": "string",
    "description": (
        'Zero or more <file path="relative/path">git patch</file> blocks, one '
        "per file, each a unified git diff (--- a/<path>, +++ b/<path>; "
        "--- /dev/null for a new file). No renames, deletions, mode changes or "
        "binary files. Empty string when no file change is needed."
    ),
}

PATCH_INSTRUCTIONS = (
    "You are read-only and cannot write files. Return every file change in "
    'the `patches` field as <file path="relative/path">git patch</file> '
    "blocks (paths relative to the stated root). The whole batch is "
    "rejected, and nothing is written, if any path or patch is invalid or "
    "outside the allowed directories."
)


class PatchError(ValueError):
    """The patch batch is malformed or reaches outside the allowed scope."""


@dataclass(frozen=True)
class FilePatch:
    """One parsed patch: the declared path, the header path and the patch text."""

    declared: str
    actual: str
    text: str
    creates: bool


def resolve_allowed_roots(base: Path, allowed_dirs) -> list[Path]:
    """Resolve ``allowed_dirs`` (relative to ``base``) to absolute roots.

    Args:
        base: Trusted root (recipe dir, or the experiment dir for skills).
        allowed_dirs: Relative directories; ``["."]`` means all of ``base``.

    Returns:
        list[Path]: Resolved roots, each inside ``base``.

    Raises:
        PatchError: If an entry is absolute, escapes ``base`` or is empty.
    """
    base = Path(base).resolve()
    roots = []
    for entry in allowed_dirs or []:
        text = str(entry)
        if not text or os.path.isabs(text) or "\\" in text or "\x00" in text:
            raise PatchError(f"Invalid allowed directory: {entry!r}")
        root = (base / text).resolve()
        if not (root == base or root.is_relative_to(base)):
            raise PatchError(f"Allowed directory escapes its root: {entry!r}")
        roots.append(root)
    if not roots:
        raise PatchError("No allowed directory is configured")
    return roots


def _check_path(raw: str, base: Path, roots: list[Path]) -> Path:
    """Return the resolved target for ``raw`` or raise ``PatchError``."""
    if not raw or raw != raw.strip() or "\\" in raw or "\x00" in raw:
        raise PatchError(f"Invalid patch path: {raw!r}")
    path = Path(raw)
    if path.is_absolute() or raw.startswith("~"):
        raise PatchError(f"Absolute patch path is not allowed: {raw!r}")
    if any(part in ("..", ".", "", ".git") for part in raw.split("/")):
        raise PatchError(f"Patch path must be a clean relative path: {raw!r}")
    lexical = base / path
    probe = lexical
    while probe != base:
        if probe.is_symlink():
            raise PatchError(f"Patch path crosses a symlink: {raw!r}")
        probe = probe.parent
    target = lexical.resolve()
    if not any(target == root or target.is_relative_to(root) for root in roots):
        raise PatchError(f"Patch path is outside the allowed scope: {raw!r}")
    if target.is_dir():
        raise PatchError(f"Patch path is a directory: {raw!r}")
    return target


def _strip_prefix(name: str, prefix: str) -> str:
    """Drop the ``a/`` or ``b/`` prefix of a header path."""
    name = name.split("\t")[0]
    if not name.startswith(prefix):
        raise PatchError(f"Patch header path lacks {prefix!r} prefix: {name!r}")
    return name[len(prefix) :]


def _inspect(declared: str, text: str) -> FilePatch:
    """Parse one patch's headers, requiring exactly one create/modify file."""
    lines = text.splitlines()
    diffs = [i for i, line in enumerate(lines) if line.startswith("diff --git ")]
    minus = [i for i, line in enumerate(lines) if line.startswith("--- ")]
    plus = [i for i, line in enumerate(lines) if line.startswith("+++ ")]
    if len(minus) != 1 or len(plus) != 1 or len(diffs) > 1:
        raise PatchError(f"Patch for {declared!r} must change exactly one file")
    if minus[0] + 1 != plus[0]:
        raise PatchError(f"Malformed patch headers for {declared!r}")
    start = diffs[0] if diffs else minus[0]
    for line in lines[:start]:
        if line.strip():
            raise PatchError(f"Unexpected text before the patch for {declared!r}")
    creates = False
    if diffs:
        head = lines[diffs[0]][len("diff --git ") :]
        for line in lines[diffs[0] + 1 : minus[0]]:
            if not _ALLOWED_EXTENDED.match(line):
                raise PatchError(
                    f"Unsupported patch header for {declared!r}: {line!r}"
                    " (renames, copies, deletes and mode changes are rejected)"
                )
            creates = creates or line.startswith("new file mode")
    old, new = lines[minus[0]][4:], lines[plus[0]][4:]
    if new.split("\t")[0] == _DEV_NULL:
        raise PatchError(f"Deleting files is not allowed: {declared!r}")
    if old.split("\t")[0] == _DEV_NULL:
        creates = True
    actual = _strip_prefix(new, "b/")
    if old.split("\t")[0] != _DEV_NULL and _strip_prefix(old, "a/") != actual:
        raise PatchError(f"Patch for {declared!r} renames a file")
    if diffs and head != f"a/{actual} b/{actual}":
        raise PatchError(f"diff --git header disagrees with the path {actual!r}")
    if any(line.startswith(("GIT binary patch", "Binary files")) for line in lines):
        raise PatchError(f"Binary patches are not allowed: {declared!r}")
    if actual != declared:
        raise PatchError(
            f"Declared path {declared!r} differs from patch target {actual!r}"
        )
    if not text.endswith("\n"):
        text += "\n"
    return FilePatch(declared, actual, text, creates)


def apply_optional_patches(base: Path, allowed_dirs, text: str) -> list[str]:
    """Like :func:`apply_patch_batch`, but an empty batch means no change."""
    if not str(text or "").strip():
        return []
    return apply_patch_batch(base, allowed_dirs, text)


def parse_patch_batch(text: str) -> list[FilePatch]:
    """Parse ``<file path="...">git patch</file>`` blocks, failing on any defect.

    Args:
        text: Agent output made of one or more blocks (surrounding whitespace
            is ignored; any other text is malformed).

    Returns:
        list[FilePatch]: The patches in order.

    Raises:
        PatchError: If the text has no block, stray text, an unclosed block or
            a malformed patch.
    """
    if not isinstance(text, str) or not text.strip():
        raise PatchError("Patch batch is empty")
    patches = []
    position = 0
    for match in _BLOCK_RE.finditer(text):
        if text[position : match.start()].strip():
            raise PatchError("Unexpected text outside <file> blocks")
        position = match.end()
        patches.append(_inspect(match.group("path"), match.group("body")))
    if text[position:].strip():
        raise PatchError("Unexpected or unclosed text after the last <file> block")
    if not patches or len(_OPEN_RE.findall(text)) != len(patches):
        raise PatchError("Malformed <file> blocks")
    return patches


def _git_apply(cwd: Path, patch: FilePatch) -> None:
    """Apply one patch inside ``cwd`` with ``git apply``."""
    proc = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-p1", "-"],
        cwd=cwd,
        input=patch.text,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise PatchError(
            f"Patch for {patch.declared!r} does not apply: {proc.stderr.strip()}"
        )


def apply_patch_batch(base: Path, allowed_dirs, text: str) -> list[str]:
    """Validate and apply a patch batch atomically.

    Every declared and actual target is checked against the allowed roots, all
    patches are applied to a scratch copy first, and only when all succeed are
    the results moved into place (with rollback if a move fails).

    Args:
        base: Trusted root the patch paths are relative to.
        allowed_dirs: Directories, relative to ``base``, that may be written.
        text: The agent's ``<file>`` blocks.

    Returns:
        list[str]: Relative paths written, in order.

    Raises:
        PatchError: If anything is malformed or out of scope; nothing is
            written in that case.
    """
    base = Path(base).resolve()
    roots = resolve_allowed_roots(base, allowed_dirs)
    patches = parse_patch_batch(text)
    seen = set()
    targets = {}
    for patch in patches:
        if patch.actual in seen:
            raise PatchError(f"Path appears twice in one batch: {patch.actual!r}")
        seen.add(patch.actual)
        targets[patch.actual] = _check_path(patch.actual, base, roots)
        if patch.creates == targets[patch.actual].exists():
            state = "already exists" if patch.creates else "does not exist"
            raise PatchError(f"Patch target {patch.actual!r} {state}")
    with tempfile.TemporaryDirectory(prefix="atlas_patch_") as scratch_name:
        scratch = Path(scratch_name)
        for rel, target in targets.items():
            if target.exists():
                (scratch / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, scratch / rel)
        for patch in patches:
            _git_apply(scratch, patch)
        produced = sorted(
            str(p.relative_to(scratch)) for p in scratch.rglob("*") if p.is_file()
        )
        if produced != sorted(targets):
            raise PatchError("Applied patches touched files outside the declared set")
        _commit(scratch, targets)
    return list(targets)


def _commit(scratch: Path, targets: dict[str, Path]) -> None:
    """Move patched files into place; restore the originals if any move fails."""
    backups: dict[Path, bytes | None] = {}
    temp_name = None
    try:
        for rel, target in targets.items():
            backups[target] = target.read_bytes() if target.exists() else None
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(dir=target.parent, prefix=".atlas_")
            os.close(fd)
            shutil.copyfile(scratch / rel, temp_name)
            os.replace(temp_name, target)
            temp_name = None
    except BaseException:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
        for target, data in backups.items():
            if data is None:
                target.unlink(missing_ok=True)
            else:
                target.write_bytes(data)
        raise
