"""Tests for the validated, all-or-nothing patch batch applier."""

from __future__ import annotations

import os

import pytest

from espnet3.bin.atlas.core.patches import (
    PatchError,
    apply_optional_patches,
    apply_patch_batch,
    parse_patch_batch,
    resolve_allowed_roots,
)


def modify(path, old="old", new="new", declared=None):
    return (
        f'<file path="{declared or path}">\n--- a/{path}\n+++ b/{path}\n'
        f"@@ -1 +1 @@\n-{old}\n+{new}\n</file>\n"
    )


def create(path, text="x", declared=None):
    return (
        f'<file path="{declared or path}">\n--- /dev/null\n+++ b/{path}\n'
        f"@@ -0,0 +1 @@\n+{text}\n</file>\n"
    )


@pytest.fixture
def root(tmp_path):
    base = tmp_path / "recipe"
    (base / "src").mkdir(parents=True)
    (base / "conf").mkdir()
    (base / "src" / "a.py").write_text("old\n")
    (base / "src" / "b.py").write_text("old\n")
    (base / "conf" / "c.yaml").write_text("old\n")
    return base


def snapshot(base):
    return {
        str(p.relative_to(base)): p.read_bytes()
        for p in sorted(base.rglob("*"))
        if p.is_file()
    }


def test_multiple_patches_are_applied_together(root):
    batch = modify("src/a.py", new="A") + modify("src/b.py", new="B")
    batch += create("src/sub/new.py", "fresh")

    written = apply_patch_batch(root, ["src"], batch)

    assert written == ["src/a.py", "src/b.py", "src/sub/new.py"]
    assert (root / "src/a.py").read_text() == "A\n"
    assert (root / "src/b.py").read_text() == "B\n"
    assert (root / "src/sub/new.py").read_text() == "fresh\n"


def test_default_root_covers_the_whole_recipe(root):
    apply_patch_batch(root, ["."], modify("conf/c.yaml", new="C"))
    assert (root / "conf/c.yaml").read_text() == "C\n"


@pytest.mark.parametrize(
    "batch",
    [
        modify("conf/c.yaml"),  # outside the narrower allowlist
        modify("/etc/passwd"),  # absolute
        modify("../escape.py"),  # traversal
        modify("src/../conf/c.yaml"),  # traversal hidden in the middle
        modify(".git/config"),  # repository metadata
        modify("src/a.py", declared="src/b.py"),  # declared != actual
        modify("src\\a.py"),  # backslash
    ],
)
def test_denied_path_rejects_whole_batch_without_partial_writes(root, batch):
    before = snapshot(root)
    good = modify("src/a.py", new="CHANGED")

    with pytest.raises(PatchError):
        apply_patch_batch(root, ["src"], good + batch)

    assert snapshot(root) == before
    assert not (root.parent / "escape.py").exists()


def test_failing_hunk_in_a_later_patch_leaves_earlier_files_untouched(root):
    before = snapshot(root)
    batch = modify("src/a.py", new="A") + modify("src/b.py", old="WRONG", new="B")

    with pytest.raises(PatchError, match="does not apply"):
        apply_patch_batch(root, ["src"], batch)

    assert snapshot(root) == before


def test_symlink_escape_is_rejected(root, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.py").write_text("old\n")
    os.symlink(outside, root / "src" / "link")
    os.symlink(outside / "x.py", root / "src" / "file_link.py")

    with pytest.raises(PatchError):
        apply_patch_batch(root, ["src"], modify("src/link/x.py"))
    with pytest.raises(PatchError):
        apply_patch_batch(root, ["src"], modify("src/file_link.py"))

    assert (outside / "x.py").read_text() == "old\n"


def test_allowed_dir_that_is_a_symlink_out_of_the_root_is_rejected(root, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, root / "escape")

    with pytest.raises(PatchError, match="escapes"):
        resolve_allowed_roots(root, ["escape"])
    with pytest.raises(PatchError):
        resolve_allowed_roots(root, ["../recipe_sibling"])
    with pytest.raises(PatchError):
        resolve_allowed_roots(root, ["/tmp"])
    with pytest.raises(PatchError):
        resolve_allowed_roots(root, [])


RENAME = (
    '<file path="src/new.py">\ndiff --git a/src/a.py b/src/new.py\n'
    "similarity index 100%\nrename from src/a.py\nrename to src/new.py\n</file>\n"
)
MODE = (
    '<file path="src/a.py">\ndiff --git a/src/a.py b/src/a.py\n'
    "old mode 100644\nnew mode 100755\n--- a/src/a.py\n+++ b/src/a.py\n"
    "@@ -1 +1 @@\n-old\n+new\n</file>\n"
)
DELETE = (
    '<file path="src/a.py">\n--- a/src/a.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n'
    "</file>\n"
)
BINARY = (
    '<file path="src/a.py">\ndiff --git a/src/a.py b/src/a.py\n'
    "GIT binary patch\nliteral 0\n</file>\n"
)
RENAME_BY_HEADERS = (
    '<file path="src/b2.py">\n--- a/src/a.py\n+++ b/src/b2.py\n'
    "@@ -1 +1 @@\n-old\n+new\n</file>\n"
)
TWO_FILES = (
    '<file path="src/a.py">\n--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-old\n+n\n'
    "--- a/conf/c.yaml\n+++ b/conf/c.yaml\n@@ -1 +1 @@\n-old\n+n\n</file>\n"
)


@pytest.mark.parametrize(
    "batch",
    [RENAME, MODE, DELETE, BINARY, RENAME_BY_HEADERS, TWO_FILES],
    ids=["rename", "mode", "delete", "binary", "header-rename", "two-files"],
)
def test_unintended_rename_metadata_and_multi_file_patches_are_rejected(root, batch):
    before = snapshot(root)

    with pytest.raises(PatchError):
        apply_patch_batch(root, ["."], batch)

    assert snapshot(root) == before


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   \n",
        "just prose",
        "intro\n" + modify("src/a.py"),
        modify("src/a.py") + "trailing prose",
        modify("src/a.py").replace("</file>", ""),  # unclosed
        modify("src/a.py") + '<file path="src/b.py">\n--- a/src/b.py',  # unclosed 2nd
        modify("src/a.py") + modify("src/a.py"),  # same path twice
        create("src/a.py"),  # create over an existing file
        modify("src/missing.py"),  # modify a missing file
    ],
)
def test_malformed_batches_fail_closed(root, text):
    before = snapshot(root)

    with pytest.raises(PatchError):
        apply_patch_batch(root, ["src"], text)

    assert snapshot(root) == before


def test_parse_reports_declared_and_actual_paths():
    (patch,) = parse_patch_batch(modify("src/a.py"))
    assert (patch.declared, patch.actual, patch.creates) == (
        "src/a.py",
        "src/a.py",
        False,
    )


def test_empty_batch_is_a_no_op_only_for_the_optional_helper(root):
    assert apply_optional_patches(root, ["src"], "") == []
    assert apply_optional_patches(root, ["src"], "  \n") == []
    with pytest.raises(PatchError):
        apply_patch_batch(root, ["src"], "")


def test_move_failure_rolls_back_files_already_replaced(root, monkeypatch):
    before = snapshot(root)
    real_replace = os.replace
    calls = []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) == 2:
            raise OSError("disk full")
        return real_replace(src, dst)

    monkeypatch.setattr("espnet3.bin.atlas.core.patches.os.replace", flaky)

    with pytest.raises(OSError):
        apply_patch_batch(
            root, ["src"], modify("src/a.py", new="A") + modify("src/b.py", new="B")
        )

    assert snapshot(root) == before
