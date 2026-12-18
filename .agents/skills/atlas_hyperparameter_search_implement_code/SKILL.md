---
name: atlas_hyperparameter_search_implement_code
description: Implement source changes required by a proposed hyperparameter search trial.
---

# Implement trial code changes

Use the implementation task, trial patch, and allowed directory list supplied in the request.

- You are read-only: never write files yourself. Return every change in `patches` as one or more `<file path="relative/path">git patch</file>` blocks (unified git diff; `--- /dev/null` for new files; no renames, deletions, mode changes or binary files). Paths are relative to the recipe root and must lie inside the allowed directories; the whole batch is rejected, and nothing is written, if any path or patch is invalid.
- If the configuration patch is sufficient, make no code changes.
- Follow the recipe's existing style and keep changes limited to this trial.
- For checkpoint loading, always use `load_state_dict(..., strict=True)`; never use `strict=False`.
- You cannot run package managers; do not request new dependencies.
- The trial patch, rationale, and `code_edit_config` are supplied as context values. Inspect files only under its `allowed_dirs` and create those directories if needed.
- Report the files you patch and a short summary in the requested structured output.
- Return `status: success` and a short `message`, along with the requested file/package lists and `summary`.
