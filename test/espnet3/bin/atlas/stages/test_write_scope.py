"""Stage write-scope defaults and enforcement for agent-driven skill stages."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from espnet3.bin.atlas.core.graph import load_graph
from espnet3.bin.atlas.core.models import AgentResponse
from espnet3.bin.atlas.stages.skill import SkillStage, resolve_write_scope
from test.espnet3.bin.atlas.stages.test_skill import _graph_path, _stage_context

IMPLEMENT = "implement_code"


def _patch(path, old="old", new="new"):
    return (
        f'<file path="{path}">\n--- a/{path}\n+++ b/{path}\n'
        f"@@ -1 +1 @@\n-{old}\n+{new}\n</file>\n"
    )


class _Agent:
    def __init__(self, patches=""):
        self.patches = patches
        self.request = None

    def run(self, request, artifact_dir=None):
        self.request = request
        structured = {"status": "success", "message": "ok"}
        if "patches" in request.output_schema["properties"]:
            structured["patches"] = self.patches
        for key in request.output_schema["properties"]:
            structured.setdefault(key, [] if key.startswith("files_") else "x")
        structured["packages_added"] = []
        return AgentResponse(
            status="success", message="ok", content="", structured=structured
        )


def _node(application, name):
    return load_graph(_graph_path(application)).nodes[name]


@pytest.mark.parametrize(
    "application", ["hyperparameter_search", "architecture_search"]
)
def test_every_packaged_skill_node_has_the_intended_scope(application, tmp_path):
    graph = load_graph(_graph_path(application))
    recipe, study = tmp_path / "recipe", tmp_path / "study"
    for name, node in graph.nodes.items():
        if not node.skill:
            continue
        scope = resolve_write_scope(node, None, recipe, study)
        if node.skill.endswith("implement_code"):
            assert scope == (recipe, ["."]), name  # implementation: recipe-only
        elif "file_write" in node.allowed_actions:
            assert scope == (study, ["."]), name  # other skills: experiment-only
        else:
            assert scope is None, name  # agent stays read-only


def test_read_only_skill_gets_no_patch_field_and_a_read_only_request(tmp_path):
    agent = _Agent()
    node = _node("hyperparameter_search", "research_context")
    context = _stage_context(tmp_path, node=node, agent=agent)

    SkillStage().run(context)

    assert agent.request.write_access == "read_only"
    assert agent.request.allowed_actions == ["read_only"]
    assert "patches" not in agent.request.output_schema["properties"]
    assert "patch_root" not in agent.request.context_files


def test_implement_code_defaults_to_recipe_and_applies_multiple_patches(tmp_path):
    node = _node("hyperparameter_search", IMPLEMENT)
    agent = _Agent(_patch("src/a.py", new="A") + _patch("conf/c.yaml", new="C"))
    context = _stage_context(tmp_path, node=node, agent=agent)
    for rel in ("src/a.py", "conf/c.yaml"):
        (context.recipe_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (context.recipe_dir / rel).write_text("old\n")

    result = SkillStage().run(context)

    assert result.status == "success"
    assert result.payload["files_written"] == ["src/a.py", "conf/c.yaml"]
    assert (context.recipe_dir / "src/a.py").read_text() == "A\n"
    assert (context.recipe_dir / "conf/c.yaml").read_text() == "C\n"
    assert agent.request.write_access == "read_only"
    assert "terminal" not in agent.request.allowed_actions
    assert "patches" in agent.request.output_schema["required"]
    assert json.loads(agent.request.context_files["patch_allowed_dirs"]) == ["."]


def test_implement_code_honors_a_narrower_allowlist_with_no_partial_writes(tmp_path):
    node = _node("hyperparameter_search", IMPLEMENT)
    agent = _Agent(_patch("src/a.py", new="A") + _patch("conf/c.yaml", new="C"))
    context = _stage_context(tmp_path, node=node, agent=agent)
    context.config = OmegaConf.create(
        {"atlas": {"code_edit": {"allowed_dirs": ["src"]}}}
    )
    for rel in ("src/a.py", "conf/c.yaml"):
        (context.recipe_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (context.recipe_dir / rel).write_text("old\n")

    result = SkillStage().run(context)

    assert result.status == "failure"
    assert "nothing written" in result.message
    assert (context.recipe_dir / "src/a.py").read_text() == "old\n"
    assert (context.recipe_dir / "conf/c.yaml").read_text() == "old\n"


def test_implement_code_rejects_an_allowlist_escaping_the_recipe(tmp_path):
    node = _node("hyperparameter_search", IMPLEMENT)
    agent = _Agent()
    context = _stage_context(tmp_path, node=node, agent=agent)
    context.config = OmegaConf.create(
        {"atlas": {"code_edit": {"allowed_dirs": ["../x"]}}}
    )

    result = SkillStage().run(context)

    assert result.status == "failure"
    assert agent.request is None


def test_file_writing_skill_is_confined_to_the_experiment_root(tmp_path):
    node = _node("hyperparameter_search", "analyze")
    agent = _Agent(_patch("notes.md", new="n") + _patch("../recipe/src/a.py"))
    context = _stage_context(tmp_path, node=node, agent=agent)
    (context.study_dir / "notes.md").write_text("old\n")
    (context.recipe_dir / "src").mkdir()
    (context.recipe_dir / "src/a.py").write_text("old\n")

    result = SkillStage().run(context)

    assert result.status == "failure"
    assert (context.study_dir / "notes.md").read_text() == "old\n"
    assert (context.recipe_dir / "src/a.py").read_text() == "old\n"


def test_file_writing_skill_patch_inside_experiment_root_is_applied(tmp_path):
    node = _node("hyperparameter_search", "analyze")
    agent = _Agent(_patch("notes.md", new="n"))
    context = _stage_context(tmp_path, node=node, agent=agent)
    (context.study_dir / "notes.md").write_text("old\n")

    result = SkillStage().run(context)

    assert result.status == "success"
    assert (context.study_dir / "notes.md").read_text() == "n\n"
    assert context.recipe_dir not in context.study_dir.parents


def test_skill_without_file_write_has_no_write_scope(tmp_path):
    node = _node("hyperparameter_search", "update_knowledge")
    assert resolve_write_scope(node, SimpleNamespace(), "r", "s") is None
