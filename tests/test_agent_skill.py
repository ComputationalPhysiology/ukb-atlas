"""The agent skill in plugins/ukb-atlas: manifests, portability, that every function,
argument and command it names exists, and that the defaults of `clip` it warns about are still
there. The examples are not run."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import re
from pathlib import Path
from typing import Any

import pytest

import ukb
import ukb.atlas
import ukb.clip
import ukb.mesh
import ukb.pointcloud
import ukb.surface
from ukb.cli import get_parser

# Every test here checks the agent skill: deselect them all with `pytest -m "not agent_skill"`.
pytestmark = pytest.mark.agent_skill

ROOT = Path(__file__).resolve().parents[1]
REPO = "ukb-atlas"
SKILL_NAME = "ukb-atlas-meshing"
PLUGIN_DIR = ROOT / "plugins" / REPO
SKILL_DIR = PLUGIN_DIR / "skills" / SKILL_NAME
IMPORT_NAME = "ukb"
CLI_PROG = "ukb-atlas"

# The names the skill's code uses for the package and its modules
NAMESPACE: dict[str, Any] = {
    "ukb": ukb,
    "ukb.surface": ukb.surface,
    "ukb.clip": ukb.clip,
    "ukb.mesh": ukb.mesh,
    "ukb.atlas": ukb.atlas,
    "ukb.pointcloud": ukb.pointcloud,
}

# The skills of the related packages, by repository: the skill has to point to each of them
RELATED = {
    "ComputationalPhysiology/cardiac-geometries-core": "cardiac-geometries-core-meshing",
    "ComputationalPhysiology/cardiac-geometriesx": "cardiac-geometries",
    "finsberg/fenicsx-ldrb": "ldrb-fibers",
    "ComputationalPhysiology/fenicsx-warp": "mesh-warping",
    "ComputationalPhysiology/cardiac-coordinates": "ventricular-coordinates",
}

# Tool names of one agent, which the skill should not depend on
FORBIDDEN_TOOL_NAMES = ("AskUserQuestion", "TodoWrite", "WebFetch", "WebSearch", "Claude Code")


def _read(name: str) -> str:
    return (SKILL_DIR / name).read_text(encoding="utf-8")


def _skill_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(SKILL_DIR.glob("*.md")))


def _prose(text: str) -> str:
    return re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)


def _blocks(text: str, language: str) -> list[str]:
    return re.findall(rf"^```{language}\n(.*?)^```", text, flags=re.M | re.S)


def _inline_code(text: str) -> list[str]:
    return re.findall(r"`([^`\n]+)`", _prose(text))


def _code(text: str) -> list[str]:
    return [*_blocks(text, "python"), *_blocks(text, "bash"), *_inline_code(text)]


# --- Manifests and portability ---------------------------------------------------------------


def test_manifests():
    """The marketplace lists the plugin. Neither has a version, so that installs follow the
    repository's commits."""
    marketplace = json.loads(
        (ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8")
    )
    plugin = json.loads((PLUGIN_DIR / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    (entry,) = marketplace["plugins"]
    assert marketplace["name"] == entry["name"] == plugin["name"] == REPO
    assert marketplace["owner"]["name"]
    assert entry["source"] == f"./plugins/{REPO}"
    assert "version" not in entry and "version" not in plugin


def test_frontmatter_is_portable():
    text = _read("SKILL.md")
    assert text.startswith("---\n")
    lines = text.split("---\n", 2)[1].splitlines()
    meta = {k.strip(): v.strip() for k, _, v in (line.partition(":") for line in lines)}
    assert set(meta) == {"name", "description"}
    assert meta["name"] == SKILL_NAME
    assert 0 < len(meta["description"]) <= 1024
    # An unquoted YAML value cannot hold these
    assert ": " not in meta["description"] and " #" not in meta["description"]
    assert len(text.splitlines()) < 500


def test_no_agent_specific_names():
    text = _skill_text()
    hits = [name for name in FORBIDDEN_TOOL_NAMES if name in text]
    assert not hits, f"names of one agent in the skill: {hits}"


def test_relative_links_resolve():
    for path in SKILL_DIR.glob("*.md"):
        for target in re.findall(r"\]\(([^)\s#]+)", _prose(path.read_text(encoding="utf-8"))):
            if not re.match(r"[a-z]+:", target):
                assert (path.parent / target).exists(), f"{path.name}: broken link {target}"


def test_points_to_the_related_skills():
    section = _read("SKILL.md").split("\n## Related skills\n", 1)[1].split("\n## ", 1)[0]
    for repository, skill in RELATED.items():
        assert repository in section and f"**{skill}**" in section, f"{skill} is missing"


# --- Names -----------------------------------------------------------------------------------


def test_package_names_exist():
    """Every dotted name of the package in the skill exists."""
    heads = "|".join(sorted(NAMESPACE, key=len, reverse=True))
    pattern = rf"(?<![\w/.-])({heads})((?:\.[A-Za-z_]\w*)+)(?![\w/])"
    names = {m for span in _code(_skill_text()) for m in re.findall(pattern, span)}
    assert names, f"the skill should name functions of {IMPORT_NAME}"
    bad = []
    for head, rest in sorted(names):
        obj = NAMESPACE[head]
        for attribute in rest[1:].split("."):
            if inspect.ismodule(obj) and not hasattr(obj, attribute):
                try:
                    importlib.import_module(f"{obj.__name__}.{attribute}")
                except ImportError:
                    pass
            if not hasattr(obj, attribute):
                bad.append(head + rest)
                break
            obj = getattr(obj, attribute)
    assert not bad, f"names that do not exist: {bad}"


def _lookup(node: ast.AST, names: dict[str, Any]) -> Any:
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute):
        return getattr(_lookup(node.value, names), node.attr, None)
    return None


def test_python_calls_match_the_signatures():
    """Every call into the package in the Python examples binds to the function's signature."""
    checked, bad = 0, []
    for block in _blocks(_skill_text(), "python"):
        tree = ast.parse(block)
        names = dict(NAMESPACE)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] == IMPORT_NAME:
                    module = importlib.import_module(node.module)
                    names.update({a.asname or a.name: getattr(module, a.name) for a in node.names})
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function = _lookup(node.func, names)
            if not callable(function):
                continue
            if any(isinstance(a, ast.Starred) for a in node.args) or any(
                k.arg is None for k in node.keywords
            ):
                continue
            checked += 1
            keywords = {str(k.arg): None for k in node.keywords}
            signature = inspect.signature(function)
            try:
                signature.bind(*node.args, **keywords)
            except TypeError as e:
                bad.append(f"{ast.unparse(node.func)}: {e}")
            # A **kwargs would hide a misspelt argument
            unknown = keywords.keys() - signature.parameters.keys()
            bad += [f"{ast.unparse(node.func)}: no argument {k}" for k in unknown]
    assert checked, "the skill should show calls into the package"
    assert not bad, bad


def _functions() -> list[Any]:
    out = []
    for obj in NAMESPACE.values():
        members = vars(obj).values() if inspect.ismodule(obj) else [obj]
        for member in members:
            if inspect.isclass(member):
                out += [f for f in vars(member).values() if inspect.isfunction(f)]
            elif inspect.isfunction(member):
                out.append(member)
    return out


def test_inline_arguments_exist():
    """Every argument in the text (`order=2`) is an argument of a function of the package."""
    known = {name for f in _functions() for name in inspect.signature(f).parameters}
    text = _prose(_skill_text())
    used = set(re.findall(r"`([a-z]\w*)=[^`\n]*`", text))
    unknown = used - known
    assert not unknown, f"arguments that do not exist: {sorted(unknown)}"


def _commands() -> dict[str, set[str]]:
    """The options of each command of the command line ("" when it has no subcommands)."""
    actions = get_parser()._subparsers._group_actions  # type: ignore[union-attr]
    (subparsers,) = actions
    return {
        name: {o for a in parser._actions for o in a.option_strings}
        for name, parser in subparsers.choices.items()  # type: ignore[union-attr]
    }


def test_command_lines_exist():
    commands = _commands()
    calls = []
    for span in _code(_skill_text()):
        for line in span.replace("\\\n", " ").splitlines():
            match = re.search(rf"(?:^|\s){CLI_PROG}((?:\s+\S+)+)", line.split(" #", 1)[0])
            if match:
                calls.append(match.group(1).split())
    assert calls, f"the skill should show {CLI_PROG} commands"
    bad = []
    for tokens in calls:
        command = "" if "" in commands else tokens[0]
        if command.startswith("-"):
            continue
        if command not in commands:
            bad.append(f"no command {command}")
            continue
        options = {t.split("=", 1)[0] for t in tokens if re.match(r"--?[a-zA-Z]", t)}
        bad += [f"{command} {o}" for o in options - commands[command] - {"--help"}]
    every = set().union(*commands.values()) | {"--help", "--skill"}
    inline = {s.split()[0] for s in _inline_code(_skill_text()) if re.match(r"--\w", s)}
    bad += sorted(inline - every)
    assert not bad, f"commands or options that do not exist: {bad}"


# --- Behaviour -------------------------------------------------------------------------------


def test_clip_smooths_by_default_only_in_python():
    """gotchas.md warns about this: update it when the defaults agree."""
    assert inspect.signature(ukb.clip.main).parameters["smooth"].default is True
    assert get_parser().parse_args(["clip", "folder"]).smooth is False


def test_marker_table():
    """The geometries in the table of meshes.md are those `surf` takes."""
    rows = re.findall(r"^\| `([\w-]+)` \|", _read("meshes.md"), flags=re.M)
    signature = _commands_choices("surf", "--geometry")
    assert set(rows) >= set(signature)


def _commands_choices(command: str, option: str) -> list[str]:
    (subparsers,) = get_parser()._subparsers._group_actions  # type: ignore[union-attr]
    parser = subparsers.choices[command]  # type: ignore[index, call-overload]
    (action,) = (a for a in parser._actions if option in a.option_strings)
    return list(action.choices)
