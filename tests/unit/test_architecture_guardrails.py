"""Deterministic architectural guardrails enforced on every pytest run.

These checks catch mechanical seam violations immediately during implementation
instead of waiting for human/LLM code review:
1. External code and tests must not bypass deepened packages' public seams
   by importing private ``._*`` submodules or ``_``-prefixed symbols.
2. Deepened packages must not reach into private ``_``-prefixed symbols of
   other ``pa_agent`` modules.
3. ``pa_agent.ai.adjudicator`` stays strictly provider-blind.
4. Shared upstream domain modules never reverse-import ``pa_agent.ai.adjudicator``.
5. Every entry in ``tests/baseline_deselects.txt`` points to an existing test file.
"""
from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PA_AGENT_DIR = REPO_ROOT / "pa_agent"
TESTS_DIR = REPO_ROOT / "tests"
BASELINE_DESELECTS = TESTS_DIR / "baseline_deselects.txt"

# Add newly deepened packages here so seam encapsulation is enforced automatically.
DEEPENED_PACKAGES: tuple[str, ...] = (
    "pa_agent.ai.adjudicator",
    "pa_agent.ai.provider",
    "pa_agent.kronos",
    "pa_agent.orchestrator",
    "pa_agent.web",
)

FORBIDDEN_WEB_QT_PACKAGES: tuple[str, ...] = (
    "PyQt6",
    "pyqtgraph",
)

FORBIDDEN_ADJUDICATOR_PROVIDER_PACKAGES: tuple[str, ...] = (
    "pa_agent.ai.provider",
)

FORBIDDEN_ADJUDICATOR_PROVIDER_TOKENS: frozenset[str] = frozenset(
    {"AIProviderSettings", "LLMClient", "ProviderProfile"}
)

UPSTREAM_DOMAIN_MODULES: tuple[Path, ...] = (
    PA_AGENT_DIR / "ai" / "decision_tree.py",
    PA_AGENT_DIR / "ai" / "decision_nodes.py",
    PA_AGENT_DIR / "ai" / "decision_continuity.py",
    PA_AGENT_DIR / "ai" / "prompt_assembler.py",
)


def _iter_python_files(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*.py") if "__pycache__" not in p.parts
    )


def _module_name_for_path(path: Path) -> str:
    rel = path.relative_to(REPO_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _is_inside_package(module_name: str, package: str) -> bool:
    return module_name == package or module_name.startswith(f"{package}.")


def _has_private_submodule_segment(module_name: str, package: str) -> bool:
    if not module_name.startswith(f"{package}."):
        return False
    suffix = module_name[len(package) + 1 :]
    return any(part.startswith("_") for part in suffix.split("."))


def _resolve_import_from_module(
    node: ast.ImportFrom,
    caller_mod: str,
    *,
    caller_is_package: bool = False,
) -> str | None:
    """Resolve an absolute or relative ``ast.ImportFrom`` to its dotted module name."""
    if node.level == 0:
        return node.module
    pkg_parts = caller_mod.split(".") if caller_mod else []
    if not caller_is_package:
        if not pkg_parts:
            return None
        pkg_parts = pkg_parts[:-1]
    ascend = node.level - 1
    if ascend > len(pkg_parts):
        return None
    base_parts = pkg_parts[: len(pkg_parts) - ascend]
    if node.module:
        base_parts = [*base_parts, *node.module.split(".")]
    return ".".join(base_parts) if base_parts else None


def _find_private_seam_import_violations(
    source: str,
    rel_path: str,
    caller_mod: str,
    *,
    caller_is_package: bool = False,
) -> list[str]:
    """Inspect a Python module for external imports bypassing deepened package seams."""
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for pkg in DEEPENED_PACKAGES:
                    if _is_inside_package(caller_mod, pkg):
                        continue
                    if _has_private_submodule_segment(alias.name, pkg):
                        violations.append(
                            f"{rel_path}:{node.lineno} imports private submodule {alias.name}"
                        )
        elif isinstance(node, ast.ImportFrom):
            mod = _resolve_import_from_module(
                node, caller_mod, caller_is_package=caller_is_package
            )
            if not mod:
                continue
            for pkg in DEEPENED_PACKAGES:
                if _is_inside_package(caller_mod, pkg):
                    continue
                if not _is_inside_package(mod, pkg):
                    continue
                if _has_private_submodule_segment(mod, pkg):
                    violations.append(
                        f"{rel_path}:{node.lineno} imports from private submodule {mod}"
                    )
                else:
                    for alias in node.names:
                        if alias.name.startswith("_"):
                            violations.append(
                                f"{rel_path}:{node.lineno} imports private symbol "
                                f"{mod}.{alias.name}"
                            )
    return violations


def test_no_private_imports_across_deepened_package_seams() -> None:
    """Tests and external pa_agent modules must use deepened packages' public seams."""
    violations: list[str] = []
    scan_files = _iter_python_files(PA_AGENT_DIR) + _iter_python_files(TESTS_DIR)

    for py_file in scan_files:
        caller_mod = _module_name_for_path(py_file)
        rel_path = py_file.relative_to(REPO_ROOT).as_posix()
        source = py_file.read_text(encoding="utf-8-sig")
        violations.extend(
            _find_private_seam_import_violations(
                source,
                rel_path,
                caller_mod,
                caller_is_package=(py_file.name == "__init__.py"),
            )
        )

    assert not violations, "Private seam imports detected:\n" + "\n".join(violations)


def test_private_seam_guardrail_catches_orchestrator_private_imports_and_allows_public() -> None:
    """Tightened guardrail catches private submodule & private symbol imports across submodules."""
    assert "pa_agent.orchestrator" in DEEPENED_PACKAGES

    for allowed in (
        "from pa_agent.orchestrator.two_stage import TwoStageOrchestrator\n",
        "from pa_agent.orchestrator import FreeChatSession, TwoStageOrchestrator\n",
    ):
        assert (
            _find_private_seam_import_violations(
                allowed,
                "pa_agent/gui/main_window.py",
                "pa_agent.gui.main_window",
            )
            == []
        )

    # Intra-package imports inside pa_agent.orchestrator remain allowed.
    assert (
        _find_private_seam_import_violations(
            "from pa_agent.orchestrator._stage_runner import run_stage\n",
            "pa_agent/orchestrator/two_stage.py",
            "pa_agent.orchestrator.two_stage",
        )
        == []
    )

    for forbidden in (
        "from pa_agent.orchestrator.two_stage import _build_empty_record\n",
        "from pa_agent.orchestrator._stage_runner import run_stage\n",
        "import pa_agent.orchestrator._stage_runner\n",
        "from pa_agent.orchestrator import _stage_runner\n",
        "from ..orchestrator._stage_runner import run_stage\n",
        "from ..orchestrator.two_stage import _build_empty_record\n",
        "from ..orchestrator import _stage_runner\n",
        "from ..ai.adjudicator._retry import run_retry\n",
        "from ..ai.provider._client import LLMClient\n",
    ):
        found = _find_private_seam_import_violations(
            forbidden,
            "pa_agent/gui/main_window.py",
            "pa_agent.gui.main_window",
        )
        assert found, f"Guardrail missed forbidden orchestrator import: {forbidden!r}"

    # Relative public import across sibling packages remains allowed.
    assert (
        _find_private_seam_import_violations(
            "from ..orchestrator.two_stage import TwoStageOrchestrator\n",
            "pa_agent/gui/main_window.py",
            "pa_agent.gui.main_window",
        )
        == []
    )

    # Intra-package relative import inside pa_agent.orchestrator remains allowed.
    assert (
        _find_private_seam_import_violations(
            "from ._stage_runner import run_stage\n",
            "pa_agent/orchestrator/two_stage.py",
            "pa_agent.orchestrator.two_stage",
        )
        == []
    )

    # Package __init__.py relative imports resolve against the package itself (not its parent).
    assert _find_private_seam_import_violations(
        "from ..orchestrator._stage_runner import run_stage\n",
        "pa_agent/gui/__init__.py",
        "pa_agent.gui",
        caller_is_package=True,
    )
    assert _find_private_seam_import_violations(
        "from .orchestrator._stage_runner import run_stage\n",
        "pa_agent/__init__.py",
        "pa_agent",
        caller_is_package=True,
    )
    assert (
        _find_private_seam_import_violations(
            "from ._stage_runner import run_stage\n",
            "pa_agent/orchestrator/__init__.py",
            "pa_agent.orchestrator",
            caller_is_package=True,
        )
        == []
    )


def test_deepened_packages_do_not_import_external_private_symbols() -> None:
    """Deepened packages must not reach into private ``_`` symbols of external modules."""
    violations: list[str] = []

    for pkg in DEEPENED_PACKAGES:
        pkg_dir = REPO_ROOT.joinpath(*pkg.split("."))
        for py_file in _iter_python_files(pkg_dir):
            caller_mod = _module_name_for_path(py_file)
            tree = ast.parse(py_file.read_text(encoding="utf-8-sig"), filename=str(py_file))
            rel_path = py_file.relative_to(REPO_ROOT)
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                mod = _resolve_import_from_module(
                    node,
                    caller_mod,
                    caller_is_package=(py_file.name == "__init__.py"),
                )
                if not mod or not mod.startswith("pa_agent.") or _is_inside_package(mod, pkg):
                    continue
                for alias in node.names:
                    if alias.name.startswith("_"):
                        violations.append(
                            f"{rel_path}:{node.lineno} imports private symbol {mod}.{alias.name}"
                        )

    assert not violations, "Cross-package private symbol imports detected:\n" + "\n".join(
        violations
    )


def _find_adjudicator_provider_violations(source: str, rel_path: str) -> list[str]:
    """Inspect a Stage Adjudicator source file for forbidden provider coupling."""
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(
                    _is_inside_package(alias.name, pkg)
                    for pkg in FORBIDDEN_ADJUDICATOR_PROVIDER_PACKAGES
                ):
                    violations.append(f"{rel_path}:{node.lineno} imports {alias.name}")
                    continue
                for bad in FORBIDDEN_ADJUDICATOR_PROVIDER_TOKENS:
                    if bad in alias.name:
                        violations.append(f"{rel_path}:{node.lineno} imports {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(
                _is_inside_package(mod, pkg)
                for pkg in FORBIDDEN_ADJUDICATOR_PROVIDER_PACKAGES
            ) or (node.level > 0 and _is_inside_package(mod, "provider")):
                violations.append(f"{rel_path}:{node.lineno} imports from {mod}")
                continue
            for bad in FORBIDDEN_ADJUDICATOR_PROVIDER_TOKENS:
                if bad in mod:
                    violations.append(f"{rel_path}:{node.lineno} imports from {mod}")
            for alias in node.names:
                qualified = f"{mod}.{alias.name}" if mod else alias.name
                if (
                    any(
                        _is_inside_package(qualified, pkg)
                        for pkg in FORBIDDEN_ADJUDICATOR_PROVIDER_PACKAGES
                    )
                    or (node.level > 0 and not mod and alias.name == "provider")
                    or alias.name in FORBIDDEN_ADJUDICATOR_PROVIDER_TOKENS
                ):
                    violations.append(
                        f"{rel_path}:{node.lineno} imports {alias.name} from {mod or '.'}"
                    )
    return violations


def test_stage_adjudicator_remains_provider_blind() -> None:
    """Stage Adjudicator must never import provider package or provider settings."""
    adj_dir = PA_AGENT_DIR / "ai" / "adjudicator"
    violations: list[str] = []

    for py_file in _iter_python_files(adj_dir):
        rel_path = py_file.relative_to(REPO_ROOT).as_posix()
        source = py_file.read_text(encoding="utf-8-sig")
        violations.extend(_find_adjudicator_provider_violations(source, rel_path))

    assert not violations, "Provider coupling detected in Stage Adjudicator:\n" + "\n".join(
        violations
    )


def test_provider_blindness_guardrail_catches_provider_package_and_allows_provider_errors() -> None:
    """Guardrail flags all pa_agent.ai.provider import forms without blocking provider_errors."""
    allowed = "from pa_agent.ai.provider_errors import classify_call_error\n"
    assert _find_adjudicator_provider_violations(allowed, "synthetic.py") == []

    for bad_import in (
        "import pa_agent.ai.provider\n",
        "import pa_agent.ai.provider._client\n",
        "from pa_agent.ai.provider import LLMClient\n",
        "from pa_agent.ai.provider._profile import resolve_provider_profile\n",
        "from pa_agent.ai import provider\n",
        "from .. import provider\n",
        "from ..provider import LLMClient\n",
        "from pa_agent.config.settings import AIProviderSettings\n",
    ):
        found = _find_adjudicator_provider_violations(bad_import, "synthetic.py")
        assert found, f"Guardrail missed forbidden import: {bad_import!r}"


def test_upstream_domain_modules_never_import_adjudicator() -> None:
    """Shared upstream domain modules remain leaf dependencies with zero adjudicator imports."""
    violations: list[str] = []

    for py_file in UPSTREAM_DOMAIN_MODULES:
        tree = ast.parse(py_file.read_text(encoding="utf-8-sig"), filename=str(py_file))
        rel_path = py_file.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "adjudicator" in alias.name:
                        violations.append(f"{rel_path}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "adjudicator" in mod:
                    violations.append(f"{rel_path}:{node.lineno} imports from {mod}")

    assert not violations, "Reverse import into Stage Adjudicator detected:\n" + "\n".join(
        violations
    )


def test_baseline_deselects_entries_reference_existing_test_files() -> None:
    """Every tracked CI baseline deselect must point to a real test file on disk."""
    assert BASELINE_DESELECTS.is_file(), f"Missing {BASELINE_DESELECTS}"
    missing: list[str] = []

    for lineno, raw_line in enumerate(
        BASELINE_DESELECTS.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        file_part = line.split("::", 1)[0]
        if not (REPO_ROOT / file_part).is_file():
            missing.append(f"line {lineno}: {line} (missing file {file_part})")

    assert not missing, "Stale entries in tests/baseline_deselects.txt:\n" + "\n".join(missing)


def _is_self_orchestrator(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "_orchestrator"
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    )


def test_main_window_delegates_program_error_without_private_orchestrator_access() -> None:
    """AST guard: main_window delegates to persist_program_error with zero private orchestrator access."""
    main_window_path = PA_AGENT_DIR / "gui" / "main_window.py"
    source = main_window_path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(main_window_path))

    private_imports = _find_private_seam_import_violations(
        source,
        main_window_path.relative_to(REPO_ROOT).as_posix(),
        _module_name_for_path(main_window_path),
    )
    private_attr_reads: list[str] = []
    delegates_to_persist_program_error = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _is_self_orchestrator(node.value):
            if node.attr.startswith("_"):
                private_attr_reads.append(f"self._orchestrator.{node.attr}")
            elif node.attr == "persist_program_error":
                delegates_to_persist_program_error = True
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and _is_self_orchestrator(node.args[0])
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            attr_name = node.args[1].value
            if attr_name.startswith("_"):
                private_attr_reads.append(f"getattr(self._orchestrator, {attr_name!r})")
            elif attr_name == "persist_program_error":
                delegates_to_persist_program_error = True

    assert not private_imports, f"Private orchestrator imports in main_window.py: {private_imports}"
    assert not private_attr_reads, (
        f"Private orchestrator attribute access in main_window.py: {private_attr_reads}"
    )
    assert delegates_to_persist_program_error, (
        "Expected main_window.py to delegate program_error persistence to persist_program_error"
    )


DELETED_EASTMONEY_MODULES: tuple[str, ...] = (
    "pa_agent.data.eastmoney_extended",
    "pa_agent.data.eastmoney_urls",
    "pa_agent.data.eastmoney_field_enums",
    "pa_agent.data.eastmoney_quote_api",
)

EASTMONEY_ASHARE_SUBGRAPH: tuple[str, ...] = (
    "pa_agent.data.eastmoney_quote",
    "pa_agent.data.ashare_limits",
    "pa_agent.data.ashare_common",
    "pa_agent.data.ashare_fallback",
    "pa_agent.data.eastmoney_baostock",
    "pa_agent.data.eastmoney_client",
    "pa_agent.data.eastmoney_source",
)


def _pa_agent_imports_in_source(
    source: str,
    rel_path: str,
    caller_mod: str,
    *,
    caller_is_package: bool = False,
) -> list[tuple[int, str, tuple[str, ...]]]:
    """Return ``(lineno, resolved_module, imported_names)`` for all ``pa_agent`` imports."""
    tree = ast.parse(source, filename=rel_path)
    found: list[tuple[int, str, tuple[str, ...]]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("pa_agent.") or alias.name == "pa_agent":
                    found.append((node.lineno, alias.name, ()))
        elif isinstance(node, ast.ImportFrom):
            mod = _resolve_import_from_module(
                node, caller_mod, caller_is_package=caller_is_package
            )
            if mod and (mod.startswith("pa_agent.") or mod == "pa_agent"):
                found.append((node.lineno, mod, tuple(a.name for a in node.names)))
    return found


def _pa_agent_imports_in_file(py_file: Path) -> list[tuple[int, str, tuple[str, ...]]]:
    return _pa_agent_imports_in_source(
        py_file.read_text(encoding="utf-8-sig"),
        py_file.relative_to(REPO_ROOT).as_posix(),
        _module_name_for_path(py_file),
        caller_is_package=(py_file.name == "__init__.py"),
    )


def _candidate_imported_modules(mod: str, names: tuple[str, ...]) -> tuple[str, ...]:
    """Expand ``from pkg import submod`` into both ``pkg`` and ``pkg.submod`` targets."""
    targets = [mod]
    for name in names:
        if name and name != "*":
            targets.append(f"{mod}.{name}")
    return tuple(targets)


def _find_deleted_eastmoney_import_violations(
    source: str,
    rel_path: str,
    caller_mod: str,
    *,
    caller_is_package: bool = False,
) -> list[str]:
    violations: list[str] = []
    for lineno, mod, names in _pa_agent_imports_in_source(
        source, rel_path, caller_mod, caller_is_package=caller_is_package
    ):
        for target in _candidate_imported_modules(mod, names):
            if any(_is_inside_package(target, dead) for dead in DELETED_EASTMONEY_MODULES):
                violations.append(f"{rel_path}:{lineno} imports deleted module {target}")
    return violations


def test_deleted_eastmoney_modules_remain_absent_and_unreferenced() -> None:
    """Removed zero-caller/folded Eastmoney modules must stay deleted and unreferenced."""
    for mod in DELETED_EASTMONEY_MODULES:
        rel_file = Path(*mod.split(".")).with_suffix(".py")
        assert not (REPO_ROOT / rel_file).exists(), f"Deleted module reappeared: {rel_file}"

    violations: list[str] = []
    for py_file in _iter_python_files(PA_AGENT_DIR) + _iter_python_files(TESTS_DIR):
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        violations.extend(
            _find_deleted_eastmoney_import_violations(
                py_file.read_text(encoding="utf-8-sig"),
                rel,
                _module_name_for_path(py_file),
                caller_is_package=(py_file.name == "__init__.py"),
            )
        )

    assert not violations, "References to deleted Eastmoney modules:\n" + "\n".join(violations)

    # Guardrail self-check: catches ``from pa_agent.data import <dead>`` & relative forms.
    for forbidden in (
        "import pa_agent.data.eastmoney_extended\n",
        "from pa_agent.data import eastmoney_extended\n",
        "from . import eastmoney_quote_api\n",
        "from .eastmoney_urls import quote_page_url\n",
    ):
        found = _find_deleted_eastmoney_import_violations(
            forbidden,
            "pa_agent/data/eastmoney_source.py",
            "pa_agent.data.eastmoney_source",
        )
        assert found, f"Guardrail missed deleted Eastmoney import form: {forbidden!r}"


def test_eastmoney_ashare_data_layer_is_acyclic_and_uses_public_seams() -> None:
    """Eastmoney/A-share data subgraph must be a DAG with pure leaf quote module and public seams."""
    # 1. eastmoney_quote.py is a pure leaf with zero internal pa_agent imports.
    quote_file = PA_AGENT_DIR / "data" / "eastmoney_quote.py"
    quote_imports = _pa_agent_imports_in_file(quote_file)
    assert quote_imports == [], f"eastmoney_quote.py must have zero pa_agent imports: {quote_imports}"

    # 2. ashare_fallback.py must never import eastmoney_client or eastmoney_source.
    fallback_file = PA_AGENT_DIR / "data" / "ashare_fallback.py"
    forbidden_fallback_targets = {
        "pa_agent.data.eastmoney_client",
        "pa_agent.data.eastmoney_source",
    }
    bad_fallback = [
        f"L{ln}: {target}"
        for ln, mod, names in _pa_agent_imports_in_file(fallback_file)
        for target in _candidate_imported_modules(mod, names)
        if target in forbidden_fallback_targets
    ]
    assert not bad_fallback, f"Reverse import in ashare_fallback.py: {bad_fallback}"

    # 3. Every module in the Eastmoney/A-share subgraph imports only public symbols across modules.
    private_cross: list[str] = []
    for mod in EASTMONEY_ASHARE_SUBGRAPH:
        path = REPO_ROOT.joinpath(*mod.split(".")).with_suffix(".py")
        rel = path.relative_to(REPO_ROOT).as_posix()
        for ln, target_mod, names in _pa_agent_imports_in_file(path):
            for name in names:
                if name.startswith("_"):
                    private_cross.append(f"{rel}:{ln} imports private symbol {target_mod}.{name}")
    assert not private_cross, "Private cross-module imports in Eastmoney/A-share layer:\n" + "\n".join(
        private_cross
    )

    # 4. Whole Eastmoney/A-share subgraph has zero directed import cycles
    #    (covering both ``from pkg.sub import x`` and ``from pkg import sub`` / ``from . import sub``).
    subgraph_set = set(EASTMONEY_ASHARE_SUBGRAPH)
    adj: dict[str, set[str]] = {mod: set() for mod in EASTMONEY_ASHARE_SUBGRAPH}
    for mod in EASTMONEY_ASHARE_SUBGRAPH:
        path = REPO_ROOT.joinpath(*mod.split(".")).with_suffix(".py")
        for _ln, target_mod, names in _pa_agent_imports_in_file(path):
            for target in _candidate_imported_modules(target_mod, names):
                if target in subgraph_set and target != mod:
                    adj[mod].add(target)

    # Standard 3-color DFS cycle detection (0=unvisited, 1=visiting, 2=done).
    state: dict[str, int] = {mod: 0 for mod in EASTMONEY_ASHARE_SUBGRAPH}
    cycles: list[str] = []

    def _dfs(node: str, trail: list[str]) -> None:
        state[node] = 1
        for nxt in sorted(adj[node]):
            if state[nxt] == 1:
                idx = trail.index(nxt)
                cycles.append(" -> ".join([*trail[idx:], nxt]))
            elif state[nxt] == 0:
                _dfs(nxt, [*trail, nxt])
        state[node] = 2

    for mod in EASTMONEY_ASHARE_SUBGRAPH:
        if state[mod] == 0:
            _dfs(mod, [mod])

    assert not cycles, "Import cycle(s) in Eastmoney/A-share data subgraph:\n" + "\n".join(cycles)


def _find_web_qt_import_violations(source: str, rel_path: str) -> list[str]:
    """Inspect a Python module under pa_agent/web for forbidden PyQt6/pyqtgraph imports."""
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(_is_inside_package(alias.name, pkg) for pkg in FORBIDDEN_WEB_QT_PACKAGES):
                    violations.append(f"{rel_path}:{node.lineno} imports {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(_is_inside_package(mod, pkg) for pkg in FORBIDDEN_WEB_QT_PACKAGES):
                violations.append(f"{rel_path}:{node.lineno} imports from {mod}")
            for alias in node.names:
                qualified = f"{mod}.{alias.name}" if mod else alias.name
                if any(_is_inside_package(qualified, pkg) for pkg in FORBIDDEN_WEB_QT_PACKAGES):
                    violations.append(
                        f"{rel_path}:{node.lineno} imports {alias.name} from {mod or '.'}"
                    )
    return violations


def test_web_package_has_no_direct_qt_imports_in_ast() -> None:
    """AST guardrail: pa_agent/web and pa_agent/kronos must never directly import PyQt6 or pyqtgraph."""
    qt_free_dirs = (PA_AGENT_DIR / "web", PA_AGENT_DIR / "kronos")
    violations: list[str] = []
    for pkg_dir in qt_free_dirs:
        assert pkg_dir.is_dir(), f"Expected Qt-free package directory to exist: {pkg_dir}"
        py_files = _iter_python_files(pkg_dir)
        assert py_files, f"Expected Python modules under {pkg_dir}"
        for py_file in py_files:
            rel_path = py_file.relative_to(REPO_ROOT).as_posix()
            source = py_file.read_text(encoding="utf-8-sig")
            violations.extend(_find_web_qt_import_violations(source, rel_path))

    assert not violations, "Direct Qt imports detected in Qt-free packages:\n" + "\n".join(violations)

    for forbidden in (
        "import PyQt6\n",
        "from PyQt6.QtCore import QObject\n",
        "import pyqtgraph as pg\n",
        "from pyqtgraph import PlotWidget\n",
    ):
        assert _find_web_qt_import_violations(forbidden, "pa_agent/web/synthetic.py"), (
            f"Guardrail missed forbidden Qt import: {forbidden!r}"
        )


def test_web_backend_and_qt_free_submodules_import_without_pyqt6_installed() -> None:
    """Subprocess import-blocker proves zero PyQt6/pyqtgraph and zero eager torch imports across web & kronos."""
    import subprocess
    import sys

    web_modules = sorted(
        _module_name_for_path(py_file)
        for py_file in _iter_python_files(PA_AGENT_DIR / "web")
    )
    kronos_modules = sorted(
        _module_name_for_path(py_file)
        for py_file in _iter_python_files(PA_AGENT_DIR / "kronos")
    )
    assert len(web_modules) >= 15, f"Expected full pa_agent/web module tree, got {web_modules}"
    assert kronos_modules, "Expected pa_agent/kronos module tree to exist"

    probe = f"""
import importlib
import sys

class _BlockQtAndOptionalMLFinder:
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".", 1)[0]
        if top in {{"PyQt6", "pyqtgraph"}}:
            raise ModuleNotFoundError(f"Blocked Qt dependency in headless web test: {{fullname}}")
        if top in {{"torch", "huggingface_hub", "einops", "safetensors"}}:
            raise ModuleNotFoundError(f"Blocked optional Kronos ML dependency on import: {{fullname}}")
        return None

sys.meta_path.insert(0, _BlockQtAndOptionalMLFinder())

import pa_agent.util.threading
import pa_agent.util.mask_secret
import pa_agent.util.logging
import pa_agent.security
import pa_agent.notify.feishu_notifier
import pa_agent.notify.pushplus_notifier
import pa_agent.gui.analysis_presenter
import pa_agent.demo.record_loader
import pa_agent.orchestrator.free_chat

all_modules = {[*kronos_modules, *web_modules]!r}
for mod_name in all_modules:
    importlib.import_module(mod_name)

from pa_agent.web import create_app
app = create_app(static_dir=None)
assert app is not None

loaded_qt = [
    name for name in sys.modules
    if name == "PyQt6" or name.startswith("PyQt6.") or name == "pyqtgraph" or name.startswith("pyqtgraph.")
]
assert not loaded_qt, f"Qt modules leaked into sys.modules: {{loaded_qt}}"
loaded_ml = [
    name for name in sys.modules
    if name.split(".", 1)[0] in {{"torch", "huggingface_hub", "einops", "safetensors"}}
]
assert not loaded_ml, f"Optional ML modules eagerly imported into sys.modules: {{loaded_ml}}"
print(f"QT_FREE_OK:{{len(all_modules)}}")
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Qt-free import probe failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert f"QT_FREE_OK:{len(kronos_modules) + len(web_modules)}" in proc.stdout


def test_pyproject_decouples_desktop_qt_from_core_and_exposes_web_extra() -> None:
    """pyproject.toml isolates Qt to desktop extra, exposes web and optional kronos extras, and registers mypy scope."""
    import tomllib

    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    core_deps: list[str] = project["dependencies"]
    extras: dict[str, list[str]] = project["optional-dependencies"]
    scripts: dict[str, str] = project["scripts"]

    def _pkg_names(reqs: list[str]) -> set[str]:
        names: set[str] = set()
        for req in reqs:
            token = req.split(";", 1)[0].strip()
            for sep in ("[", ">=", "<=", "==", "~=", "!=", ">", "<"):
                token = token.split(sep, 1)[0]
            names.add(token.strip().lower().replace("-", "_"))
        return names

    core_names = _pkg_names(core_deps)
    assert "pyqt6" not in core_names, f"PyQt6 must not be a core dependency: {core_deps}"
    assert "pyqtgraph" not in core_names, f"pyqtgraph must not be a core dependency: {core_deps}"
    assert "torch" not in core_names, f"torch must not be a core dependency: {core_deps}"

    desktop_names = _pkg_names(extras.get("desktop", []))
    assert {"pyqt6", "pyqtgraph"}.issubset(desktop_names), f"desktop extra incomplete: {extras.get('desktop')}"

    web_names = _pkg_names(extras.get("web", []))
    assert {"fastapi", "uvicorn"}.issubset(web_names), f"web extra incomplete: {extras.get('web')}"
    assert "pyqt6" not in web_names and "pyqtgraph" not in web_names
    assert "torch" not in web_names

    kronos_names = _pkg_names(extras.get("kronos", []))
    assert {"torch", "huggingface_hub", "einops", "safetensors"}.issubset(kronos_names), (
        f"kronos extra incomplete: {extras.get('kronos')}"
    )
    assert "pyqt6" not in kronos_names and "pyqtgraph" not in kronos_names

    assert scripts.get("pa-agent-web") == "pa_agent.web.__main__:main"
    assert "pa_agent/web" in data["tool"]["mypy"]["files"]
    assert "pa_agent/kronos" in data["tool"]["mypy"]["files"]


def test_lazy_package_inits_preserve_public_exports_and_dir() -> None:
    """Lazy __getattr__ in util/gui/demo keeps desktop exports & dir() 100% compatible."""
    import pa_agent.demo as demo_pkg
    import pa_agent.gui as gui_pkg
    import pa_agent.util as util_pkg

    for name in util_pkg.__all__:
        assert name in dir(util_pkg)
    assert util_pkg.CancelToken is not None
    assert util_pkg.EventBus is not None

    for name in gui_pkg.__all__:
        assert name in dir(gui_pkg)
    assert gui_pkg.MainWindow is not None
    assert gui_pkg.ChartWidget is not None

    for name in demo_pkg.__all__:
        assert name in dir(demo_pkg)
    assert demo_pkg.DemoReplayer is not None
