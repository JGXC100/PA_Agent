"""Packaging verification tests for opt-in Kronos Docker & Compose support (T5)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from pa_agent.config.settings import KronosModelSize, KronosSettings
from pa_agent.kronos import (
    KronosBackendPredictRequest,
    KronosBackendPredictResponse,
    KronosBackendStatus,
    KronosPreloadResult,
    KronosService,
    KronosUnloadResult,
)
from pa_agent.util.threading import CancelToken

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE_PATH = REPO_ROOT / "Dockerfile"
DOCKERIGNORE_PATH = REPO_ROOT / ".dockerignore"
COMPOSE_PATH = REPO_ROOT / "docker-compose.yml"
LIVE_SMOKE_TEST_PATH = REPO_ROOT / "tests" / "integration" / "test_kronos_live.py"

_CPU_TORCH_INDEX = "https://download.pytorch.org/whl/cpu"


def _parse_dockerfile_stages(text: str) -> list[list[tuple[str, str]]]:
    """Parse a Dockerfile into stages of ``(INSTRUCTION, body)`` tuples with continuations joined."""
    logical_lines: list[str] = []
    buf = ""
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if buf and stripped.startswith("#"):
            # Dockerfile allows comments between continuation lines
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1].rstrip() + " "
        else:
            buf += stripped
            logical_lines.append(buf.strip())
            buf = ""
    if buf.strip():
        logical_lines.append(buf.strip())

    stages: list[list[tuple[str, str]]] = []
    for line in logical_lines:
        parts = line.split(None, 1)
        instr = parts[0].upper()
        body = parts[1].strip() if len(parts) > 1 else ""
        if instr == "FROM":
            stages.append([])
        if stages:
            stages[-1].append((instr, body))
    return stages


def _simulate_pip_run(run_body: str, *, install_kronos: str) -> list[list[str]]:
    """Execute a Dockerfile ``RUN`` shell command with a stub ``pip()`` function."""
    sh_bin = shutil.which("sh")
    assert sh_bin is not None, "POSIX sh is required to validate Dockerfile RUN shell logic"

    wrapper = (
        "pip() {\n"
        "  printf '%s\\n' '===PIP_CALL==='\n"
        "  for arg in \"$@\"; do\n"
        "    printf '%s\\n' \"$arg\"\n"
        "  done\n"
        "}\n"
        f"{run_body}\n"
    )
    env = dict(os.environ)
    env["INSTALL_KRONOS"] = install_kronos
    proc = subprocess.run(
        [sh_bin, "-e", "-c", wrapper],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Dockerfile pip RUN failed under INSTALL_KRONOS={install_kronos!r} "
        f"(rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    calls: list[list[str]] = []
    current: list[str] | None = None
    for line in proc.stdout.splitlines():
        if line == "===PIP_CALL===":
            if current is not None:
                calls.append(current)
            current = []
        elif current is not None:
            current.append(line)
    if current is not None:
        calls.append(current)
    return calls


def test_dockerfile_default_build_is_slim_and_opt_in_install_kronos_uses_cpu_torch() -> None:
    """Default Dockerfile installs only .[web] (zero PyTorch/Qt); INSTALL_KRONOS=true adds CPU torch + .[web,kronos]."""
    stages = _parse_dockerfile_stages(DOCKERFILE_PATH.read_text(encoding="utf-8"))
    assert len(stages) == 2, f"Expected 2-stage Dockerfile, got {len(stages)} stages"

    runtime_stage = stages[1]
    arg_idx: int | None = None
    arg_default: str | None = None
    pip_run_idx: int | None = None
    pip_run_body: str | None = None

    for idx, (instr, body) in enumerate(runtime_stage):
        if instr == "ARG":
            match = re.fullmatch(r"INSTALL_KRONOS\s*=\s*(.+)", body)
            if match:
                arg_idx = idx
                arg_default = match.group(1).strip().strip("\"'")
        elif instr == "RUN" and "pip install" in body:
            pip_run_idx = idx
            pip_run_body = body

    assert arg_idx is not None, "Stage 2 (runtime) must declare ARG INSTALL_KRONOS=false"
    assert arg_default == "false", (
        f"ARG INSTALL_KRONOS must default to 'false' for slim builds, got {arg_default!r}"
    )
    assert pip_run_idx is not None and pip_run_body is not None, (
        "Stage 2 (runtime) must contain a pip install RUN instruction"
    )
    assert arg_idx < pip_run_idx, (
        "ARG INSTALL_KRONOS must be declared before the pip install RUN instruction in Stage 2"
    )

    # 1. Default slim build (INSTALL_KRONOS=false): only .[web], strictly zero torch/kronos/Qt
    slim_calls = _simulate_pip_run(pip_run_body, install_kronos=arg_default)
    slim_joined = " ".join(" ".join(args) for args in slim_calls).lower()
    assert any(".[web]" in args for args in slim_calls), (
        f"Default slim build must install .[web]; got calls={slim_calls}"
    )
    for forbidden in ("torch", "kronos", "pyqt6", "pyqtgraph", ".[desktop]", ".[dev]"):
        assert forbidden not in slim_joined, (
            f"Default slim build must not install {forbidden!r}; got calls={slim_calls}"
        )

    # 2. Opt-in Kronos build (INSTALL_KRONOS=true): CPU-only PyTorch wheel index + .[web,kronos], still zero Qt
    kronos_calls = _simulate_pip_run(pip_run_body, install_kronos="true")
    kronos_joined = " ".join(" ".join(args) for args in kronos_calls).lower()

    cpu_torch_idx: int | None = None
    kronos_extra_idx: int | None = None
    for idx, args in enumerate(kronos_calls):
        args_lower = [a.lower() for a in args]
        has_cpu_index = _CPU_TORCH_INDEX in args_lower and (
            "--index-url" in args_lower or any(a.startswith("--index-url=") for a in args_lower)
        )
        has_torch_pkg = any(
            a == "torch" or a.startswith(("torch>", "torch=", "torch<")) for a in args_lower
        )
        if has_cpu_index and has_torch_pkg and cpu_torch_idx is None:
            cpu_torch_idx = idx
        if any("kronos" in a and ".[web" in a for a in args_lower) and kronos_extra_idx is None:
            kronos_extra_idx = idx

    assert cpu_torch_idx is not None, (
        f"INSTALL_KRONOS=true must install CPU-only torch from {_CPU_TORCH_INDEX}; "
        f"got calls={kronos_calls}"
    )
    assert kronos_extra_idx is not None, (
        f"INSTALL_KRONOS=true must install .[web,kronos]; got calls={kronos_calls}"
    )
    assert cpu_torch_idx < kronos_extra_idx, (
        "CPU-only torch wheel must be installed before .[web,kronos] so pip does not pull CUDA torch"
    )
    for forbidden_qt in ("pyqt6", "pyqtgraph", ".[desktop]", ".[dev]"):
        assert forbidden_qt not in kronos_joined, (
            f"Opt-in Kronos build must stay Qt-free; found {forbidden_qt!r} in {kronos_calls}"
        )


def test_docker_compose_preserves_slim_default_and_documents_opt_in_kronos_cache_and_mirror() -> None:
    """docker-compose.yml keeps slim zero-config defaults while documenting valid opt-in Kronos settings."""
    compose_text = COMPOSE_PATH.read_text(encoding="utf-8")
    compose_data = yaml.safe_load(compose_text)
    assert isinstance(compose_data, dict)
    services = compose_data.get("services")
    assert isinstance(services, dict) and "pa-agent-web" in services
    svc = services["pa-agent-web"]

    # Default build.args passes INSTALL_KRONOS through with a false default so zero-config builds stay slim
    build_cfg = svc.get("build")
    assert isinstance(build_cfg, dict), "Expected build mapping on pa-agent-web service"
    build_args = build_cfg.get("args")
    assert isinstance(build_args, dict) and "INSTALL_KRONOS" in build_args, (
        "docker-compose.yml must pass INSTALL_KRONOS build arg with default false"
    )
    assert str(build_args["INSTALL_KRONOS"]).strip() == "${INSTALL_KRONOS:-false}"

    # Default zero-config stack must not force-enable HF mirror or mount host cache unconditionally
    default_env = svc.get("environment", {})
    assert isinstance(default_env, dict)
    assert "HF_ENDPOINT" not in default_env, (
        "HF_ENDPOINT should remain opt-in (commented) so default compose stack stays unchanged"
    )
    default_volumes = set(svc.get("volumes", []))
    assert not any("huggingface" in v for v in default_volumes), (
        "Hugging Face cache volume should remain opt-in (commented) in default compose stack"
    )

    # Top header documents INSTALL_KRONOS and HF_ENDPOINT usage
    header_comments = "\n".join(
        line for line in compose_text.splitlines() if line.lstrip().startswith("#")
    )
    assert "INSTALL_KRONOS" in header_comments
    assert "HF_ENDPOINT" in header_comments

    # Uncommenting the documented Kronos lines must yield valid Compose YAML with cache mount + HF_ENDPOINT
    uncommented_lines: list[str] = []
    uncommented_hf_env = False
    uncommented_hf_vol = False
    for line in compose_text.splitlines():
        if re.match(r"^\s+#\s*HF_ENDPOINT\s*:", line):
            uncommented_lines.append(re.sub(r"^(\s+)#\s*", r"\1", line))
            uncommented_hf_env = True
        elif re.match(r"^\s+#\s*-\s+.*huggingface", line):
            uncommented_lines.append(re.sub(r"^(\s+)#\s*", r"\1", line))
            uncommented_hf_vol = True
        else:
            uncommented_lines.append(line)

    assert uncommented_hf_env, "docker-compose.yml must document commented HF_ENDPOINT pass-through"
    assert uncommented_hf_vol, (
        "docker-compose.yml must document commented persistent Hugging Face cache volume mount"
    )

    opted_in = yaml.safe_load("\n".join(uncommented_lines))
    opted_svc = opted_in["services"]["pa-agent-web"]
    assert "HF_ENDPOINT" in opted_svc["environment"]
    assert "hf-mirror.com" in str(opted_svc["environment"]["HF_ENDPOINT"])
    opted_volumes = set(opted_svc["volumes"])
    assert "./cache/huggingface:/root/.cache/huggingface" in opted_volumes


def test_dockerignore_excludes_local_huggingface_cache_directory() -> None:
    """Local mounted Hugging Face cache must never be copied into the Docker build context."""
    ignore_lines = {
        line.strip()
        for line in DOCKERIGNORE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert any(pat in ignore_lines for pat in ("cache/", "cache/*", "cache/huggingface")), (
        ".dockerignore must exclude local cache/ so mounted Hugging Face weights stay out of build context"
    )


def test_kronos_live_smoke_test_is_opt_in_and_skips_cleanly_without_ml_deps() -> None:
    """Live Kronos smoke test is excluded from default CI and skips cleanly without torch/kronos deps."""
    assert LIVE_SMOKE_TEST_PATH.is_file(), f"Missing live smoke test: {LIVE_SMOKE_TEST_PATH}"

    # 1. Default pytest collection (honoring pyproject.toml addopts) must deselect live tests
    collect_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "--collect-only",
            str(LIVE_SMOKE_TEST_PATH),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    # Exit code 5 = no tests collected (all deselected by `-m 'not e2e and not live'`)
    assert collect_proc.returncode == 5, (
        f"Default pytest addopts must deselect all tests in {LIVE_SMOKE_TEST_PATH.name} "
        f"(expected rc=5, got {collect_proc.returncode}):\n"
        f"STDOUT:\n{collect_proc.stdout}\nSTDERR:\n{collect_proc.stderr}"
    )
    assert "deselected" in collect_proc.stdout.lower()

    # 2. Explicit `-m live` execution with optional ML packages absent must skip cleanly (zero errors)
    probe_script = f"""
import importlib.util
import sys
import pytest

_BLOCKED = {{"torch", "huggingface_hub", "einops", "safetensors"}}
_orig_find_spec = importlib.util.find_spec

def _blocked_find_spec(name, package=None):
    if name.split(".", 1)[0] in _BLOCKED:
        return None
    return _orig_find_spec(name, package)

class _BlockMLImportFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in _BLOCKED:
            raise ModuleNotFoundError(f"Simulated missing optional dependency: {{fullname}}")
        return None

importlib.util.find_spec = _blocked_find_spec
sys.meta_path.insert(0, _BlockMLImportFinder())

rc = pytest.main([
    "-p", "no:cacheprovider",
    "-m", "live",
    "-rs",
    {str(LIVE_SMOKE_TEST_PATH)!r},
])
raise SystemExit(rc)
"""
    live_proc = subprocess.run(
        [sys.executable, "-c", probe_script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert live_proc.returncode == 0, (
        f"Running live Kronos smoke test without [kronos] deps must skip cleanly (rc=0), "
        f"got rc={live_proc.returncode}:\nSTDOUT:\n{live_proc.stdout}\nSTDERR:\n{live_proc.stderr}"
    )
    assert "skipped" in live_proc.stdout.lower(), (
        f"Expected live smoke test to report SKIPPED without torch:\n{live_proc.stdout}"
    )
    assert "failed" not in live_proc.stdout.lower()
    assert "error" not in live_proc.stdout.lower()
    assert "kronos" in live_proc.stdout.lower()


class _StubLiveBackend:
    """Minimal KronosInferenceBackend stub to exercise live smoke assertions without PyTorch."""

    def __init__(self) -> None:
        self._loaded: KronosModelSize | None = None

    def probe_status(self, settings: KronosSettings) -> KronosBackendStatus:
        return KronosBackendStatus(
            available=True,
            missing_packages=(),
            resolved_device="cpu",
            loaded=self._loaded is not None,
            loaded_model_size=self._loaded,
            loaded_device="cpu" if self._loaded else None,
            loaded_weight_source="stub:local" if self._loaded else None,
        )

    def preload(
        self,
        settings: KronosSettings,
        *,
        model_size: KronosModelSize | None = None,
        cancel_token: CancelToken | None = None,
    ) -> KronosPreloadResult:
        target = model_size or settings.model_size
        already = self._loaded == target
        self._loaded = target
        return KronosPreloadResult(
            ok=True,
            model_size=target,
            resolved_device="cpu",
            weight_source="stub:local",
            already_loaded=already,
            load_time_ms=1,
            message="ok",
        )

    def unload(self) -> KronosUnloadResult:
        prev = self._loaded
        self._loaded = None
        return KronosUnloadResult(
            ok=True,
            unloaded=prev is not None,
            previous_model_size=prev,
            previous_device="cpu" if prev else None,
            message="unloaded",
        )

    def predict_trajectories(
        self,
        request: KronosBackendPredictRequest,
        *,
        cancel_token: CancelToken | None = None,
    ) -> KronosBackendPredictResponse:
        last_close = float(request.ohlcv_history[-1, 3])
        traj = np.zeros((request.sample_count, request.pred_len, 6), dtype=np.float64)
        for s in range(request.sample_count):
            slope = (s - (request.sample_count - 1) / 2.0) * 0.4 + 0.5
            prev = last_close
            for t in range(request.pred_len):
                open_p = prev
                close_p = prev + slope
                high_p = max(open_p, close_p) + 0.6
                low_p = max(1.0, min(open_p, close_p) - 0.6)
                traj[s, t] = [open_p, high_p, low_p, close_p, 1500.0, 1500.0 * close_p]
                prev = close_p
        return KronosBackendPredictResponse(
            trajectories=traj,
            resolved_device="cpu",
            weight_source="stub:local",
        )


def test_kronos_live_smoke_assertion_body_passes_against_service_seam() -> None:
    """Verify the live smoke test assertions execute cleanly end-to-end against KronosService."""
    from tests.integration.test_kronos_live import (
        test_live_kronos_loads_real_weights_and_runs_multistep_forward_pass,
    )

    service = KronosService(backend=_StubLiveBackend())
    settings = KronosSettings(model_size="mini", device="cpu", lookback=64, pred_len=5, sample_count=3)
    test_live_kronos_loads_real_weights_and_runs_multistep_forward_pass((service, settings))
