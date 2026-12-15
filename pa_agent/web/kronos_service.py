"""Web service adapter for Kronos environment readiness, lifecycle, and forecasting."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from pa_agent.config.settings import (
    KronosDevice,
    KronosModelSize,
    KronosSettings,
    validate_kronos_hf_endpoint,
    validate_kronos_local_model_dir,
)
from pa_agent.kronos import (
    KronosDependencyError,
    KronosDeviceError,
    KronosError,
    KronosModelLoadError,
    KronosPreloadResult,
    KronosService,
    KronosStatusSnapshot,
    KronosUnloadResult,
    KronosValidationError,
)
from pa_agent.web.errors import WebAPIError
from pa_agent.web.jobs import JobManager
from pa_agent.web.market import MarketService

if TYPE_CHECKING:
    from pa_agent.web.routes.settings import SettingsService


class KronosWebService:
    """Thin Web coordinator exposing Kronos readiness, preload/unload, and core service access."""

    def __init__(
        self,
        *,
        kronos_service: KronosService | None = None,
        settings_service: SettingsService | None = None,
        settings_service_getter: Callable[[], SettingsService] | None = None,
        market_service: MarketService | None = None,
        job_manager: JobManager | None = None,
    ) -> None:
        self._core = kronos_service or KronosService()
        self._settings_service = settings_service
        self._settings_service_getter = settings_service_getter
        self._market_service = market_service
        self._job_manager = job_manager

    @property
    def core(self) -> KronosService:
        """Underlying Qt-free KronosService facade (used by downstream T2/T3 services)."""
        return self._core

    def _current_kronos_settings(self) -> KronosSettings:
        svc: SettingsService | None = None
        if self._settings_service_getter is not None:
            svc = self._settings_service_getter()
        if svc is None:
            svc = self._settings_service
        if svc is None:
            return KronosSettings()
        return svc.load_current_settings().kronos

    def get_status(self) -> KronosStatusSnapshot:
        """Return live Kronos dependency readiness, resolved device, loaded cache, and settings."""
        cfg = self._current_kronos_settings()
        return self._core.get_status(cfg)

    def preload(
        self,
        *,
        model_size: KronosModelSize | None = None,
        device: KronosDevice | None = None,
        hf_endpoint: str | None = None,
        local_model_dir: str | None = None,
    ) -> KronosPreloadResult:
        """Download/load configured (or draft-overridden) Kronos weights into memory."""
        effective = self._current_kronos_settings().model_copy(deep=True)
        if model_size is not None:
            effective.model_size = model_size
        if device is not None:
            effective.device = device
        if hf_endpoint is not None:
            ep_err = validate_kronos_hf_endpoint(hf_endpoint)
            if ep_err:
                raise WebAPIError(422, "invalid_kronos_config", ep_err)
            effective.hf_endpoint = hf_endpoint.strip()
        if local_model_dir is not None:
            dir_err = validate_kronos_local_model_dir(local_model_dir)
            if dir_err:
                raise WebAPIError(422, "invalid_kronos_config", dir_err)
            effective.local_model_dir = local_model_dir.strip()

        try:
            return self._core.preload(effective, model_size=effective.model_size)
        except KronosDependencyError as exc:
            raise WebAPIError(
                503,
                exc.code,
                str(exc),
                detail={
                    "missing_packages": list(exc.missing_packages),
                    "install_hint": exc.install_hint,
                },
            ) from exc
        except KronosDeviceError as exc:
            raise WebAPIError(400, exc.code, str(exc)) from exc
        except KronosValidationError as exc:
            raise WebAPIError(422, "invalid_kronos_config", str(exc)) from exc
        except KronosModelLoadError as exc:
            raise WebAPIError(502, exc.code, str(exc)) from exc
        except KronosError as exc:
            raise WebAPIError(500, exc.code, str(exc)) from exc

    def unload(self) -> KronosUnloadResult:
        """Release cached Kronos tokenizer and model weights from RAM/VRAM."""
        return self._core.unload()
