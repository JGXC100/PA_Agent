"""PA Agent market scanner: zero-token prefilter, single-stage fast scan, and funnel runner."""
from __future__ import annotations

from pa_agent.scanner.checkpoint import ScanCheckpointStore
from pa_agent.scanner.funnel import (
    MarketFunnelRunner,
    deep_result_from_record,
    export_csv_report,
    export_json_report,
    export_markdown_report,
)
from pa_agent.scanner.models import (
    PRICING_PRESETS,
    DeepScanResult,
    FastAction,
    FastScanConfig,
    FastScanResult,
    FunnelConfig,
    FunnelItem,
    FunnelSummary,
    PrefilterConfig,
    PrefilterResult,
    PricingPreset,
    PricingRate,
    ScanMode,
    resolve_pricing_rate,
)
from pa_agent.scanner.prefilter import evaluate_prefilter, is_st_or_delisting
from pa_agent.scanner.single_stage import (
    FAST_SCAN_SYSTEM_PROMPT,
    SingleStageScanner,
    build_fast_scan_messages,
    normalize_fast_scan_payload,
)
from pa_agent.scanner.universe import (
    DataSourceFrameLoader,
    fetch_ashare_universe,
    load_symbols_from_file,
)

__all__ = [
    "FAST_SCAN_SYSTEM_PROMPT",
    "PRICING_PRESETS",
    "DataSourceFrameLoader",
    "DeepScanResult",
    "FastAction",
    "FastScanConfig",
    "FastScanResult",
    "FunnelConfig",
    "FunnelItem",
    "FunnelSummary",
    "MarketFunnelRunner",
    "PrefilterConfig",
    "PrefilterResult",
    "PricingPreset",
    "PricingRate",
    "ScanCheckpointStore",
    "ScanMode",
    "SingleStageScanner",
    "build_fast_scan_messages",
    "deep_result_from_record",
    "evaluate_prefilter",
    "export_csv_report",
    "export_json_report",
    "export_markdown_report",
    "fetch_ashare_universe",
    "is_st_or_delisting",
    "load_symbols_from_file",
    "normalize_fast_scan_payload",
    "resolve_pricing_rate",
]
