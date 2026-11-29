"""Benchmark report models.

In-memory report model and its row types, consumed by both the stdout and GFM
markdown renderers. The builder and renderers live in ``bench.report``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class QualityRow:
    """One row in a quality results table, for whichever metric lane owns it."""

    session_id: str
    duration: float
    cpwer: float | None
    orcwer: float | None
    dicpwer: float | None
    der: float | None
    error: str | None = None
    wder: float | None = None
    wder_claimed: float | None = None
    abstention_rate: float | None = None
    dropped_words: int | None = None
    dropped_runs: int | None = None


@dataclass
class PerformanceRow:
    """One row in the performance results table."""

    session_id: str
    rep: int
    duration: float
    wall_seconds: float
    throughput: float
    peak_pss_kb: float | None
    peak_pss_delta_kb: float | None
    peak_vram_mib: float | None
    peak_vram_delta_mib: float | None
    peak_gpu_util_pct: float | None
    peak_cpu_pct: float | None
    observed_profile: str
    ttft: float | None = None


@dataclass
class BenchReport:
    """In-memory report model consumed by both renderers.

    Quality figures are held per metric lane: ``quality_rows`` /
    ``quality_combined`` are the Raw Metric Lane, ``normalized_quality_rows`` /
    ``normalized_quality_combined`` the Normalized Metric Lane.
    """

    subcommand: str
    timestamp: str
    out_dir: str
    git_sha: str
    total_wall_seconds: float
    stream: bool
    server_config: dict[str, str | bool]
    workload_set: list[str]
    quality_rows: list[QualityRow] = field(default_factory=list)
    quality_combined: QualityRow | None = None
    normalized_quality_rows: list[QualityRow] = field(default_factory=list)
    normalized_quality_combined: QualityRow | None = None
    quality_footnotes: list[str] = field(default_factory=list)
    performance_rows: list[PerformanceRow] = field(default_factory=list)
    versions: dict[str, str] = field(default_factory=dict)
    cli_args: list[str] = field(default_factory=list)
