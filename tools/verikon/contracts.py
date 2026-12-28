"""Core protocol and data types for the universal `hepqual` qualification harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Literal, Mapping, Optional, Protocol, Sequence, Tuple

ContractKind = Literal["smooth", "counting", "stochastic", "artifact"]
Verdict = Literal["PASS", "FAIL", "ERROR", "INCONCLUSIVE", "MISSING_EVIDENCE"]


class MissingArtifactError(RuntimeError):
    """Raised when a required native compiled artifact (.so/.dylib/binary) is absent on the host."""


@dataclass(frozen=True)
class Contract:
    kind: ContractKind
    rtol: float = 1e-11
    atol: float = 1e-13
    grad_rtol: float = 1e-10
    hvp_rtol: float = 1e-9
    require_nonzero_curvature: bool = True
    require_bit_identical_threads: bool = False
    requires_jax_executables: bool = False
    max_temp_fraction_of_args: float = 0.25
    max_const_bytes: int = 1_000_000


@dataclass(frozen=True)
class Case:
    name: str
    payload: Any
    seed: int
    size: str = "small"


@dataclass(frozen=True)
class Observation:
    outputs: Mapping[str, Any]
    state: Mapping[str, Any] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Target:
    name: str  # "cpu", "v100", "h200", etc.
    platform: str  # "cpu" or "gpu"
    min_device_gb: float = 0.0


@dataclass(frozen=True)
class CheckResult:
    name: str
    verdict: Verdict
    detail: str
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Receipt:
    schema: int
    framework: str
    tier: str
    target: str
    verdict: Verdict
    git_revision: str
    framework_tree_hash: str
    policy_digest: str
    hardware: Dict[str, Any]
    toolchain: Dict[str, Any]
    execution_configs: Sequence[Dict[str, Any]]
    checks: Sequence[Dict[str, Any]]
    limitations: Sequence[str]
    source_sha256: str = ""
    worktree_dirty: bool = False
    receipt_sha256: str = ""
    signature: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class System(Protocol):
    def observe(self, query: Any) -> Observation: ...
    def step(self, cmd: Any) -> None: ...
    def executables(self) -> Mapping[str, Tuple[Any, Tuple[Any, ...]]]: ...
    def effective_config(self) -> Mapping[str, Any]: ...
    def close(self) -> None: ...


class FrameworkSpec(Protocol):
    name: str

    def contract(self) -> Contract: ...
    def config_space(self, target: Target) -> Sequence[Mapping[str, Any]]: ...
    def gen_case(self, rng: Any, size: str) -> Case: ...
    def build(self, cfg: Mapping[str, Any], case: Case) -> System: ...
    def reference(self, case: Case) -> System: ...
    def gen_trajectory(self, rng: Any, case: Case, n_steps: int) -> Sequence[Any]: ...
    def fault_hooks(self, sys_obj: System) -> Sequence[Tuple[str, Callable[[Callable[..., Any]], Callable[[], None]]]]: ...


@dataclass(frozen=True)
class PerfContract:
    """Owner-protected structural & hardware performance policy for one framework."""

    workload: str
    target: str
    backend: Literal["jax", "native"]
    work_unit: str
    structural_exact: Mapping[str, int] = field(default_factory=dict)
    structural_max: Mapping[str, float] = field(default_factory=dict)
    complexity_max: Mapping[str, float] = field(default_factory=dict)
    required_metrics: Tuple[str, ...] = ("wall_s_per_unit", "cpu_s_per_unit", "peak_rss_bytes")
    primary: str = "wall_s_per_unit"
    min_gain: float = 0.05
    max_regression: Mapping[str, float] = field(default_factory=dict)
    max_cpu_work_amp: float = 1.5
    min_pairs: int = 5
    confidence: float = 0.95

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PerformanceProfile:
    """Tamper-evident performance evidence bound to a passing scientific qualification receipt."""

    schema: int
    framework: str
    tier: str
    mode: Literal["structural", "measured"]
    workload: str
    workload_sha256: str
    implementation: str
    target: str
    verdict: Verdict
    git_revision: str
    framework_tree_hash: str
    policy_digest: str
    qualification_sha256: str
    factors: Mapping[str, str]
    hardware: Dict[str, Any]
    config: Mapping[str, Any]
    work: Mapping[str, int]
    counters: Mapping[str, float]
    samples: Sequence[Mapping[str, float]]
    checks: Sequence[Dict[str, Any]]
    limitations: Sequence[str] = field(default_factory=tuple)
    source_sha256: str = ""
    worktree_dirty: bool = False
    cold: Mapping[str, float] = field(default_factory=dict)
    receipt_sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Benchmark(Protocol):
    def run(self) -> Any: ...
    def synchronize(self, result: Any) -> None: ...
    def counters(self) -> Mapping[str, float]: ...
    def work(self) -> Mapping[str, int]: ...
    def signature(self) -> str: ...
    def effective_config(self) -> Mapping[str, Any]: ...
    def close(self) -> None: ...

