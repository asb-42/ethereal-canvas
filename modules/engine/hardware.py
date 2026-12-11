"""
Hardware discovery for the engine layer.

The application targets large **unified-memory** workstations — a DGX Spark
(GB10, ~128 GB) now and a Mac Studio (~256–512 GB) later — not small discrete
GPUs. That changes the memory strategy: CPU and GPU share one pool, so
offloading weights to "CPU" does not free device memory. The profile produced
here is what the memory planner and the UI read, instead of hard-coding
device logic.

torch is imported lazily: this module must import (and `probe()` must run)
without it, so tests and CLI paths stay light.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import os
import platform
import shutil
from typing import Optional

_BYTES_PER_GIB = 1024 ** 3

_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class HardwareProfile:
    """A best-effort snapshot of the machine the app is running on."""

    accelerators: tuple = ()          # tuple of dicts: name/kind/memory_total/...
    unified_memory: bool = False
    target_tier: str = "unknown"      # dgx-spark | mac-studio | unknown
    cpu_count: int = 0
    system_ram_bytes: int = 0
    disk_free_bytes: int = 0
    notes: tuple = ()

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def total_memory_bytes(self) -> int:
        """The pool the models actually share (unified) or 0 if unknown."""
        if self.accelerators:
            return int(self.accelerators[0].get("memory_total") or 0)
        return self.system_ram_bytes


def _system_ram_bytes() -> int:
    try:
        import psutil  # optional
        return int(psutil.virtual_memory().total)
    except Exception:
        pass
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return 0


def _disk_free_bytes(root: Optional[Path] = None) -> int:
    try:
        return int(shutil.disk_usage(str(root or _REPO_ROOT)).free)
    except OSError:
        return 0


def _env_override(name: str) -> Optional[bool]:
    raw = os.environ.get(name)
    if raw is None:
        return None
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _is_unified(system: str, machine: str, accel_names: list[str]) -> bool:
    override = _env_override("EC_UNIFIED_MEMORY")
    if override is not None:
        return override
    if system == "Darwin" and machine in ("arm64", "aarch64"):
        return True                       # Apple Silicon
    if any("gb10" in n.lower() or "dgx" in n.lower() for n in accel_names):
        return True                       # GB10 / DGX Spark
    return False


def _target_tier(system: str, machine: str, accel_names: list[str]) -> str:
    if any("gb10" in n.lower() or "dgx" in n.lower() for n in accel_names):
        return "dgx-spark"
    if system == "Darwin" and machine in ("arm64", "aarch64"):
        return "mac-studio"
    return "unknown"


def _cuda_accelerators(notes: list[str]) -> list[dict]:
    try:
        import torch
    except Exception:
        notes.append("torch not importable: accelerator enumeration skipped")
        return []
    accels: list[dict] = []
    try:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total = int(getattr(props, "total_memory", 0) or 0)
            free = 0
            try:
                free, total = torch.cuda.mem_get_info(0)  # (free, total)
                free, total = int(free), int(total)
            except Exception:
                pass
            capability = f"{getattr(props, 'major', '?')}.{getattr(props, 'minor', '?')}"
            accels.append({
                "name": torch.cuda.get_device_name(0),
                "kind": "cuda",
                "memory_total": total,
                "memory_free": free,
                "capability": capability,
            })
        if getattr(getattr(torch, "backends", None), "mps", None) is not None:
            if torch.backends.mps.is_available():
                accels.append({
                    "name": "Apple MPS",
                    "kind": "metal",
                    "memory_total": 0,   # unified: covered by system RAM
                    "memory_free": 0,
                    "capability": platform.machine(),
                })
    except Exception as exc:  # never let probing kill startup
        notes.append(f"accelerator probe error: {type(exc).__name__}: {exc}")
    return accels


def probe(root: Optional[Path] = None) -> HardwareProfile:
    """Inspect the current machine. Never raises; degrades to partial data."""
    notes: list[str] = []
    system = platform.system()
    machine = platform.machine()
    accelerators = tuple(_cuda_accelerators(notes))
    names = [a.get("name", "") for a in accelerators]
    unified = _is_unified(system, machine, names)
    tier = _target_tier(system, machine, names)
    if tier == "unknown":
        notes.append("not a recognized target tier (DGX Spark / Mac Studio)")
    return HardwareProfile(
        accelerators=accelerators,
        unified_memory=unified,
        target_tier=tier,
        cpu_count=os.cpu_count() or 0,
        system_ram_bytes=_system_ram_bytes(),
        disk_free_bytes=_disk_free_bytes(root),
        notes=tuple(notes),
    )


_cached: Optional[HardwareProfile] = None


def cached_probe(root: Optional[Path] = None) -> HardwareProfile:
    """Probe once per process; the hardware does not change under us."""
    global _cached
    if _cached is None:
        _cached = probe(root)
    return _cached
