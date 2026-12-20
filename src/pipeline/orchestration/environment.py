"""Runtime and installed-package provenance for experiment manifests.

Only non-secret, machine/runtime metadata is collected here. In particular, this
module deliberately does not copy environment variables, command lines, or cache
paths into a manifest.
"""

from __future__ import annotations

import platform
import sys
from importlib import metadata
from typing import Any


def collect_package_versions() -> dict[str, str]:
    """Return installed distribution versions keyed by their project names."""
    versions: dict[str, str] = {}
    for distribution in metadata.distributions():
        name = distribution.metadata.get("Name")
        if not name:
            continue
        try:
            version = distribution.version
        except (AttributeError, ValueError):
            continue
        versions[str(name)] = str(version)
    return dict(sorted(versions.items(), key=lambda item: item[0].lower()))


def collect_environment() -> dict[str, Any]:
    """Collect Python, OS, CUDA and GPU details without importing torch eagerly."""
    environment: dict[str, Any] = {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable_basename": _executable_basename(),
        },
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "cuda": {
            "available": False,
            "runtime_version": None,
            "cudnn_version": None,
        },
        "gpus": [],
    }

    try:
        import torch
    except (ImportError, OSError) as error:
        environment["cuda"]["inspection_error"] = (
            f"{type(error).__name__}: {error}"
        )
        return environment

    try:
        cuda_available = bool(torch.cuda.is_available())
        environment["cuda"] = {
            "available": cuda_available,
            "runtime_version": getattr(torch.version, "cuda", None),
            "cudnn_version": _cudnn_version(torch),
            "torch_version": str(torch.__version__),
        }
        if cuda_available:
            environment["gpus"] = [
                _gpu_details(torch, index)
                for index in range(torch.cuda.device_count())
            ]
    except (AttributeError, RuntimeError, OSError) as error:
        environment["cuda"]["inspection_error"] = (
            f"{type(error).__name__}: {error}"
        )

    return environment


def _gpu_details(torch: Any, index: int) -> dict[str, Any]:
    details: dict[str, Any] = {"index": index}
    try:
        details["name"] = torch.cuda.get_device_name(index)
        capability = torch.cuda.get_device_capability(index)
        details["compute_capability"] = ".".join(str(part) for part in capability)
        properties = torch.cuda.get_device_properties(index)
        details["total_memory_bytes"] = int(properties.total_memory)
        details["multi_processor_count"] = int(
            getattr(properties, "multi_processor_count", 0)
        )
    except (AttributeError, RuntimeError, OSError) as error:
        details["inspection_error"] = f"{type(error).__name__}: {error}"
    return details


def _cudnn_version(torch: Any) -> int | None:
    try:
        if not torch.backends.cudnn.is_available():
            return None
        version = torch.backends.cudnn.version()
        return int(version) if version is not None else None
    except (AttributeError, RuntimeError, OSError):
        return None


def _executable_basename() -> str:
    # A full executable path can disclose a username. The basename still helps
    # distinguish Python/venv launchers without recording that local path.
    return sys.executable.replace("\\", "/").rsplit("/", 1)[-1]
