"""Drop-in `rabbit.mappings.mapping` (`BaseMapping`) base class."""

from __future__ import annotations

from typing import Any


class BaseMapping:
    """Minimal base class compatible with postprocessing mapping subclasses."""

    def __init__(self, indata: Any, key: str = "BaseMapping", **kwargs: Any):
        self.indata = indata
        self.key = str(key)
        self.channel_info = getattr(indata, "channel_info", {})
        self.dtype = getattr(indata, "dtype", None)

    def compute_flat(self, params: Any, observables: Any) -> Any:
        return observables

    def compute_flat_per_process(self, params: Any, observables: Any) -> Any:
        return observables


__all__ = ["BaseMapping"]
