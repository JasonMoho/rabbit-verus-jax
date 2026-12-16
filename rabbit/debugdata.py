"""Drop-in `rabbit.debugdata` (`FitDebugData`) inspection helper."""

from __future__ import annotations

from typing import Any

import numpy as np


class FitDebugData:
    """Lightweight inspection helper wrapping `FitInputData`."""

    def __init__(self, indata: Any):
        self.indata = indata
        self.procs = [p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in indata.procs]
        self.systs = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in indata.systs]
        self.channels = list(getattr(indata, "channel_info", {}).keys())

    def summary(self) -> dict[str, Any]:
        return {
            "nbins": int(self.indata.nbins),
            "nbinsfull": int(getattr(self.indata, "nbinsfull", self.indata.nbins)),
            "nprocs": len(self.procs),
            "nsysts": len(self.systs),
            "channels": list(self.channels),
            "sparse": bool(getattr(self.indata, "sparse", False)),
            "data_sum": float(np.sum(np.asarray(self.indata.data_obs, dtype=np.float64))),
        }


__all__ = ["FitDebugData"]
