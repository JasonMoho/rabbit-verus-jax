"""Framework adapters for the `hepqual` qualification harness."""

from __future__ import annotations

from typing import Dict

from ..contracts import FrameworkSpec


def load_adapters() -> Dict[str, FrameworkSpec]:
    adapters: Dict[str, FrameworkSpec] = {}
    for mod_name, cls_name, key in (
        ("scetlib", "ScetlibSpec", "scetlib"),
        ("rabbit", "RabbitSpec", "rabbit"),
        ("narf", "NarfSpec", "narf"),
        ("guinea_pig", "GuineaPigSpec", "guinea-pig"),
        ("egm_tnp", "EgmTnpSpec", "egm_tnp"),
        ("recoil", "RecoilSpec", "recoil"),
    ):
        try:
            mod = __import__(f"{__name__}.{mod_name}", fromlist=[cls_name])
            adapters[key] = getattr(mod, cls_name)()
        except ImportError:
            pass
    return adapters
