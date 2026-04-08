from jd.adapters.base import ModelAdapter
from jd.adapters.dino import DINOAdapter
from jd.adapters.ijepa import IJEPAAdapter
from jd.adapters.vjepa import VJEPAAdapter
from jd.adapters.vjepa2 import VJEPA2Adapter
from jd.adapters.vjepa2_official import VJEPA21Adapter, VJEPA2OfficialAdapter

ADAPTERS: dict[str, type[ModelAdapter]] = {
    DINOAdapter.registry_key: DINOAdapter,
    IJEPAAdapter.registry_key: IJEPAAdapter,
    VJEPAAdapter.registry_key: VJEPAAdapter,
    VJEPA2Adapter.registry_key: VJEPA2Adapter,
    VJEPA2OfficialAdapter.registry_key: VJEPA2OfficialAdapter,
    VJEPA21Adapter.registry_key: VJEPA21Adapter,
}


def get_adapter_class(name: str) -> type[ModelAdapter]:
    try:
        return ADAPTERS[name]
    except KeyError as exc:
        available = ", ".join(sorted(ADAPTERS))
        raise KeyError(f"unknown adapter '{name}'. available adapters: {available}") from exc
