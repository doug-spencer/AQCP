# Lazy imports to avoid importing torchquantum when not needed
# Import HardwareEfficient and HardwareEfficientWithAE directly where needed
from typing import Any

__all__ = ["HardwareEfficient", "HardwareEfficientWithAE"]


def __getattr__(name: str) -> Any:
    if name == "HardwareEfficient":
        from .hardware_eff import HardwareEfficient

        return HardwareEfficient
    elif name == "HardwareEfficientWithAE":
        from .hardware_eff_with_ae import HardwareEfficientWithAE

        return HardwareEfficientWithAE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
