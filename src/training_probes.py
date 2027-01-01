"""Load optional checkpoint probes only when a recipe or existing report needs them."""

from importlib import import_module
from types import ModuleType


def training_probes(train: dict, *, required: bool = False) -> ModuleType | None:
    if not required and not train.get("workbench", {}).get("enabled", False):
        return None
    try:
        return import_module("src.workbench_report")
    except ModuleNotFoundError as exc:
        if exc.name != "src.workbench_report":
            raise
        raise ValueError(
            "This run requires the optional Workbench extension. Install it to continue this run "
            "or remove train.workbench for a new training run."
        ) from exc
