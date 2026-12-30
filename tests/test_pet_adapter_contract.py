"""The Web adapter must load even when a core revision moves private helpers."""

from pathlib import Path
from runpy import run_path
import sys
from types import ModuleType

from isotome_core import pet_quantification as core


def test_pet_adapter_needs_only_the_public_core_api(monkeypatch):
    api = ModuleType(core.__name__)
    for name in dir(core):
        if not name.startswith("_"):
            setattr(api, name, getattr(core, name))
    monkeypatch.setitem(sys.modules, core.__name__, api)
    adapter = run_path(str(Path(__file__).parents[1] / "app/services/pet_quantification.py"))
    assert adapter["build_pet_quantification_context"] is core.build_pet_quantification_context
    assert adapter["apply_pet_mapping"] is core.apply_pet_mapping
