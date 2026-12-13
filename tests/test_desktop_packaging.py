"""Keep the frozen SEG reader usable on both desktop platforms."""
from pathlib import Path
import re

import pytest


@pytest.mark.parametrize("script", ["build-desktop-bundle.ps1", "build_desktop_bundle.py"])
def test_desktop_bundle_collects_highdicom_standard_tables(script):
    source = (Path(__file__).parents[1] / "scripts" / script).read_text(encoding="utf-8")
    assert re.search(r'"--collect-(?:data|all)",\s*"highdicom"', source)
