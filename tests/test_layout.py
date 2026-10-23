"""The project layout is in place: every part of the package imports."""
import importlib

import pytest

PACKAGES = ["ota", "ota.retrieval", "ota.training", "ota.agent", "ota.tools",
            "ota.guardrails", "ota.eval", "ota.app"]


@pytest.mark.parametrize("name", PACKAGES)
def test_package_imports(name):
    importlib.import_module(name)
