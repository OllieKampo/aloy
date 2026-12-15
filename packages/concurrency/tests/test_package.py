"""Packaging checks that hold for every aloy package."""

import subprocess
import sys
import sysconfig
from importlib.metadata import version

import pytest

import aloy.concurrency as package


def test_version_matches_the_installed_distribution() -> None:
    assert package.__version__ == version("aloy-concurrency")


def test_core_and_binding_versions_agree() -> None:
    from aloy.concurrency import _core

    assert _core.__core_version__ == _core.__version__


def test_aloy_is_a_namespace_shared_between_distributions() -> None:
    import aloy

    # A regular package (one with an __init__.py) would hide every other
    # aloy-* distribution installed beside this one.
    assert getattr(aloy, "__file__", None) is None


def test_every_public_name_exists() -> None:
    for name in package.__all__:
        assert hasattr(package, name), name


@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"),
    reason="needs a free-threaded build of Python",
)
def test_import_leaves_the_gil_disabled() -> None:
    # In a fresh interpreter, so that no other extension module decides it.
    code = "import sys, aloy.concurrency; print(sys._is_gil_enabled())"
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "False"
