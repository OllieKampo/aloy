"""Build every crate on the oldest Rust it says it supports.

    just msrv

That version is `rust-version` in the workspace's Cargo.toml, which cargo
publishes with each crate. Every other check runs on the pinned toolchain,
which is newer and takes syntax the older one refuses, so only a build on
the declared version shows when it is wrong.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def declared() -> str:
    """Read the workspace's minimum Rust version."""
    manifest = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    version: str = manifest["workspace"]["package"]["rust-version"]
    return version


def main() -> None:
    version = declared()
    # Quick when it is installed already. The minimal profile leaves out
    # clippy, rustfmt and the documentation.
    install = ["rustup", "toolchain", "install", version, "--profile", "minimal"]
    install.append("--no-self-update")
    if subprocess.run(install, cwd=ROOT).returncode:
        sys.exit(f"msrv: rustup could not install Rust {version}")
    # The libraries only, as a crate that depends on one builds them: tests
    # and benchmarks may use dependencies that need a newer Rust.
    check = ["cargo", f"+{version}", "check", "--workspace"]
    if subprocess.run(check, cwd=ROOT).returncode:
        sys.exit(
            f"msrv: the workspace does not build on Rust {version}, its declared "
            "minimum; change the code, or raise rust-version in Cargo.toml and "
            "the version each published crate's README names"
        )
    print(f"msrv: every crate builds on Rust {version}")


if __name__ == "__main__":
    main()
