# One entry point for every check. Run `just` to list the recipes.
# Needs: Rust (rustup), uv and just. Everything else is installed by uv.
# On Linux, `just wheels` also takes Docker, to test the musl wheels.

set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

uv := "uv run --all-packages"

# List the recipes.
default:
    @just --list

# Build every package in editable mode and install the dev tools.
setup:
    uv sync --all-packages

# Everything CI checks, in the order that fails fastest.
check: rules fmt-check lint test types api package msrv

# Format Rust and Python in place.
fmt:
    cargo fmt --all
    {{ uv }} ruff format
    {{ uv }} ruff check --fix

# Fail if anything is not formatted.
fmt-check:
    cargo fmt --all --check
    {{ uv }} ruff format --check

# Lint Rust and Python.
lint:
    cargo clippy --workspace --all-targets -- -D warnings
    {{ uv }} ruff check

# Run the Rust and Python tests: `just test` or `just test graphs`.
test package="":
    {{ if package == "" { "cargo test" } else if path_exists("packages/" + package + "/core") == "true" { "cargo test -p aloy-" + package + "-core" } else { "" } }}
    {{ uv }} pytest {{ if package == "" { "" } else { "packages/" + package + "/tests packages/" + package + "/python" } }}

# Type-check the Python layers and compare the stubs with the compiled modules.
types:
    {{ uv }} python tools/typecheck.py

# Fail if a package's public API differs from its API.txt.
api:
    {{ uv }} python tools/api.py check

# Package every crate bound for crates.io and build it from its package.
# `publish --dry-run` skips crates marked `publish = false`; `package` would not.
package:
    cargo publish --workspace --dry-run --allow-dirty

# Build every crate on the oldest Rust it supports: rust-version in Cargo.toml.
msrv:
    uv run --no-project python tools/msrv.py

# Rewrite API.txt from the code. Review the diff and add a changelog entry.
api-update:
    {{ uv }} python tools/api.py update

# Check the repository's own rules: word budgets, READMEs, licences, crates.
rules:
    uv run --no-project python tools/rules.py

# Run a package's benchmarks against its named baseline.
bench package:
    cargo bench -p aloy-{{ if package == "polling" { error("polling has no crate to bench: `just jitter` times its scheduler") } else { package } }}-core
    {{ uv }} --group bench pytest packages/{{ package }}/benches --benchmark-only --benchmark-columns=min,mean,stddev,rounds --benchmark-sort=mean

# Time how late polls start. Leave the machine idle for the four minutes it takes.
jitter *arguments:
    {{ uv }} python packages/polling/benches/tick_jitter.py {{ arguments }}

# Build every wheel kind and prove the packages install side by side.
wheels *arguments:
    uv run --no-project python tools/wheels.py {{ arguments }}

# Say what a merge of this commit to main would release.
release-plan:
    -git fetch --quiet --tags origin
    uv run --no-project python tools/release.py plan

# Say where the work stands: branch, plan, open milestone.
@status:
    uv run --no-project python tools/status.py

# Claude Code's Stop hook (.claude/settings.json). Not for use by hand.
@stop-hook:
    uv run --no-project python tools/status.py --stop-hook

# Create packages/<area>/ from the template.
new-package area purpose:
    uv run --no-project python tools/new_package.py {{ area }} --purpose "{{ purpose }}"
