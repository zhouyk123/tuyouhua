#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/exact_match"
cache="${XDG_CACHE_HOME:-$HOME/.cache}/tuyouhua"
if ! command -v cargo >/dev/null && [ -x "$cache/rust-tools/cargo/bin/cargo" ]; then
    export RUSTUP_HOME="$cache/rust-tools/toolchains" CARGO_HOME="$cache/rust-tools/cargo"
    export PATH="$CARGO_HOME/bin:$PATH"
fi
export PYO3_PYTHON="${PYO3_PYTHON:-/usr/local/bin/python}"
export CARGO_TARGET_DIR="$cache/e064-cargo-target"
export RUSTFLAGS="-C target-cpu=native"
cargo build --locked --release -j 4
extension="$("$PYO3_PYTHON" -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')"
cp "$CARGO_TARGET_DIR/release/libexact_match.so" "exact_match$extension"
