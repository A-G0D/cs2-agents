#!/bin/sh
# Release wasm build of the core into web/core.wasm; prints the byte size.
set -e
cd "$(dirname "$0")/core"
[ "$(od -An -tx1 -N8 ../web/policy.bin | tr -d ' \n')" = 43534c5002000000 ] || { echo "web/policy.bin header is not CSLP version 2" >&2; exit 1; }
# keep the builder's home folder out of the panic messages inside the shipped file
RUSTFLAGS="--remap-path-prefix=$HOME=~" cargo build --release --target wasm32-unknown-unknown -j 2
if grep -q -a "$HOME" target/wasm32-unknown-unknown/release/counterslap_core.wasm; then echo "core.wasm still names the home folder" >&2; exit 1; fi
cp target/wasm32-unknown-unknown/release/counterslap_core.wasm ../web/core.wasm.tmp && mv ../web/core.wasm.tmp ../web/core.wasm
wc -c < ../web/core.wasm
# The page downloads the gzip copy (about 0.4 MB instead of 13.7 MB) and inflates it with DecompressionStream.
gzip -9 -c ../web/policy.bin > ../web/policy.bin.gz.tmp && mv ../web/policy.bin.gz.tmp ../web/policy.bin.gz && wc -c < ../web/policy.bin.gz
