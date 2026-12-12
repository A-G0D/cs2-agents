#!/bin/zsh
set -eu
cd "${0:A:h}/sim"
export PATH="$HOME/.cargo/bin:$PATH"
exec cargo run --offline --locked --bin spectate -- --open "$@"
