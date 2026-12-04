#!/bin/zsh
# fetch actions/states/events for the first N matches of a map (state-only, no video)
map=$1; n=$2; out="$(cd "$(dirname "$0")/.." && pwd)"/data/cs1k/$map
curl -s "https://huggingface.co/api/datasets/ArnieRamesh/CounterStrike-Dataset/tree/main/labels/map=$map" \
 | python3 -c "import json,sys;[print(f['path'].split('match=')[1]) for f in json.load(sys.stdin)]" | head -$n | while read m; do
  mkdir -p $out/$m
  for f in actions states events; do
    [ -s $out/$m/$f.parquet ] || curl -sfL -o $out/$m/$f.parquet "https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset/resolve/main/labels/map=$map/match=$m/$f.parquet" || echo "FAIL $m $f"
  done
done
du -sh $out; ls $out | wc -l
