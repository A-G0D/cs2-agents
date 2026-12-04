#!/bin/zsh
# visibility for every dust2 match that has it, plus labels for the first N of those (~33 MB/match total)
n=$1; out="$(cd "$(dirname "$0")/.." && pwd)"/data/cs1k/de_dust2; B="https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset/resolve/main"
curl -s "https://huggingface.co/api/datasets/ArnieRamesh/CounterStrike-Dataset/tree/main/annotations/map=de_dust2" \
 | python3 -c "import json,sys;[print(f['path'].split('match=')[1]) for f in json.load(sys.stdin)]" | head -$n | while read m; do
  mkdir -p $out/$m
  [ -s $out/$m/visibility.parquet ] || curl -sfL -o $out/$m/visibility.parquet "$B/annotations/map=de_dust2/match=$m/visibility.parquet" || echo "FAIL $m vis"
  for f in actions states events; do
    [ -s $out/$m/$f.parquet ] || curl -sfL -o $out/$m/$f.parquet "$B/labels/map=de_dust2/match=$m/$f.parquet" || echo "FAIL $m $f"
  done
done
du -sh $out
