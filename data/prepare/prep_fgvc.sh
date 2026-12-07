#!/bin/bash
R=${URT_ROOT:-$PWD/work}
P=${FGVC_ROOT:?set FGVC_ROOT to the folder with manifests/ and images/ of the five FGVC datasets}
cd "$(dirname "$0")/../.."
for d in cub nabirds flowers dogs cars; do
  python data/prepare/prep_cache.py $P/manifests/$d.csv $P/images $R/cache fgvc_$d --splits val:val test:test --workers 12 --mode crop &
done
wait; ls -la $R/cache | grep fgvc
