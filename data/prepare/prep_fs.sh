#!/bin/bash
R=${URT_ROOT:-$PWD/work}
D=$R/data; mkdir -p $D/img/pets $D/img/aircraft; cd $D/img
[ -d pets/images ] || { tar xzf $D/raw/pets_images.tar.gz -C pets & tar xzf $D/raw/pets_annotations.tar.gz -C pets & }
[ -d aircraft/fgvc-aircraft-2013b ] || tar xzf $D/raw/aircraft.tar.gz -C aircraft &
[ -d imagenet-r ] || tar xf $D/raw/imagenet-r.tar &
wait
cd "$(dirname "$0")/../.."
python data/prepare/prep_food.py &
python data/prepare/make_fewshot_manifests.py && python data/prepare/prep_misc.py
python data/prepare/prep_cache.py $D/manifests/inr.csv / $R/cache inr --splits train:train test:test --workers 14 &
for d in pets aircraft; do
  python data/prepare/prep_cache.py $D/manifests/fs_$d.csv / $R/cache fs_$d --splits test:test --workers 14 --mode crop &
done
wait
for d in flowers cars; do for s in x y; do ln -sf $R/cache/fgvc_${d}_test_$s.npy $R/cache/fs_${d}_test_$s.npy; done; cp $R/cache/fgvc_${d}_classes.txt $R/cache/fs_${d}_classes.txt; done
ls -la $R/cache | grep -E 'fs_|inr|cifar100|food'; cat $R/cache/fs_*_classes.txt | tr "\n" " "
