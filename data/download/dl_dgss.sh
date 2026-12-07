#!/bin/bash
# dl_dgss.sh: GTAV (Playing for Data, 10 image + 10 label parts) and BDD100K semantic segmentation, resumable; Cityscapes and ACDC need an account
D=${URT_ROOT:-$PWD/work}/data/raw/dgss; mkdir -p $D/gtav $D/bdd; cd $D
wget -4 -c -nv -P bdd http://dl.yf.io/bdd100k/bdd100k_seg_maps.zip http://dl.yf.io/bdd100k/LICENSE.txt
for i in 01 02 03 04 05 06 07 08 09 10; do
  wget -4 -c -nv -P gtav https://download.visinf.tu-darmstadt.de/data/from_games/data/${i}_labels.zip
  wget -4 -c -nv -P gtav https://download.visinf.tu-darmstadt.de/data/from_games/data/${i}_images.zip
done
wget -4 -c -nv -P gtav https://download.visinf.tu-darmstadt.de/data/from_games/code/read_mapping.zip
ls -la gtav bdd; echo DL_DGSS_DONE
