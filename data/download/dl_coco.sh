#!/bin/bash
# COCO 2017 images + annotations, sequential single-stream downloads, resumable; log in data/raw/dl_coco.log
D=${URT_ROOT:-$PWD/work}/data/raw/coco; mkdir -p $D; cd $D
get() { if [ ! -s "$2" ]; then wget -q -c --tries=20 -O "$2.part" "$1" && mv "$2.part" "$2"; fi; ls -la "$2"; }
get http://images.cocodataset.org/annotations/annotations_trainval2017.zip annotations_trainval2017.zip
get http://images.cocodataset.org/zips/val2017.zip val2017.zip
get http://images.cocodataset.org/zips/train2017.zip train2017.zip
echo COCO_DONE
