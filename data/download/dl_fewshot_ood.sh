#!/bin/bash
# sequential single-stream downloads of the small datasets (about 8 GB in total)
D=${URT_ROOT:-$PWD/work}/data/raw; mkdir -p $D; cd $D
get() { [ -s "$2" ] || wget -q -c -O "$2.part" "$1" && mv "$2.part" "$2"; ls -la "$2"; }
get https://thor.robots.ox.ac.uk/datasets/pets/images.tar.gz pets_images.tar.gz
get https://thor.robots.ox.ac.uk/datasets/pets/annotations.tar.gz pets_annotations.tar.gz
get https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar imagenet-a.tar
get https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar imagenet-r.tar
get https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz imagenetv2.tar.gz
get https://nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2.tar.gz waterbirds.tar.gz
get https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz aircraft.tar.gz
echo ALL_DONE
