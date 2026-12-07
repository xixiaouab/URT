#!/bin/bash
D=${URT_ROOT:-$PWD/work}/data/raw; cd $D; rm -f waterbirds.tar.gz.part
get() { if [ ! -s "$2" ]; then wget -q -c -O "$2.part" "$1" && mv "$2.part" "$2"; fi; ls -la "$2"; }
get https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz cifar100.tar.gz
get http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz food101.tar.gz
get https://downloads.cs.stanford.edu/group/dro/waterbird_complete95_forest2water2.tar.gz waterbirds.tar.gz
echo ALL_DONE
