#!/bin/bash
# Scientific-imaging data: MedMNIST+ 224px (PathMNIST = NCT-CRC-HE histopathology, OCTMNIST = retinal OCT) and EuroSAT multispectral (torchgeo mirror + splits).
D=${URT_ROOT:-$PWD/work}/data/raw/sci; mkdir -p $D; cd $D
get() { if [ ! -s "$2" ]; then wget -4 -nv -c --tries=20 -O "$2.part" "$1" && mv "$2.part" "$2"; fi; ls -la "$2"; }
H=https://huggingface.co/datasets/torchgeo/eurosat/resolve/main
for s in train val test; do get $H/eurosat-$s.txt eurosat-$s.txt; done
get $H/EuroSATallBands.zip EuroSATallBands.zip &
get https://zenodo.org/records/10519652/files/octmnist_224.npz octmnist_224.npz &
get https://zenodo.org/records/10519652/files/pathmnist_224.npz pathmnist_224.npz &
wait
echo DL_SCI_DONE
