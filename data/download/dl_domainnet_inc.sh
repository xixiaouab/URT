#!/bin/bash
# dataset downloads: two sequential single-stream wget chains, resumable, logs in data/raw/dl3_*.log
D=${URT_ROOT:-$PWD/work}/data/raw; mkdir -p $D/domainnet $D/inc; cd $D
get() { if [ ! -s "$2" ]; then wget -q -c --tries=20 -O "$2.part" "$1" && mv "$2.part" "$2"; fi; ls -la "$2"; }
B=http://csr.bu.edu/ftp/visda/2019/multi-source
(
get https://worksheets.codalab.org/rest/bundles/0x505056d5cdea4e4eaa0e242cbfe2daa4/contents/blob/ waterbirds_v1.0.tar.gz
get https://huggingface.co/datasets/songweig/imagenet_sketch/resolve/main/data/ImageNet-Sketch.zip imagenet-sketch.zip
get https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip ucf101_splits.zip
get https://www.crcv.ucf.edu/data/UCF101/UCF101.rar UCF101.rar
for d in clipart infograph painting quickdraw real sketch; do
  for s in train test; do get $B/domainnet/txt/${d}_$s.txt domainnet/${d}_$s.txt; done
  case $d in clipart|painting) get $B/groundtruth/$d.zip domainnet/$d.zip;; *) get $B/$d.zip domainnet/$d.zip;; esac
done
echo STREAM1_DONE ) > $D/dl3_a.log 2>&1 &
(
for c in noise blur weather digital; do get https://zenodo.org/records/2235448/files/$c.tar inc/$c.tar; done
echo STREAM2_DONE ) > $D/dl3_b.log 2>&1 &
wait
