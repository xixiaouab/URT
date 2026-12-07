#!/bin/bash
D=${URT_ROOT:-$PWD/work}/data; mkdir -p $D/img/ade; cd $D/raw
[ -s ade20k.zip ] || { wget -q -c --tries=20 -O ade20k.zip.part http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip && mv ade20k.zip.part ade20k.zip; }
ls -la ade20k.zip; [ -d $D/img/ade/ADEChallengeData2016 ] || unzip -q ade20k.zip -d $D/img/ade
ls $D/img/ade/ADEChallengeData2016/images/training | wc -l; ls $D/img/ade/ADEChallengeData2016/images/validation | wc -l; ls $D/img/ade/ADEChallengeData2016/annotations/training | wc -l
