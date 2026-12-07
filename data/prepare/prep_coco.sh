#!/bin/bash
# unzip COCO 2017 into data/img/coco and install pycocotools
R=${URT_ROOT:-$PWD/work}
mkdir -p $R/data/img/coco
cd $R/data/img/coco
for z in annotations_trainval2017 val2017 train2017; do
  if [ ! -e $z.done ]; then unzip -q -o $R/data/raw/coco/$z.zip && touch $z.done; fi
  echo "$z unzipped"
done
ls train2017 | wc -l; ls val2017 | wc -l; ls annotations
python -m pip install pycocotools 2>&1 | tail -2
python -c "import pycocotools.mask as m; print('pycocotools ok')"
echo PREP_COCO_DONE
