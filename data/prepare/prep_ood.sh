#!/bin/bash
R=${URT_ROOT:-$PWD/work}
cd "$(dirname "$0")/../.." && python data/prepare/prep_ood.py 56
ls -la $R/cache | grep in1k
