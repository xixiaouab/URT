#!/bin/bash
R=${URT_ROOT:-$PWD/work}
cd "$(dirname "$0")/../.." && python data/prepare/prep_new.py 60 $SECTIONS
ls -la $R/cache | grep -i "sketch\|waterbirds\|ucf101\|domainnet"
