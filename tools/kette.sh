#!/bin/sh
# Ein Training zur Zeit: AlphaZero und MuZero 5x5, je zwei Zufalls-Seeds, gleiche Partienzahl. Aufruf: PY=<Python mit torch> sh tools/kette.sh
cd "$(dirname "$0")/.."
PY="${PY:-python}"
for seed in 1 2; do
  "$PY" -X utf8 -B tools/mzh_train.py az $seed 40000 5000,10000,20000,30000
  "$PY" -X utf8 -B tools/mzh_train.py mz $seed 40000 5000,10000,20000,30000
done
echo KETTE FERTIG
