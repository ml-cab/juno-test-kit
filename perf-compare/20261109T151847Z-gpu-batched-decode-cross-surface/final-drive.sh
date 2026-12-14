#!/usr/bin/env bash
# Final GPU pass on the final jar, one workload at a time: the cluster batch, then the two free-VRAM test classes repeated.
X=<scratch>; R=<repo>
P=$X/final-progress.txt; : > $P
echo "final-drive.sh: the Python analysis tool cluster-batch.py was removed on 2026-12-14 (no Python in the kit; git history has it)" >&2; exit 2
echo "cluster-batch exit=$?" >> $P
sleep 8
for i in 2 3 4 5; do bash $X/vram/run.sh $i; echo "vram-$i done" >> $P; sleep 8; done
echo "ALL DONE" >> $P
