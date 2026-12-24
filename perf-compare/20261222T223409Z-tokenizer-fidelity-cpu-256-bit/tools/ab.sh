#!/usr/bin/env bash
S=$1; R=<repos>; K=$R/juno-test-kit/target/classes
A=$S/release-src/juno-player/target/juno-player-0.1.3-shaded.jar; B=$R/juno/juno-player/target/juno-player-0.1.3-shaded.jar
line=$(head -1 $R/juno-test-kit/juno-kit-results/20261222T223409Z-quick/probes/cpu.throughput.tinyllama.128.log)
heap=$(grep -oE -- '-Xmx[0-9a-zA-Z]+' <<<"$line" | head -1); heap=${heap#-Xmx}
F="--enable-preview --enable-native-access=ALL-UNNAMED --add-opens java.base/java.lang=ALL-UNNAMED --add-opens java.base/java.nio=ALL-UNNAMED --add-modules jdk.incubator.vector -XX:+UseG1GC -Xms$heap -XX:+AlwaysPreTouch -Xmx$heap"
echo "heap $heap"
i=0; for s in A B B A A B B A; do i=$((i+1)); o=$S/tp-$i-$s
java $F -cp ${!s}:$K cab.ml.juno.kit.ProbeMain ThroughputProbe tp $o.json model=$HOME/.cache/juno/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf nPrompt=128 gpu=false >$o.log 2>&1 || echo "failed $i $s"
jq -r --arg s "$i $s" '"\($s) prefill \(.readings[0].values|map(.*10|round/10)) gen \(.readings[1].values|map(.*10|round/10))"' $o.json; done
