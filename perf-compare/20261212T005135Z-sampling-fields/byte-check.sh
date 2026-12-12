#!/usr/bin/env bash
# Same requests (no logit_bias, no n) against the base and the candidate player jar; prints each reply's content.
S=${AB_DIR}
M=$HOME/.cache/juno/models/kit/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
# stdin is held open (sleep 600): the console exits at the end of its input.
for side in A B; do
  jar=$([ $side = A ] && ls $S/base-juno/juno-player/target/*shaded*.jar || ls $HOME/dev/juno-space/juno/juno-player/target/*shaded*.jar)
  java --enable-preview --enable-native-access=ALL-UNNAMED --add-modules jdk.incubator.vector -Xmx4g -jar $jar \
    --model-path $M --local --nodes 1 --cpu --api-port 28777 < <(sleep 600) > $S/byte-$side.log 2>&1 &
  pid=$!
  for i in $(seq 1 120); do curl -sf localhost:28777/v1/models >/dev/null && break; sleep 1; done
  for body in '{"messages":[{"role":"user","content":"Name three colours."}],"max_tokens":40,"temperature":0}' \
              '{"messages":[{"role":"user","content":"Tell me a story."}],"max_tokens":40,"temperature":0.9,"seed":42}' ; do
    curl -s localhost:28777/v1/chat/completions -H 'Content-Type: application/json' -d "$body" \
      | python3 -c 'import json,sys; r=json.load(sys.stdin); print(json.dumps([r["choices"], r["usage"]]))'
  done > $S/byte-$side.out
  curl -s localhost:28777/v1/inference -H 'Content-Type: application/json' \
    -d '{"modelId":"'"$(curl -s localhost:28777/v1/models | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')"'","messages":[{"role":"user","content":"Name three colours."}],"sampling":{"maxTokens":40,"temperature":0}}' \
    | python3 -c 'import json,sys; r=json.load(sys.stdin); print(json.dumps([r["text"], r["tokenCount"]]))' >> $S/byte-$side.out
  kill $pid; wait $pid 2>/dev/null
done
cmp $S/byte-A.out $S/byte-B.out && echo "IDENTICAL" || echo "DIFFERENT"; cat $S/byte-B.out | cut -c1-200
