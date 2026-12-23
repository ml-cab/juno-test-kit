#!/usr/bin/env bash
# One fresh server and one timed HTTP call per engine and round, one after another.
#   MODEL=… JUNO_BUILDS=… LLAMA_SERVER=… tools/run.sh <new output directory>
# Optional: ENGINES="0.1.1 0.1.2 0.1.3 llamacpp"  ROUNDS=3  PORT=18110
# Needs bash, curl, jq, bc, ss, setsid.
export LC_ALL=C   # decimal points: a comma locale breaks the arithmetic on EPOCHREALTIME
set -u
T=$(cd "$(dirname "$0")" && pwd); O=${1:?output directory}; P=${PORT:-18110}
export MODEL LLAMA_SERVER JUNO_BUILDS
[ -e "$O" ] && { echo "$O exists already"; exit 1; }
mkdir -p "$O/raw"; O=$(cd "$O" && pwd); export PID_FILE=$O/srv.pid
ss -ltn | grep -q ":$P " && { echo "port $P is in use"; exit 1; }
stop(){ [ -f "$PID_FILE" ] && kill -- -"$(cat "$PID_FILE")" 2>/dev/null; rm -f "$PID_FILE"; }
trap stop EXIT
req(){ # engine temperature max_tokens
  jq -n --arg m "$ID" --argjson t "$2" --argjson n "$3" '{model:$m,messages:[{role:"user",content:"write me a Quick sort in Java"}],max_tokens:$n,temperature:$t,top_p:0.9,frequency_penalty:0,presence_penalty:0,stream:false}' |
  case $1 in
    llama*) jq '.+{top_k:50,min_p:0,repeat_penalty:1.0,samplers:["temperature","top_k","top_p"]}' ;;
    *) jq '.+{x_juno_top_k:50}' ;;
  esac; }
call(){ curl -s -o "$1" -w '%{http_code} %{time_total}' -H 'content-type: application/json' -d @- localhost:$P/v1/chat/completions; }
one(){ # engine round
  local e=$1 r=$2 o=$O/raw/$1-$2 t0=$EPOCHREALTIME up w
  setsid "$T/srv.sh" "$e" $P >"$o.log" 2>&1 &
  until curl -sf localhost:$P/v1/models >"$O/models.tmp" && { [[ $e != llama* ]] || curl -sf localhost:$P/health >/dev/null; }; do
    sleep .2; [ $(( ${EPOCHREALTIME%.*}-${t0%.*} )) -gt 60 ] && { echo "$e did not start, see $o.log"; exit 1; }
  done
  up=$(echo "$EPOCHREALTIME-$t0" | bc); ID=$(jq -r '.data[0].id' "$O/models.tmp"); sleep 3
  req "$e" 0.7 200 >"$o.req"; w=$(call "$o.json" <"$o.req")
  echo "$r $e ready=$up http/total=$w $(jq -c '{u:.usage|{p:.prompt_tokens,c:.completion_tokens},f:.choices[0].finish_reason,t:(.timings//{}|{prompt_per_second,predicted_per_second})}' "$o.json")" | tee -a "$O/results.txt"
  if [ "$r" = 1 ]; then for t in 0.01 1.9; do req "$e" $t 24 | call "$O/t.tmp" >/dev/null
    echo "$e T=$t: $(jq -c '.choices[0].message.content' "$O/t.tmp")"; done | tee -a "$O/temperature-check.txt"; fi
  stop; while ss -ltn | grep -q ":$P "; do sleep .2; done; sleep 5; }
A=(${ENGINES:-0.1.1 0.1.2 0.1.3 llamacpp}); n=${#A[@]}
for r in $(seq "${ROUNDS:-3}"); do for ((i=0;i<n;i++)); do one "${A[$(( (i+(r-1)*2)%n ))]}" "$r"; done; done
rm -f "$O/models.tmp" "$O/t.tmp"
