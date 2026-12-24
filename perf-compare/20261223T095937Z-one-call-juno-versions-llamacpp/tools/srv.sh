#!/usr/bin/env bash
# srv.sh <engine> <port>: starts one server in the foreground; run.sh calls it.
# MODEL         GGUF file
# JUNO_BUILDS   directory with one built Juno checkout per version: 0.1.1/ 0.1.2/ 0.1.3/
# LLAMA_SERVER  llama-server binary
# PID_FILE      where the process id goes
echo $$ > "$PID_FILE"
case $1 in
  llamacpp) exec "$LLAMA_SERVER" -m "$MODEL" --host 127.0.0.1 --port "$2" -t 16 -tb 16 -c 2048 -np 1 -ctk f16 -ctv f16 ;;
  # stdin is held open: the REPL would otherwise end and take the API server with it
  *) cd "$JUNO_BUILDS/$1"; sleep 600 | ./juno local --model-path "$MODEL" --cpu --nodes 1 --heap 4g --api-port "$2" ;;
esac
