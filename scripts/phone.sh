#!/data/data/com.termux/files/usr/bin/bash
# OTA on the phone (Termux), in short commands. Set up once, in one line:
#   echo "alias ota='bash ~/OTA/scripts/phone.sh'" >> ~/.bashrc; source ~/.bashrc
# Then:
#   ota pull               get the latest code (Wi-Fi on)
#   ota stop               stop Ollama, llama-server and the app; prints what is still running
#   ota start [MODE]       stop everything, start Ollama, then the app
#   ota app [MODE]         start only the app again, keeping Ollama and the loaded model (between runs;
#                          it says to use 'ota start' when Ollama isn't running)
# MODE is both (default, as shipped since 12 Nov: LangGraph with the MCP tool server), loop (the loop with
# direct tools, as the evaluation runs used), langgraph (LangGraph, direct tools) or mcp (the loop, MCP tools).
# The settings are the ones in src/ota/app/README.md, T4 section, and docs/WIFI_OFF_TEST.md.

REPO=~/OTA
MODEL=ota-qwen35-q8

settings() {
  export PYTHONPATH=$REPO/src OTA_EMBEDDER=plain HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 OTA_VARIANT=e1-sft-qwen35-2b-q8
  export LD_PRELOAD="$PREFIX/lib/libpython3.14.so${LD_PRELOAD:+:$LD_PRELOAD}"
}

stop() {
  # A leftover ollama serve or llama-server keeps the port and the new one quietly fails (DEBUG_LOG, 6 Nov).
  pkill -f llama-server; pkill ollama; pkill -f streamlit; sleep 3
  left=$(ps -ef | grep -E "ollama|llama|streamlit" | grep -v grep)
  if [ -n "$left" ]; then
    echo "Still running (run 'ota stop' again):"; echo "$left"; return 1
  fi
  echo "Stopped: nothing left running."
}

start_ollama() {
  [ -f ~/ollama.log ] && mv ~/ollama.log ~/ollama.prev.log  # keep the last log; '>' would wipe it
  OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 nohup ollama serve > ~/ollama.log 2>&1 &
  for _ in $(seq 20); do
    sleep 1
    if grep -qi "address already in use" ~/ollama.log; then
      echo "Ollama: the port is taken. Run 'ota stop', then 'ota start' again."; return 1
    fi
    grep -qi "listening" ~/ollama.log && break
  done
  if ! grep -qi "listening" ~/ollama.log; then
    echo "Ollama didn't start in 20 s; see ~/ollama.log"; return 1
  fi
  echo "Ollama: listening."
  if ! ollama list | grep -q "$MODEL"; then
    echo "Ollama has no $MODEL. In the folder with its GGUF: ollama create $MODEL -f Modelfile.qwen35.q8_0.phone"
    return 1
  fi
  echo "Ollama: $MODEL is there."
}

ollama_running() {
  # 'ollama list' asks the server, so it fails when no 'ollama serve' is running.
  if ! ollama list > /dev/null 2>&1; then
    echo "Ollama isn't running. Use 'ota start' instead: it starts Ollama, then the app."; return 1
  fi
}

check_mode() {
  case ${1:-both} in
    both|loop|langgraph|mcp) ;;
    *) echo "MODE must be both, loop, langgraph or mcp, not '$1'"; return 1 ;;
  esac
}

app() {
  mode=${1:-both}
  check_mode "$mode" || return 1
  case $mode in  # both settings every time, so an earlier run's can't carry over
    both) export OTA_ENGINE=langgraph OTA_TOOLS=mcp ;;
    loop) export OTA_ENGINE=loop OTA_TOOLS=direct ;;
    langgraph) export OTA_ENGINE=langgraph OTA_TOOLS=direct ;;
    mcp) export OTA_ENGINE=loop OTA_TOOLS=mcp ;;
  esac
  pkill -f streamlit; sleep 1
  settings
  echo "App: mode $mode. When the URL shows, open http://localhost:8501 in Chrome and send 'hi' first."
  cd "$REPO" && streamlit run src/ota/app/ui.py --server.headless true
}

case $1 in
  pull) cd "$REPO" && git pull && git log -1 --oneline ;;
  stop) stop ;;
  start) check_mode "$2" && stop && start_ollama && app "$2" ;;
  app) check_mode "$2" && ollama_running && app "$2" ;;
  *) sed -n 2,12p "$0" | sed 's/^# \{0,1\}//' ;;
esac
