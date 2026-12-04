#!/bin/bash
# health.sh [wait_secs]: after waiting, report whether the game has a window and whether its main thread is moving
sleep ${1:-0}
P=$(pgrep -f '[c]sgo_osx64' | head -1); [ -z "$P" ] && { echo NO_GAME; exit 1; }
S="${TMPDIR:-/tmp}/cs2a_health.txt"
sample $P 1 -file "$S" >/dev/null 2>&1
echo "pid=$P etime=$(ps -o etime= -p $P) cpu=$(ps -o %cpu= -p $P)"
echo "windows=$(osascript -e "tell application \"System Events\" to tell (first process whose unix id is $P) to get count of windows" 2>&1)"
echo "main_thread_lines=$(awk '/com.apple.main-thread/{f=1;next} f&&/^ +[0-9]+ Thread_/{exit} f' "$S" | wc -l | tr -d ' ')"
tail -2 "$(cd "$(dirname "$0")" && pwd)/game.log" | cut -c1-150
