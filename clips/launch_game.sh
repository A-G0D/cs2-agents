#!/bin/bash
# Start the game through launchd (normal priority; a game started from my background-QoS shell is throttled).
C="$(cd "$(dirname "$0")" && pwd)"; U=$(id -u)
launchctl bootout gui/$U/com.cs2agents.game 2>/dev/null; sleep 2
: > "$C/game.log"; rm -f "$HOME/Library/Application Support/Steam/steamapps/common/Counter-Strike Global Offensive/csgo/console.log"
sed "s|__DIR__|$C|g" "$C/game.plist.in" > "$C/game.plist"
launchctl bootstrap gui/$U "$C/game.plist" || { echo BOOTSTRAP_FAILED; exit 1; }
sleep ${1:-50}; "$C/health.sh" 0 | head -3
