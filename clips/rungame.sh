#!/bin/bash
# netcon (-netconport) freezes this Mac build on connect, so commands go through cfg/cs2a_poll.cfg (see g.py)
cd "$HOME/Library/Application Support/Steam/steamapps/common/Counter-Strike Global Offensive" && exec ./csgo.sh -steam -novid -windowed -w 1280 -h 720 -condebug +fps_max 60 +exec cs2a_start +map de_dust2
