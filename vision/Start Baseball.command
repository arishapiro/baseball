#!/usr/bin/env bash
# Start Baseball on a Mac: double-click this (Terminal opens and runs start-baseball.sh; once the app's window
# is up, it closes this one). The first time, macOS may say it's from an unidentified developer: right-click
# it, choose Open, then Open again.
cd "$(dirname "$0")" && bash start-baseball.sh "$@" || { echo; echo "Press Return to close."; read -r; }
