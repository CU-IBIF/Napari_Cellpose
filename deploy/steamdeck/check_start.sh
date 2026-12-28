#!/usr/bin/env bash
# Test (CI): the installed app opens its window and keeps running. Needs a display and xdotool.
set -euo pipefail
app="${XDG_DATA_HOME:-$HOME/.local/share}/ibif-napari-deck"
"$app/ibif-deck.sh" start-x11 "$@" &
for _ in $(seq 60); do
    sleep 2
    if xdotool search --name "IBIF napari" >/dev/null 2>&1; then
        sleep 15   # still there after the panel and the model have loaded
        xdotool search --name "IBIF napari" >/dev/null
        pkill -f "^$app/env/bin/python" || true
        wait || true
        if grep -n "Traceback" "$app/ibif-napari.log"; then cat "$app/ibif-napari.log"; exit 1; fi
        echo "The window opened."
        exit 0
    fi
done
cat "$app/ibif-napari.log"
echo "No window after 2 minutes." >&2
exit 1
