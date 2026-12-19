#!/bin/sh
# Check host dependencies without executing the application or installing packages.
set -eu
PATH=/usr/sbin:/usr/bin:/sbin:/bin
export PATH
if [ "$(uname -sm)" != "Linux x86_64" ]; then
    echo 'Use Linux x64.' >&2
    exit 1
fi
cache=$(ldconfig -p)
status=0
for lib in libwebkit2gtk-4.1.so.0 libjavascriptcoregtk-4.1.so.0 libgtk-3.so.0 libglib-2.0.so.0 libsoup-3.0.so.0 libstdc++.so.6; do
    if ! printf '%s\n' "$cache" | awk -v name="$lib" '$1 == name && /x86-64/ {print; found=1} END {exit !found}'; then
        echo "Missing $lib. Use your distribution's official runtime packages (WebKitGTK 4.1, GTK 3, GLib, libsoup 3, libstdc++)." >&2
        status=1
    fi
done
exit "$status"
