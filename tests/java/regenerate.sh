#!/usr/bin/env bash
#
# Regenerates tests/data/java_reference.json from the Java BinaryApplet.
#
# Run this whenever DumpJava.java changes, or when the applet's predefined
# examples do. It needs a JDK on PATH and a checkout of the applet; point
# BINARY_APPLET at it if it does not live at ~/asimow/BinaryApplet.
#
#   ./tests/java/regenerate.sh
#
# The applet is compiled into a temporary directory and is never modified.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
applet="${BINARY_APPLET:-$HOME/asimow/BinaryApplet}"

if [ ! -d "$applet/src" ]; then
    echo "No BinaryApplet source at $applet/src; set BINARY_APPLET." >&2
    exit 1
fi

classes="$(mktemp -d)"
trap 'rm -rf "$classes"' EXIT

# -nowarn silences the JApplet deprecation notices; the applet targets an
# Applet API that later JDKs have removed, which is why it is compiled here
# rather than through its own (dead) Ant build.
javac -nowarn -d "$classes" "$applet"/src/*.java
javac -nowarn -cp "$classes" -d "$classes" "$here/DumpJava.java"

mkdir -p "$repo/tests/data"
java -cp "$classes" DumpJava > "$repo/tests/data/java_reference.json"

echo "wrote $repo/tests/data/java_reference.json"
