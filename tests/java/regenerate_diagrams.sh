#!/usr/bin/env bash
#
# Regenerates tests/data/java_diagrams.json -- the P-T tracks and T-X sections
# the Java BinaryApplet draws for its predefined examples -- from the applet.
#
#   ./tests/java/regenerate_diagrams.sh
#
# Same requirements as regenerate.sh: a JDK on PATH and the applet checkout at
# ~/asimow/BinaryApplet (or BINARY_APPLET). The applet is never modified.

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

javac -nowarn -d "$classes" "$applet"/src/*.java
javac -nowarn -cp "$classes" -d "$classes" "$here/DumpDiagrams.java"

mkdir -p "$repo/tests/data"
java -cp "$classes" DumpDiagrams > "$repo/tests/data/java_diagrams.json"

echo "wrote $repo/tests/data/java_diagrams.json"
