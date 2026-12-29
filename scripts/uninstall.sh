#!/usr/bin/env sh
# Uninstaller for user-space Helix Runtime installation.
# Preserves ~/.helix/models unless --purge is explicitly passed.
set -eu

PREFIX="${HELIX_PREFIX:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
HELIX_HOME="${HELIX_HOME:-$HOME/.helix}"
UNIT_FILE="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/helixd.service"

if command -v systemctl >/dev/null 2>&1 && [ -f "$UNIT_FILE" ]; then
    systemctl --user disable --now helixd.service >/dev/null 2>&1 || true
fi

if [ -x "$BIN_DIR/helix" ]; then
    "$BIN_DIR/helix" daemon stop >/dev/null 2>&1 || true
fi

rm -f "$BIN_DIR/helix" "$BIN_DIR/helix-server" "$UNIT_FILE"
echo "Removed helix and helix-server from $BIN_DIR"

if [ "${1:-}" = "--purge" ]; then
    rm -rf "$HELIX_HOME"
    echo "Purged $HELIX_HOME"
else
    echo "Kept model storage at $HELIX_HOME (pass --purge to remove)"
fi
