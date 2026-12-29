#!/usr/bin/env sh
# Non-root user-space installer for Helix Runtime (Fedora / Linux).
# Builds from the local repository checkout; never invokes sudo by default.
set -eu

PREFIX="${HELIX_PREFIX:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
BUILD_DIR="${HELIX_BUILD_DIR:-./build}"
HELIX_HOME="${HELIX_HOME:-$HOME/.helix}"
JOBS="${HELIX_BUILD_JOBS:-2}"

echo "Installing Helix Runtime (non-root user-space) to $BIN_DIR"
mkdir -p "$BIN_DIR" "$HELIX_HOME/models" "$HELIX_HOME/manifests" \
         "$HELIX_HOME/blobs" "$HELIX_HOME/logs" "$HELIX_HOME/cache" \
         "$HELIX_HOME/config" "$HELIX_HOME/run"

cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
      -DBDNA_BUILD_TESTS=OFF -DBDNA_BUILD_BENCHMARKS=OFF -DBDNA_BUILD_EXAMPLES=OFF
cmake --build "$BUILD_DIR" -j"$JOBS" --target helix helix-server

install -m 0755 "$BUILD_DIR/helix" "$BIN_DIR/helix"
install -m 0755 "$BUILD_DIR/helix-server" "$BIN_DIR/helix-server"

# Optional systemd user unit (never enabled automatically without user action)
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
if [ -f "deployments/systemd/helixd.service" ]; then
    mkdir -p "$UNIT_DIR"
    sed "s|%BIN_DIR%|$BIN_DIR|g" deployments/systemd/helixd.service > "$UNIT_DIR/helixd.service"
fi

echo ""
echo "Installed:"
echo "  $BIN_DIR/helix"
echo "  $BIN_DIR/helix-server"
echo "  Model store: $HELIX_HOME"
case ":${PATH:-}:" in
    *":$BIN_DIR:"*) ;;
    *)
        echo ""
        echo "Add $BIN_DIR to your PATH:"
        echo "  export PATH=\"$BIN_DIR:\$PATH\""
        ;;
esac
echo ""
echo "Quickstart:"
echo "  helix --version"
echo "  helix create qwen3:0.6b --from /path/to/Qwen3-0.6B-Q4_K_M.gguf"
echo "  helix run qwen3:0.6b"
