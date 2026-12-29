# Installation (Fedora / Linux)

## Build & Install (Non-Root User Space)

Requires `gcc`, `cmake`, `make`, and `pcre2-devel` (`sudo dnf install gcc cmake make pcre2-devel`).

```bash
./scripts/install.sh
```

This builds `helix` and `helix-server` in Release mode (`-j2` default for 8 GB laptops), installs them into `~/.local/bin`, initializes `~/.helix/`, and writes an optional user-level systemd unit (`~/.config/systemd/user/helixd.service`). It never runs as root or modifies system directories.

## Manual CMake Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
```

## Uninstall

```bash
./scripts/uninstall.sh          # keeps ~/.helix models
./scripts/uninstall.sh --purge  # removes ~/.helix too
```

## Note on Remote Installer URLs

No remote `curl ... | sh` installer URL is published until an official signed release artifact exists. Always inspect and run scripts from a verified checkout.
