#!/usr/bin/env bash
# Create application-menu and Desktop launchers for this copy of AgyMolden (Linux).
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${XDG_DATA_HOME:-$HOME/.local/share}/applications/agymolden.desktop"
mkdir -p "$(dirname "$OUT")"

ICON_VAL="applications-science"
if [ -f "$DIR/assets/icon-256.png" ]; then
    ICON_VAL="$DIR/assets/icon-256.png"
elif [ -f "$DIR/agymolden/icons/app_icon.png" ]; then
    ICON_VAL="$DIR/agymolden/icons/app_icon.png"
elif [ -f "$DIR/agymolden/icons/app.png" ]; then
    ICON_VAL="$DIR/agymolden/icons/app.png"
fi

cat > "$OUT" <<DESK
[Desktop Entry]
Version=1.0
Type=Application
Name=AgyMolden Z-Matrix Builder
Comment=Molden-inspired 3D Molecular Z-Matrix Editor
Exec="$DIR/run.py" %f
Path=$DIR
Icon=$ICON_VAL
Terminal=false
Categories=Science;Chemistry;Education;
StartupNotify=true
DESK
chmod +x "$DIR/run.py" "$OUT"
echo "Created $OUT"

DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
if [ -d "$DESKTOP_DIR" ]; then
    DESK_OUT="$DESKTOP_DIR/AgyMolden.desktop"
    cp "$OUT" "$DESK_OUT"
    chmod +x "$DESK_OUT"
    if command -v gio >/dev/null 2>&1; then
        gio set "$DESK_OUT" metadata::trusted true >/dev/null 2>&1 || true
    fi
    echo "Created $DESK_OUT"
fi
