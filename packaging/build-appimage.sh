#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(grep -m1 '^__version__' "$ROOT/agymolden/__init__.py" | cut -d'"' -f2)"
ARCH="$(uname -m)"
OUT_DIR="$ROOT/dist"
STAGE_ONLY=0
BUNDLE_RUNTIME=1

while [ $# -gt 0 ]; do
    case "$1" in
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --stage-only)
            STAGE_ONLY=1
            shift
            ;;
        --no-runtime)
            BUNDLE_RUNTIME=0
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--out-dir DIR] [--stage-only] [--no-runtime]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

APPDIR="$OUT_DIR/AgyMolden.AppDir"
rm -rf "$APPDIR"
mkdir -p \
    "$APPDIR/usr/bin" \
    "$APPDIR/usr/lib/agymolden/assets" \
    "$APPDIR/usr/share/applications" \
    "$APPDIR/usr/share/metainfo" \
    "$APPDIR/usr/share/icons/hicolor/256x256/apps"

cp -a "$ROOT/agymolden" "$APPDIR/usr/lib/agymolden/"
find "$APPDIR/usr/lib/agymolden/agymolden" -name '__pycache__' -type d -prune -exec rm -rf {} +
find "$APPDIR/usr/lib/agymolden/agymolden" -name '*.pyc' -delete
cp -f "$ROOT/run.py" "$ROOT/requirements.txt" "$ROOT/pyproject.toml" "$ROOT/README.md" "$APPDIR/usr/lib/agymolden/"
cp -f "$ROOT/assets/icon-256.png" "$APPDIR/usr/lib/agymolden/assets/icon-256.png"

if [ "$BUNDLE_RUNTIME" -eq 1 ] && [ "$STAGE_ONLY" -eq 0 ] && command -v uv >/dev/null 2>&1; then
    echo "==> Provisioning standalone uv Python 3.11 runtime inside AppDir..."
    uv python install 3.11 >/dev/null 2>&1 || true
    uv venv --python 3.11 --relocatable "$APPDIR/usr/runtime"
    uv pip install --python "$APPDIR/usr/runtime/bin/python" -r "$ROOT/requirements.txt"
fi

cat > "$APPDIR/AppRun" <<'EOF'
#!/usr/bin/env bash
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${HERE}/usr/lib/agymolden"
export PYTHONPATH="${APP_DIR}${PYTHONPATH:+:$PYTHONPATH}"
export XDG_DATA_DIRS="${HERE}/usr/share${XDG_DATA_DIRS:+:$XDG_DATA_DIRS}"
export QT_PLUGIN_PATH="${HERE}/usr/runtime/lib/python3.11/site-packages/PyQt6/Qt6/plugins${QT_PLUGIN_PATH:+:$QT_PLUGIN_PATH}"

# Engage Mesa llvmpipe fallback when hardware OpenGL is unavailable
if [ -z "${LIBGL_ALWAYS_SOFTWARE:-}" ] && command -v glxinfo >/dev/null 2>&1; then
    if ! glxinfo >/dev/null 2>&1; then
        export LIBGL_ALWAYS_SOFTWARE=1
    fi
fi

if [ -x "$HERE/usr/runtime/bin/python" ]; then
    exec "$HERE/usr/runtime/bin/python" -m agymolden "$@"
fi
if [ -x /usr/bin/python3 ] && /usr/bin/python3 -c "import PyQt6, OpenGL, numpy" 2>/dev/null; then
    exec /usr/bin/python3 -m agymolden "$@"
fi
exec python3 -m agymolden "$@"
EOF
chmod 0755 "$APPDIR/AppRun"

ln -sf ../../AppRun "$APPDIR/usr/bin/agymolden"
cp -f "$ROOT/assets/icon-256.png" "$APPDIR/org.agymolden.AgyMolden.png"
cp -f "$ROOT/assets/icon-256.png" "$APPDIR/.DirIcon"
cp -f "$ROOT/assets/icon-256.png" "$APPDIR/usr/share/icons/hicolor/256x256/apps/org.agymolden.AgyMolden.png"
cp -f "$ROOT/packaging/desktop/org.agymolden.AgyMolden.desktop" "$APPDIR/org.agymolden.AgyMolden.desktop"
cp -f "$ROOT/packaging/desktop/org.agymolden.AgyMolden.desktop" "$APPDIR/usr/share/applications/org.agymolden.AgyMolden.desktop"
cp -f "$ROOT/packaging/desktop/org.agymolden.AgyMolden.metainfo.xml" "$APPDIR/usr/share/metainfo/org.agymolden.AgyMolden.metainfo.xml"

if [ "$STAGE_ONLY" -eq 1 ]; then
    echo "Staged AppDir at: $APPDIR"
    exit 0
fi

TOOL="${APPIMAGETOOL:-$(command -v appimagetool || true)}"
if [ -z "$TOOL" ]; then
    echo "Error: appimagetool not found. Install appimagetool or set APPIMAGETOOL=/path/to/appimagetool." >&2
    echo "Staged AppDir kept at: $APPDIR" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
OUT_APPIMAGE="$OUT_DIR/AgyMolden-${VERSION}-${ARCH}.AppImage"
ARCH="$ARCH" "$TOOL" "$APPDIR" "$OUT_APPIMAGE"
chmod 0755 "$OUT_APPIMAGE"
echo "Built: $OUT_APPIMAGE"
