#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(grep -m1 '^__version__' "$ROOT/agymolden/__init__.py" | cut -d'"' -f2)"
ARCH="all"
OUT_DIR="$ROOT/dist"
STAGE_ONLY=0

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
        -h|--help)
            echo "Usage: $0 [--out-dir DIR] [--stage-only]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

PKG="$OUT_DIR/agymolden_${VERSION}_${ARCH}"
rm -rf "$PKG"
mkdir -p \
    "$PKG/DEBIAN" \
    "$PKG/usr/bin" \
    "$PKG/usr/lib/agymolden/assets" \
    "$PKG/usr/share/applications" \
    "$PKG/usr/share/metainfo" \
    "$PKG/usr/share/icons/hicolor/256x256/apps"

cp -a "$ROOT/agymolden" "$PKG/usr/lib/agymolden/"
find "$PKG/usr/lib/agymolden/agymolden" -name '__pycache__' -type d -prune -exec rm -rf {} +
find "$PKG/usr/lib/agymolden/agymolden" -name '*.pyc' -delete
cp -f "$ROOT/run.py" "$ROOT/requirements.txt" "$ROOT/pyproject.toml" "$ROOT/README.md" "$PKG/usr/lib/agymolden/"
cp -f "$ROOT/assets/icon-256.png" "$PKG/usr/lib/agymolden/assets/icon-256.png"

cat > "$PKG/usr/bin/agymolden" <<'EOF'
#!/usr/bin/env bash
set -e
APP_DIR="/usr/lib/agymolden"
export PYTHONPATH="${APP_DIR}${PYTHONPATH:+:$PYTHONPATH}"
if [ -x "$APP_DIR/.venv/bin/python" ]; then
    exec "$APP_DIR/.venv/bin/python" -m agymolden "$@"
fi
if command -v python3 >/dev/null 2>&1; then
    exec python3 -m agymolden "$@"
fi
exec /usr/bin/python3 -m agymolden "$@"
EOF
chmod 0755 "$PKG/usr/bin/agymolden"

cp -f "$ROOT/assets/icon-256.png" "$PKG/usr/share/icons/hicolor/256x256/apps/org.agymolden.AgyMolden.png"
cp -f "$ROOT/assets/icon-256.png" "$PKG/usr/share/icons/hicolor/256x256/apps/agymolden.png"
cp -f "$ROOT/packaging/desktop/org.agymolden.AgyMolden.desktop" "$PKG/usr/share/applications/org.agymolden.AgyMolden.desktop"
cp -f "$ROOT/packaging/desktop/org.agymolden.AgyMolden.metainfo.xml" "$PKG/usr/share/metainfo/org.agymolden.AgyMolden.metainfo.xml"

cat > "$PKG/DEBIAN/control" <<EOF
Package: agymolden
Version: $VERSION
Section: science
Priority: optional
Architecture: $ARCH
Depends: python3 (>= 3.10), python3-pyqt6, python3-opengl, python3-numpy, python3-scipy, python3-matplotlib, libgl1, libxkbcommon-x11-0
Recommends: python3-skimage, libxcb-cursor0
Suggests: xtb, orca
Maintainer: Prof. Andres Reyes <maintainers@agyapps.org>
Description: Molden-inspired 3D Z-Matrix molecular builder and quantum chemistry suite
 AgyMolden is a cross-platform PyQt6 / OpenGL 3.3+ quantum chemistry workbench
 featuring billboard impostor-sphere & SSAO rendering for 10,000+ atoms,
 SEQCROW-style steric/catalysis descriptors (%V_bur, Sterimol, Tolman Cone Angle),
 multi-engine log parsing (ORCA, Gaussian, Q-Chem, NWChem, QE, VASP, ADF/AMS),
 NMR spectrum plotting, live 3D symmetry element overlays, and QC Doctor diagnostics.
EOF

cat > "$PKG/DEBIAN/postinst" <<'EOF'
#!/usr/bin/env bash
set -e
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database /usr/share/applications >/dev/null 2>&1 || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t /usr/share/icons/hicolor >/dev/null 2>&1 || true
EOF
chmod 0755 "$PKG/DEBIAN/postinst"

if [ "$STAGE_ONLY" -eq 1 ]; then
    echo "Staged .deb package tree at: $PKG"
    exit 0
fi

if ! command -v dpkg-deb >/dev/null 2>&1; then
    echo "Error: dpkg-deb is not installed. Staged directory kept at $PKG" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
DEB_PATH="$OUT_DIR/agymolden_${VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group --build "$PKG" "$DEB_PATH"
echo "Built: $DEB_PATH"
