#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(grep -m1 '^__version__' "$ROOT/agymolden/__init__.py" | cut -d'"' -f2)"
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

RPMTOP="$OUT_DIR/rpmbuild"
rm -rf "$RPMTOP"
mkdir -p "$RPMTOP"/{BUILD,RPMS,SOURCES,SPECS,SRPMS}

SRC_STAGE="$RPMTOP/agymolden-${VERSION}"
mkdir -p "$SRC_STAGE/assets" "$SRC_STAGE/packaging/desktop"
cp -a "$ROOT/agymolden" "$SRC_STAGE/"
find "$SRC_STAGE/agymolden" -name '__pycache__' -type d -prune -exec rm -rf {} +
find "$SRC_STAGE/agymolden" -name '*.pyc' -delete
cp -f "$ROOT/run.py" "$ROOT/requirements.txt" "$ROOT/pyproject.toml" "$ROOT/README.md" "$SRC_STAGE/"
cp -f "$ROOT/assets/icon-256.png" "$SRC_STAGE/assets/"
cp -f "$ROOT/packaging/desktop/org.agymolden.AgyMolden.desktop" "$ROOT/packaging/desktop/org.agymolden.AgyMolden.metainfo.xml" "$SRC_STAGE/packaging/desktop/"

tar -C "$RPMTOP" -czf "$RPMTOP/SOURCES/agymolden-${VERSION}.tar.gz" "agymolden-${VERSION}"
rm -rf "$SRC_STAGE"
sed "s/^Version:.*/Version:        $VERSION/" "$ROOT/packaging/agymolden.spec" > "$RPMTOP/SPECS/agymolden.spec"

if [ "$STAGE_ONLY" -eq 1 ]; then
    echo "Staged RPM build tree at: $RPMTOP"
    exit 0
fi

if ! command -v rpmbuild >/dev/null 2>&1; then
    echo "Error: rpmbuild is not installed (install 'rpm' / 'rpm-build'). Staged tree kept at $RPMTOP" >&2
    exit 1
fi

rpmbuild --define "_topdir $RPMTOP" -bb "$RPMTOP/SPECS/agymolden.spec"
find "$RPMTOP/RPMS" -name '*.rpm' -exec cp -f {} "$OUT_DIR/" \;
echo "Built RPM in $OUT_DIR"
