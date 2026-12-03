#!/usr/bin/env bash
# Build a macOS .dmg for HARF-Drawing.
#
# Usage:
#   packaging/macos/build_dmg.sh [VERSION] [OUT_DIR]
#
# VERSION defaults to $VERSION, then the `version` field of
# pyproject.toml.  OUT_DIR defaults to `dist/`.  Requires
# dist/HARF-Drawing.app (PyInstaller BUNDLE output) to exist.
#
# Output: ${OUT_DIR}/HARF-Drawing-${VERSION}-macos-${ARCH}.dmg

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
APP="${ROOT}/dist/HARF-Drawing.app"

VERSION="${1:-${VERSION:-}}"
if [[ -z "${VERSION}" ]]; then
  VERSION="$(sed -nE 's/^version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' \
    "${ROOT}/pyproject.toml" | head -n 1)"
fi
if [[ -z "${VERSION}" ]]; then
  echo "error: could not determine VERSION" >&2
  exit 1
fi

OUT_DIR="${2:-${ROOT}/dist}"
ARCH="$(uname -m)"
DMG_NAME="HARF-Drawing-${VERSION}-macos-${ARCH}.dmg"

if [[ ! -d "${APP}" ]]; then
  echo "error: ${APP} not found — run pyinstaller first" >&2
  exit 1
fi

# Ad-hoc codesign (no Apple Developer account required): gives the bundle
# a stable local signature so it launches on Apple-silicon macOS.
codesign --force --deep --sign - "${APP}"

STAGING="$(mktemp -d)"
trap 'rm -rf "${STAGING}"' EXIT

# Stage the app plus the conventional /Applications drop-target symlink.
mkdir -p "${STAGING}"
cp -R "${APP}" "${STAGING}/"
ln -s /Applications "${STAGING}/Applications"

mkdir -p "${OUT_DIR}"
hdiutil create \
  -volname "HARF-Drawing" \
  -srcfolder "${STAGING}" \
  -ov \
  -format UDZO \
  "${OUT_DIR}/${DMG_NAME}"

echo "${OUT_DIR}/${DMG_NAME}"
