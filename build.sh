#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-auto}"

if [[ "$TARGET" == "auto" ]]; then
    ARCH="$(uname -m)"
    if [[ "$ARCH" == "aarch64" ]]; then
        TARGET="arm"
    else
        TARGET="x86"
    fi
fi

# Prefer MSYS2 UCRT64 toolchain on Windows if installed at E:/msys64 or C:/msys64
for msys_bin in "/e/msys64/ucrt64/bin" "/c/msys64/ucrt64/bin"; do
    if [[ -d "$msys_bin" ]]; then
        export PATH="$msys_bin:$PATH"
        break
    fi
done

case "$TARGET" in
    x86)
        BUILD_DIR="$ROOT_DIR/cpp/x86_64/build"
        GEN="Ninja"
        if ! command -v ninja >/dev/null 2>&1; then
            GEN="MinGW Makefiles"
        fi
        cmake -S "$ROOT_DIR/cpp/x86_64" -B "$BUILD_DIR" -G "$GEN" -DCMAKE_BUILD_TYPE=Release
        cmake --build "$BUILD_DIR" -j
        echo "[BUILD] x86 build complete: $BUILD_DIR/image_stitcher"
        ;;
    arm)
        echo "[BUILD] ARM build (RK3588) will be configured in P10."
        exit 1
        ;;
    clean)
        rm -rf "$ROOT_DIR/cpp/x86_64/build" "$ROOT_DIR/cpp/arm/build"
        echo "[BUILD] Cleaned build directories."
        ;;
    *)
        echo "Usage: ./build.sh [x86|arm|clean]"
        exit 1
        ;;
esac
