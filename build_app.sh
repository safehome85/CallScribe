#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGENT_DIR="$ROOT_DIR/macos-agent"
BACKEND_DIR="$ROOT_DIR/backend"
APP_DIR="$ROOT_DIR/dist/CallScribe.app"
CONTENTS_DIR="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
RESOURCES_DIR="$CONTENTS_DIR/Resources"

echo "[1/3] Building CallScribe (release)..."
cd "$AGENT_DIR"
swift build -c release

BIN_PATH="$AGENT_DIR/.build/release/CallScribe"
if [[ ! -x "$BIN_PATH" ]]; then
  echo "ERROR: Release binary not found at $BIN_PATH" >&2
  exit 1
fi

echo "[2/3] Packaging $APP_DIR..."
rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"
cp "$BIN_PATH" "$MACOS_DIR/CallScribe"
chmod +x "$MACOS_DIR/CallScribe"
if [[ -f "$AGENT_DIR/Resources/AppIcon.icns" ]]; then
  cp "$AGENT_DIR/Resources/AppIcon.icns" "$RESOURCES_DIR/AppIcon.icns"
fi

cat > "$CONTENTS_DIR/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>ru</string>
    <key>CFBundleExecutable</key>
    <string>CallScribe</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CallScribeBackendPath</key>
    <string>${BACKEND_DIR}</string>
    <key>CFBundleIdentifier</key>
    <string>kz.callscribe.app</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>CallScribe</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.1.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>CallScribe записывает ваш микрофон для локальной транскрибации реплик «Вы» во время созвонов.</string>
    <key>NSScreenCaptureUsageDescription</key>
    <string>CallScribe захватывает системный звук созвонов (без записи видео) для транскрибации реплик «Собеседник».</string>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
</dict>
</plist>
EOF

# Sign with persistent local certificate if available (preserves TCC permissions across rebuilds),
# otherwise fall back to ad-hoc signing.
if command -v codesign >/dev/null 2>&1; then
  SIGN_ID="${CALLSCRIBE_SIGN_IDENTITY:-}"
  if [[ -z "$SIGN_ID" ]] && command -v security >/dev/null 2>&1; then
    if security find-identity -v -p codesigning | grep -q "CallScribe Local Sign"; then
      SIGN_ID="CallScribe Local Sign"
    fi
  fi
  if [[ -n "$SIGN_ID" ]]; then
    echo "Signing with certificate: $SIGN_ID"
    codesign --force --deep --sign "$SIGN_ID" "$APP_DIR"
  else
    codesign --force --deep --sign - "$APP_DIR"
  fi
fi

echo "[3/3] Done! Launch with:"
echo "  CALLSCRIBE_BACKEND_DIR=\"$BACKEND_DIR\" open \"$APP_DIR\""
