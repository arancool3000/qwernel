#!/bin/zsh
# builds ~/Rivet/pet/RivetPet.app (AppKit + WebKit, swiftc only)
set -e
cd ~/Rivet/pet
mkdir -p RivetPet.app/Contents/MacOS
cat > RivetPet.app/Contents/Info.plist <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.rivet.pet</string>
<key>CFBundleName</key><string>RivetPet</string>
<key>CFBundleExecutable</key><string>RivetPet</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>LSUIElement</key><true/>
<key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
</dict></plist>
PL
swiftc -O RivetPet.swift -o RivetPet.app/Contents/MacOS/RivetPet -framework Cocoa -framework WebKit
codesign -s - --force RivetPet.app >/dev/null 2>&1 || true
echo built
