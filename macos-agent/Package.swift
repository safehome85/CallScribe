// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "CallScribe",
    platforms: [
        .macOS(.v14)
    ],
    targets: [
        .executableTarget(
            name: "CallScribe",
            path: "Sources/CallScribe",
            linkerSettings: [
                // В установленном CommandLineTools нет каталогов Developer/usr/lib и
                // Developer/Library/Frameworks — без этого ld печатает два warning'а
                // о несуществующих search path при каждой линковке.
                .unsafeFlags(["-Xlinker", "-w"]),
                .linkedFramework("AppKit"),
                .linkedFramework("SwiftUI"),
                .linkedFramework("ScreenCaptureKit"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("Carbon"),
                .linkedFramework("UserNotifications"),
            ]
        )
    ]
)
