// swift-tools-version: 5.9

import PackageDescription

let package = Package(
    name: "RouteLabPrototype",
    platforms: [.macOS(.v13)],
    products: [
        .executable(name: "RouteLabPrototype", targets: ["RouteLabPrototype"])
    ],
    targets: [
        .executableTarget(name: "RouteLabPrototype")
    ]
)
