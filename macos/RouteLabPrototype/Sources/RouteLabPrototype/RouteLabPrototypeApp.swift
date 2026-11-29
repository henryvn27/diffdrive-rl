import SwiftUI
import AppKit
import UniformTypeIdentifiers

struct FieldObject: Identifiable, Equatable {
    enum Kind: Equatable {
        case hard
        case soft
    }

    let id: String
    let kind: Kind
    let center: CGPoint
    let size: CGSize
}

let fieldObjects: [FieldObject] = {
    var objects: [FieldObject] = []
    let goalCenters = [
        CGPoint(x: 0, y: 0),
        CGPoint(x: -48, y: -24),
        CGPoint(x: -24, y: -48),
        CGPoint(x: 24, y: -48),
        CGPoint(x: 48, y: -24),
        CGPoint(x: -48, y: 24),
        CGPoint(x: -24, y: 48),
        CGPoint(x: 24, y: 48),
        CGPoint(x: 48, y: 24),
    ]
    for (index, center) in goalCenters.enumerated() {
        objects.append(FieldObject(id: "goal_\(index)", kind: .hard, center: center, size: CGSize(width: 6, height: 6)))
    }
    for x in [-60.0, 60.0] {
        for y in [-69.0, 69.0] {
            objects.append(
                FieldObject(
                    id: "match_loader_\(Int(x))_\(Int(y))",
                    kind: .hard,
                    center: CGPoint(x: x, y: y),
                    size: CGSize(width: 7, height: 6)
                )
            )
        }
    }

    let cup = 2.5
    let stack = cup * 3.0
    let wallCupCenter = 72.0 - cup / 2.0
    for x in [-24.0, 24.0] {
        objects.append(FieldObject(id: "wall_cups_top_\(Int(x))", kind: .soft, center: CGPoint(x: x, y: wallCupCenter), size: CGSize(width: stack, height: cup)))
        objects.append(FieldObject(id: "wall_cups_bottom_\(Int(x))", kind: .soft, center: CGPoint(x: x, y: -wallCupCenter), size: CGSize(width: stack, height: cup)))
    }
    for y in [-24.0, 24.0] {
        objects.append(FieldObject(id: "wall_cups_right_\(Int(y))", kind: .soft, center: CGPoint(x: wallCupCenter, y: y), size: CGSize(width: cup, height: stack)))
        objects.append(FieldObject(id: "wall_cups_left_\(Int(y))", kind: .soft, center: CGPoint(x: -wallCupCenter, y: y), size: CGSize(width: cup, height: stack)))
    }

    let verticalPinCups = [
        CGPoint(x: -48, y: 48),
        CGPoint(x: -24, y: 24),
        CGPoint(x: 24, y: -24),
        CGPoint(x: 48, y: -48),
        CGPoint(x: 0, y: 24),
        CGPoint(x: 24, y: 0),
        CGPoint(x: 0, y: -24),
        CGPoint(x: -24, y: 0),
    ]
    for (index, center) in verticalPinCups.enumerated() {
        objects.append(FieldObject(id: "vertical_pin_cup_\(index)", kind: .soft, center: center, size: CGSize(width: cup, height: cup)))
    }

    let pinOffset = cup / 2.0 + 6.0 / 2.0
    let plusCenters = [
        CGPoint(x: 24, y: 24),
        CGPoint(x: 48, y: 48),
        CGPoint(x: -24, y: -24),
        CGPoint(x: -48, y: -48),
    ]
    for (index, center) in plusCenters.enumerated() {
        objects.append(FieldObject(id: "plus_\(index)_cup", kind: .soft, center: center, size: CGSize(width: cup, height: cup)))
        objects.append(FieldObject(id: "plus_\(index)_left_pin", kind: .soft, center: CGPoint(x: center.x - pinOffset, y: center.y), size: CGSize(width: 6, height: 2.5)))
        objects.append(FieldObject(id: "plus_\(index)_right_pin", kind: .soft, center: CGPoint(x: center.x + pinOffset, y: center.y), size: CGSize(width: 6, height: 2.5)))
        objects.append(FieldObject(id: "plus_\(index)_top_pin", kind: .soft, center: CGPoint(x: center.x, y: center.y + pinOffset), size: CGSize(width: 2.5, height: 6)))
        objects.append(FieldObject(id: "plus_\(index)_bottom_pin", kind: .soft, center: CGPoint(x: center.x, y: center.y - pinOffset), size: CGSize(width: 2.5, height: 6)))
    }

    return objects
}()

enum FieldKind: String, CaseIterable, Identifiable {
    case skills = "Skills"
    case match = "Match"

    var id: String { rawValue }
    var tint: Color { self == .skills ? .blue : .red }
}

struct Waypoint: Identifiable, Equatable {
    let id = UUID()
    var name: String
    var x: Double
    var y: Double
    var headingDeg: Double
}

struct TimelineAction: Identifiable, Equatable {
    let id = UUID()
    var name: String
    var waypointIndex: Int
    var offsetSeconds: Double
    var code: String
}

enum CanvasDragMode: Equatable {
    case move(Waypoint.ID)
    case heading(Waypoint.ID)
}

@main
struct RouteLabPrototypeApp: App {
    var body: some Scene {
        WindowGroup {
            RoutePlannerView()
                .frame(minWidth: 1120, minHeight: 760)
        }
    }
}

struct RoutePlannerView: View {
    @State private var fieldKind: FieldKind = .skills
    @State private var rotatedField = false
    @State private var waypoints: [Waypoint] = [
        Waypoint(name: "Start", x: -54, y: -54, headingDeg: 0),
        Waypoint(name: "Goal 1", x: 0, y: 0, headingDeg: 90),
    ]
    @State private var selectedWaypointID: Waypoint.ID?
    @State private var actions: [TimelineAction] = [
        TimelineAction(name: "Intake On", waypointIndex: 0, offsetSeconds: 0.0, code: "intakeState = true;")
    ]
    @State private var exportText = ""
    @State private var evalReport: EvalReport?

    var selectedIndex: Int? {
        guard let selectedWaypointID else { return nil }
        return waypoints.firstIndex { $0.id == selectedWaypointID }
    }

    var body: some View {
        NavigationSplitView {
            List(selection: $selectedWaypointID) {
                Section("Waypoints") {
                    ForEach(waypoints) { waypoint in
                        VStack(alignment: .leading, spacing: 4) {
                            Text(waypoint.name)
                                .font(.headline)
                            Text("x \(waypoint.x, specifier: "%.1f")  y \(waypoint.y, specifier: "%.1f")  h \(waypoint.headingDeg, specifier: "%.0f") deg")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        .tag(waypoint.id)
                    }
                    .onDelete { offsets in
                        waypoints.remove(atOffsets: offsets)
                        selectedWaypointID = waypoints.first?.id
                    }
                }
            }
            .safeAreaInset(edge: .bottom) {
                VStack(spacing: 10) {
                    Picker("Field", selection: $fieldKind) {
                        ForEach(FieldKind.allCases) { field in
                            Text(field.rawValue).tag(field)
                        }
                    }
                    .pickerStyle(.segmented)

                    Toggle("Rotate field", isOn: $rotatedField)

                    Button("Add Center Waypoint") {
                        addWaypoint(at: CGPoint(x: 0, y: 0))
                    }
                }
                .padding()
            }
            .navigationTitle("Route")
        } detail: {
            HSplitView {
                VStack(spacing: 0) {
                    toolbar
                    FieldCanvas(
                        fieldKind: fieldKind,
                        rotatedField: rotatedField,
                        waypoints: waypoints,
                        rolloutSamples: evalReport?.rolloutSamples ?? [],
                        selectedID: selectedWaypointID,
                        onAdd: addWaypoint,
                        onSelect: { selectedWaypointID = $0 },
                        onMove: moveWaypoint,
                        onHeading: setWaypointHeading
                    )
                    .padding(16)
                    .background(Color(nsColor: .windowBackgroundColor))
                }
                .frame(minWidth: 620)

                inspector
                    .frame(minWidth: 360, idealWidth: 420)
            }
        }
        .onAppear {
            selectedWaypointID = waypoints.first?.id
            exportText = makeExport()
        }
        .onChange(of: waypoints) { _ in exportText = makeExport() }
        .onChange(of: actions) { _ in exportText = makeExport() }
    }

    var toolbar: some View {
        HStack {
            Text(fieldKind.rawValue)
                .font(.title2.bold())
                .foregroundStyle(fieldKind.tint)
            Spacer()
            Text("+X right   +Y up")
                .foregroundStyle(.secondary)
            Button("Open JSON") {
                openExportFromFile()
            }
            Button("Open Eval") {
                openEvalReport()
            }
            Button("Export Preview") {
                exportText = makeExport()
            }
            Button("Save JSON") {
                saveExportToFile()
            }
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 12)
        .background(.bar)
    }

    var inspector: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                waypointEditor
                Divider()
                timelineEditor
                Divider()
                evalReportView
                Divider()
                Text("Export")
                    .font(.headline)
                TextEditor(text: $exportText)
                    .font(.system(.caption, design: .monospaced))
                    .frame(minHeight: 260)
                    .border(Color.gray.opacity(0.25))
            }
            .padding(18)
        }
    }

    @ViewBuilder
    var evalReportView: some View {
        Text("Evaluation")
            .font(.headline)
        if let evalReport {
            VStack(alignment: .leading, spacing: 8) {
                MetricRow(label: "Checkpoint", value: evalReport.checkpoint)
                MetricRow(label: "Success", value: percent(evalReport.successRate))
                MetricRow(label: "Heading", value: percent(evalReport.targetHeadingSuccessRate))
                MetricRow(label: "Segments", value: whole(evalReport.segmentsReached))
                MetricRow(label: "Hard hits", value: whole(evalReport.hardBlockerHits))
                MetricRow(label: "Soft penalty", value: decimal(evalReport.pinPenaltyTotal))
                MetricRow(label: "Seconds/segment", value: decimal(evalReport.avgSecondsPerSegment))
                MetricRow(label: "Path efficiency", value: decimal(evalReport.avgPathEfficiency))
                MetricRow(label: "Trace samples", value: whole(evalReport.rolloutSamples?.count))
            }
            .padding(10)
            .background(Color(nsColor: .controlBackgroundColor))
            .clipShape(RoundedRectangle(cornerRadius: 8))
        } else {
            Text("Open an eval JSON report to compare route performance.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    @ViewBuilder
    var waypointEditor: some View {
        if let index = selectedIndex {
            Text("Waypoint")
                .font(.headline)
            TextField("Name", text: $waypoints[index].name)
            HStack {
                NumberField("X", value: $waypoints[index].x)
                NumberField("Y", value: $waypoints[index].y)
            }
            VStack(alignment: .leading) {
                HStack {
                    Text("Heading")
                    Spacer()
                    Text("\(waypoints[index].headingDeg, specifier: "%.0f") deg")
                        .foregroundStyle(.secondary)
                }
                Slider(value: $waypoints[index].headingDeg, in: -180...180, step: 1)
            }
            HStack {
                Button("Move Up") {
                    moveSelectedWaypoint(by: -1)
                }
                .disabled(index == 0)
                Button("Move Down") {
                    moveSelectedWaypoint(by: 1)
                }
                .disabled(index >= waypoints.count - 1)
            }
        } else {
            Text("Select a waypoint")
                .foregroundStyle(.secondary)
        }
    }

    var timelineEditor: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Timeline")
                    .font(.headline)
                Spacer()
                Button("Add Action") {
                    actions.append(
                        TimelineAction(
                            name: "Action \(actions.count + 1)",
                            waypointIndex: max(0, selectedIndex ?? 0),
                            offsetSeconds: 0,
                            code: "// custom robot code"
                        )
                    )
                }
            }

            ForEach($actions) { $action in
                VStack(alignment: .leading, spacing: 8) {
                    TextField("Action name", text: $action.name)
                    HStack {
                        Picker("Waypoint", selection: $action.waypointIndex) {
                            ForEach(waypoints.indices, id: \.self) { index in
                                Text(waypoints[index].name).tag(index)
                            }
                        }
                        NumberField("Offset", value: $action.offsetSeconds)
                        Button("Up") {
                            moveAction(action.id, by: -1)
                        }
                        Button("Down") {
                            moveAction(action.id, by: 1)
                        }
                        Button("Delete") {
                            deleteAction(action.id)
                        }
                    }
                    TextEditor(text: $action.code)
                        .font(.system(.caption, design: .monospaced))
                        .frame(height: 70)
                        .border(Color.gray.opacity(0.25))
                }
                .padding(10)
                .background(Color(nsColor: .controlBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 8))
            }
        }
    }

    func addWaypoint(at point: CGPoint) {
        let waypoint = Waypoint(
            name: "Waypoint \(waypoints.count + 1)",
            x: Double(point.x),
            y: Double(point.y),
            headingDeg: waypoints.last?.headingDeg ?? 0
        )
        waypoints.append(waypoint)
        selectedWaypointID = waypoint.id
    }

    func moveWaypoint(id: Waypoint.ID, to point: CGPoint) {
        guard let index = waypoints.firstIndex(where: { $0.id == id }) else { return }
        waypoints[index].x = Double(point.x)
        waypoints[index].y = Double(point.y)
    }

    func setWaypointHeading(id: Waypoint.ID, toward point: CGPoint) {
        guard let index = waypoints.firstIndex(where: { $0.id == id }) else { return }
        let dx = Double(point.x) - waypoints[index].x
        let dy = Double(point.y) - waypoints[index].y
        guard hypot(dx, dy) > 0.01 else { return }
        waypoints[index].headingDeg = atan2(dy, dx) * 180.0 / .pi
    }

    func deleteAction(_ id: TimelineAction.ID) {
        actions.removeAll { $0.id == id }
    }

    func moveSelectedWaypoint(by delta: Int) {
        guard let index = selectedIndex else { return }
        let newIndex = index + delta
        guard waypoints.indices.contains(newIndex) else { return }
        waypoints.swapAt(index, newIndex)
        for actionIndex in actions.indices {
            if actions[actionIndex].waypointIndex == index {
                actions[actionIndex].waypointIndex = newIndex
            } else if actions[actionIndex].waypointIndex == newIndex {
                actions[actionIndex].waypointIndex = index
            }
        }
    }

    func moveAction(_ id: TimelineAction.ID, by delta: Int) {
        guard let index = actions.firstIndex(where: { $0.id == id }) else { return }
        let newIndex = index + delta
        guard actions.indices.contains(newIndex) else { return }
        actions.swapAt(index, newIndex)
    }

    func makeExport() -> String {
        let export = RouteExport(
            schema: "diffdriveRL.route.v1",
            field: fieldKind.rawValue,
            rotatedField: rotatedField,
            coordinateSystem: "+X right, +Y up, inches, field bounds -72..72",
            waypoints: waypoints.enumerated().map { index, waypoint in
                ExportWaypoint(
                    index: index,
                    name: waypoint.name,
                    x: waypoint.x,
                    y: waypoint.y,
                    headingDeg: waypoint.headingDeg
                )
            },
            actions: actions.map { action in
                ExportAction(
                    name: action.name,
                    waypointIndex: action.waypointIndex,
                    waypointName: waypoints.indices.contains(action.waypointIndex) ? waypoints[action.waypointIndex].name : "",
                    offsetSeconds: action.offsetSeconds,
                    code: action.code
                )
            },
            purePursuitLikeSamples: denseSamples().enumerated().map { sampleIndex, sample in
                ExportSample(
                    index: sampleIndex,
                    x: sample.x,
                    y: sample.y,
                    headingDeg: sample.heading,
                    velocityScale: sample.velocity,
                    timeSeconds: sample.time,
                    segmentIndex: sample.segment
                )
            }
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(export) else {
            return "{}"
        }
        return String(data: data, encoding: .utf8) ?? "{}"
    }

    func saveExportToFile() {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "route.json"
        panel.allowedContentTypes = [.json]
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try makeExport().write(to: url, atomically: true, encoding: .utf8)
            } catch {
                NSSound.beep()
            }
        }
    }

    func openExportFromFile() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let data = try Data(contentsOf: url)
            let route = try JSONDecoder().decode(RouteExport.self, from: data)
            let loadedWaypoints = route.waypoints
                .sorted { $0.index < $1.index }
                .map {
                    Waypoint(
                        name: $0.name,
                        x: clampField($0.x),
                        y: clampField($0.y),
                        headingDeg: normalizedHeading($0.headingDeg)
                    )
                }
            guard !loadedWaypoints.isEmpty else {
                NSSound.beep()
                return
            }
            waypoints = loadedWaypoints
            fieldKind = FieldKind(rawValue: route.field) ?? fieldKind
            rotatedField = route.rotatedField
            actions = route.actions.map {
                TimelineAction(
                    name: $0.name,
                    waypointIndex: min(max(0, $0.waypointIndex), max(0, loadedWaypoints.count - 1)),
                    offsetSeconds: $0.offsetSeconds,
                    code: $0.code
                )
            }
            selectedWaypointID = waypoints.first?.id
            exportText = makeExport()
        } catch {
            NSSound.beep()
        }
    }

    func openEvalReport() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let data = try Data(contentsOf: url)
            evalReport = try JSONDecoder().decode(EvalReport.self, from: data)
        } catch {
            NSSound.beep()
        }
    }

    func clampField(_ value: Double) -> Double {
        min(72.0, max(-72.0, value))
    }

    func normalizedHeading(_ value: Double) -> Double {
        var heading = value
        while heading <= -180.0 {
            heading += 360.0
        }
        while heading > 180.0 {
            heading -= 360.0
        }
        return heading
    }

    func percent(_ value: Double?) -> String {
        guard let value else { return "n/a" }
        return String(format: "%.0f%%", value * 100.0)
    }

    func decimal(_ value: Double?) -> String {
        guard let value else { return "n/a" }
        return String(format: "%.2f", value)
    }

    func whole(_ value: Int?) -> String {
        guard let value else { return "n/a" }
        return "\(value)"
    }

    func denseSamples() -> [(x: Double, y: Double, heading: Double, velocity: Double, time: Double, segment: Int)] {
        guard waypoints.count > 1 else {
            return waypoints.map { ($0.x, $0.y, $0.headingDeg, 0, 0, 0) }
        }

        var samples: [(Double, Double, Double, Double, Double, Int)] = []
        var elapsed = 0.0
        for (segmentIndex, pair) in zip(waypoints.dropLast(), waypoints.dropFirst()).enumerated() {
            let a = pair.0
            let b = pair.1
            let distance = hypot(b.x - a.x, b.y - a.y)
            let steps = max(2, Int(distance / 3.0))
            for step in 0...steps {
                let t = Double(step) / Double(steps)
                let x = a.x + (b.x - a.x) * t
                let y = a.y + (b.y - a.y) * t
                let heading = a.headingDeg + (b.headingDeg - a.headingDeg) * t
                let edgeScale = min(1.0, max(0.25, min(t, 1.0 - t) * 4.0))
                samples.append((x, y, heading, edgeScale, elapsed, segmentIndex))
                elapsed += 0.05
            }
        }
        return samples
    }
}

struct RouteExport: Codable {
    let schema: String
    let field: String
    let rotatedField: Bool
    let coordinateSystem: String
    let waypoints: [ExportWaypoint]
    let actions: [ExportAction]
    let purePursuitLikeSamples: [ExportSample]
}

struct ExportWaypoint: Codable {
    let index: Int
    let name: String
    let x: Double
    let y: Double
    let headingDeg: Double
}

struct ExportAction: Codable {
    let name: String
    let waypointIndex: Int
    let waypointName: String
    let offsetSeconds: Double
    let code: String
}

struct ExportSample: Codable {
    let index: Int
    let x: Double
    let y: Double
    let headingDeg: Double
    let velocityScale: Double
    let timeSeconds: Double
    let segmentIndex: Int
}

struct EvalReport: Codable {
    let checkpoint: String
    let successRate: Double?
    let targetHeadingSuccessRate: Double?
    let segmentsReached: Int?
    let hardBlockerHits: Int?
    let pinPenaltyTotal: Double?
    let avgSecondsPerSegment: Double?
    let avgPathEfficiency: Double?
    let rolloutSamples: [RolloutSample]?

    enum CodingKeys: String, CodingKey {
        case checkpoint
        case successRate = "success_rate"
        case targetHeadingSuccessRate = "target_heading_success_rate"
        case segmentsReached = "segments_reached"
        case hardBlockerHits = "hard_blocker_hits"
        case pinPenaltyTotal = "pin_penalty_total"
        case avgSecondsPerSegment = "avg_seconds_per_segment"
        case avgPathEfficiency = "avg_path_efficiency"
        case rolloutSamples = "rollout_samples"
    }
}

struct RolloutSample: Codable, Equatable {
    let episode: Int
    let step: Int
    let segmentIndex: Int
    let x: Double
    let y: Double
    let headingDeg: Double
    let hitHard: Bool
    let softPenalty: Double
}

struct MetricRow: View {
    let label: String
    let value: String

    var body: some View {
        HStack {
            Text(label)
                .foregroundStyle(.secondary)
            Spacer()
            Text(value)
                .font(.system(.body, design: .monospaced))
                .lineLimit(1)
        }
    }
}

struct NumberField: View {
    let label: String
    @Binding var value: Double

    init(_ label: String, value: Binding<Double>) {
        self.label = label
        self._value = value
    }

    var body: some View {
        TextField(label, value: $value, format: .number.precision(.fractionLength(2)))
            .textFieldStyle(.roundedBorder)
    }
}

struct FieldCanvas: View {
    let fieldKind: FieldKind
    let rotatedField: Bool
    let waypoints: [Waypoint]
    let rolloutSamples: [RolloutSample]
    let selectedID: Waypoint.ID?
    let onAdd: (CGPoint) -> Void
    let onSelect: (Waypoint.ID) -> Void
    let onMove: (Waypoint.ID, CGPoint) -> Void
    let onHeading: (Waypoint.ID, CGPoint) -> Void
    @State private var dragMode: CanvasDragMode?

    var body: some View {
        GeometryReader { proxy in
            let side = min(proxy.size.width, proxy.size.height)
            let origin = CGPoint(x: (proxy.size.width - side) / 2, y: (proxy.size.height - side) / 2)
            let rect = CGRect(origin: origin, size: CGSize(width: side, height: side))

            ZStack {
                Canvas { context, _ in
                    drawField(context: &context, rect: rect)
                }
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { value in
                            let fieldPoint = screenToField(value.location, rect: rect)
                            if dragMode == nil {
                                if let headingHit = hitHeadingHandle(at: fieldPoint) {
                                    dragMode = .heading(headingHit)
                                    onSelect(headingHit)
                                } else if let waypointHit = hitWaypoint(at: fieldPoint) {
                                    dragMode = .move(waypointHit)
                                    onSelect(waypointHit)
                                }
                            }
                            switch dragMode {
                            case .move(let id):
                                onMove(id, fieldPoint)
                            case .heading(let id):
                                onHeading(id, fieldPoint)
                            case nil:
                                break
                            }
                        }
                        .onEnded { value in
                            let fieldPoint = screenToField(value.location, rect: rect)
                            if dragMode == nil {
                                onAdd(fieldPoint)
                            }
                            dragMode = nil
                        }
                )
            }
        }
    }

    func drawField(context: inout GraphicsContext, rect: CGRect) {
        context.fill(Path(rect), with: .color(fieldKind.tint.opacity(0.08)))
        context.stroke(Path(rect), with: .color(fieldKind.tint), lineWidth: 3)

        for index in -3...3 {
            let offset = Double(index) * 24.0
            var vertical = Path()
            vertical.move(to: fieldToScreen(CGPoint(x: offset, y: -72), rect: rect))
            vertical.addLine(to: fieldToScreen(CGPoint(x: offset, y: 72), rect: rect))
            context.stroke(vertical, with: .color(.gray.opacity(index == 0 ? 0.55 : 0.22)), lineWidth: index == 0 ? 2 : 1)

            var horizontal = Path()
            horizontal.move(to: fieldToScreen(CGPoint(x: -72, y: offset), rect: rect))
            horizontal.addLine(to: fieldToScreen(CGPoint(x: 72, y: offset), rect: rect))
            context.stroke(horizontal, with: .color(.gray.opacity(index == 0 ? 0.55 : 0.22)), lineWidth: index == 0 ? 2 : 1)
        }

        drawStaticObjects(context: &context, rect: rect)
        drawRollout(context: &context, rect: rect)

        if waypoints.count > 1 {
            var path = Path()
            path.move(to: fieldToScreen(CGPoint(x: waypoints[0].x, y: waypoints[0].y), rect: rect))
            for waypoint in waypoints.dropFirst() {
                path.addLine(to: fieldToScreen(CGPoint(x: waypoint.x, y: waypoint.y), rect: rect))
            }
            context.stroke(path, with: .color(.green), lineWidth: 3)
        }

        for (index, waypoint) in waypoints.enumerated() {
            let point = fieldToScreen(CGPoint(x: waypoint.x, y: waypoint.y), rect: rect)
            let selected = waypoint.id == selectedID
            context.fill(Path(ellipseIn: CGRect(x: point.x - 7, y: point.y - 7, width: 14, height: 14)), with: .color(selected ? .yellow : .green))
            context.stroke(Path(ellipseIn: CGRect(x: point.x - 7, y: point.y - 7, width: 14, height: 14)), with: .color(.black), lineWidth: 1)

            let radians = waypoint.headingDeg * .pi / 180.0
            let end = fieldToScreen(
                CGPoint(x: waypoint.x + cos(radians) * 10.0, y: waypoint.y + sin(radians) * 10.0),
                rect: rect
            )
            var heading = Path()
            heading.move(to: point)
            heading.addLine(to: end)
            context.stroke(heading, with: .color(.black), lineWidth: 2)

            context.draw(Text("\(index + 1)").font(.caption.bold()).foregroundColor(.black), at: CGPoint(x: point.x, y: point.y - 18))
        }
    }

    func drawRollout(context: inout GraphicsContext, rect: CGRect) {
        guard rolloutSamples.count > 1 else { return }

        var path = Path()
        let first = rolloutSamples[0]
        path.move(to: fieldToScreen(CGPoint(x: first.x, y: first.y), rect: rect))
        for sample in rolloutSamples.dropFirst() {
            path.addLine(to: fieldToScreen(CGPoint(x: sample.x, y: sample.y), rect: rect))
        }
        context.stroke(path, with: .color(.cyan.opacity(0.85)), lineWidth: 2)

        for sample in rolloutSamples where sample.hitHard || sample.softPenalty > 0.0 {
            let point = fieldToScreen(CGPoint(x: sample.x, y: sample.y), rect: rect)
            let color = sample.hitHard ? Color.red : Color.orange
            context.fill(
                Path(ellipseIn: CGRect(x: point.x - 3, y: point.y - 3, width: 6, height: 6)),
                with: .color(color.opacity(0.9))
            )
        }
    }

    func drawStaticObjects(context: inout GraphicsContext, rect: CGRect) {
        for object in fieldObjects {
            let color = object.kind == .hard ? Color.black.opacity(0.75) : Color.orange.opacity(0.65)
            drawRect(
                context: &context,
                center: object.center,
                size: object.size,
                rect: rect,
                color: color
            )
        }
    }

    func drawRect(context: inout GraphicsContext, center: CGPoint, size: CGSize, rect: CGRect, color: Color) {
        let screen = fieldToScreen(center, rect: rect)
        let scale = rect.width / 144.0
        let drawRect = CGRect(
            x: screen.x - size.width * scale / 2.0,
            y: screen.y - size.height * scale / 2.0,
            width: size.width * scale,
            height: size.height * scale
        )
        context.fill(Path(drawRect), with: .color(color))
    }

    func hitWaypoint(at point: CGPoint) -> Waypoint.ID? {
        waypoints.first {
            hypot($0.x - Double(point.x), $0.y - Double(point.y)) < 5.0
        }?.id
    }

    func hitHeadingHandle(at point: CGPoint) -> Waypoint.ID? {
        waypoints.first {
            let radians = $0.headingDeg * .pi / 180.0
            let handleX = $0.x + cos(radians) * 10.0
            let handleY = $0.y + sin(radians) * 10.0
            return hypot(handleX - Double(point.x), handleY - Double(point.y)) < 4.0
        }?.id
    }

    func fieldToScreen(_ point: CGPoint, rect: CGRect) -> CGPoint {
        var x = Double(point.x)
        var y = Double(point.y)
        if rotatedField {
            let nextX = y
            y = -x
            x = nextX
        }
        return CGPoint(
            x: rect.midX + x / 144.0 * rect.width,
            y: rect.midY - y / 144.0 * rect.height
        )
    }

    func screenToField(_ point: CGPoint, rect: CGRect) -> CGPoint {
        var x = (point.x - rect.midX) / rect.width * 144.0
        var y = -(point.y - rect.midY) / rect.height * 144.0
        if rotatedField {
            let nextX = -y
            y = x
            x = nextX
        }
        return CGPoint(x: max(-72, min(72, x)), y: max(-72, min(72, y)))
    }
}
