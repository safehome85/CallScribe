import AppKit
import Combine
import SwiftUI

// MARK: - TranscriptEntry

struct TranscriptEntry: Identifiable, Equatable {
    var id = UUID()
    var speaker: String
    var text: String
    var isFinal: Bool
    var timestamp: Date
}

// MARK: - HUDViewModel

final class HUDViewModel: ObservableObject {
    @Published var entries: [TranscriptEntry] = []
    @Published var isRecording = false
    @Published var isPaused = false
    @Published var recordingStartDate: Date?
    @Published var accumulatedDuration: TimeInterval = 0
    @Published var answer = ""
    @Published var isAnswerBusy = false
    @Published var customQuestion = ""
    @Published var statusText = ""
    /// Нормализованный уровень громкости микрофона (0.0...1.0).
    @Published var micLevel: Double = 0.0
    /// Нормализованный уровень системного звука (0.0...1.0).
    @Published var systemLevel: Double = 0.0
    /// Показывать ли оранжевую волну собеседника (в режиме созвона).
    @Published var showSystemWave = false
    /// Свёрнутый компактный режим HUD.
    @Published var isCollapsed = false
    /// Обновляется каждую секунду из таймера HUD (для отсчёта времени записи).
    @Published var tick: Date = Date()

    func clear() {
        entries = []
        answer = ""
        customQuestion = ""
        isAnswerBusy = false
        statusText = ""
        micLevel = 0.0
        systemLevel = 0.0
        isPaused = false
        accumulatedDuration = 0
        recordingStartDate = nil
    }

    func updateMicLevel(_ raw: Double) {
        let clamped = min(max(raw, 0.0), 1.0)
        if clamped >= micLevel {
            micLevel = clamped
        } else {
            micLevel = micLevel * 0.55 + clamped * 0.45
        }
    }

    func updateSystemLevel(_ raw: Double) {
        let clamped = min(max(raw, 0.0), 1.0)
        if clamped >= systemLevel {
            systemLevel = clamped
        } else {
            systemLevel = systemLevel * 0.55 + clamped * 0.45
        }
    }

    func currentElapsed(at now: Date) -> TimeInterval {
        if isPaused {
            return accumulatedDuration
        }
        guard let start = recordingStartDate else { return accumulatedDuration }
        return accumulatedDuration + max(0, now.timeIntervalSince(start))
    }

    func append(event: TranscriptEvent) {
        let trimmed = event.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let speaker = event.displaySpeaker

        // Частичные и финальные события мержатся только в последнюю реплику,
        // если она незавершённая и от того же спикера — без дублирования строк.
        if let lastIndex = entries.indices.last,
           entries[lastIndex].speaker == speaker,
           !entries[lastIndex].isFinal {
            entries[lastIndex].text = trimmed
            entries[lastIndex].isFinal = event.isFinal
            entries[lastIndex].timestamp = Date()
        } else {
            entries.append(
                TranscriptEntry(speaker: speaker, text: trimmed, isFinal: event.isFinal, timestamp: Date())
            )
        }
        if entries.count > 200 {
            entries.removeFirst(entries.count - 200)
        }
    }
}

// MARK: - HUDActions

struct HUDActions {
    var onStartDictaphone: () -> Void = {}
    var onStartCall: () -> Void = {}
    var onMissed: () -> Void = {}
    var onSuggest: () -> Void = {}
    var onCustom: (String) -> Void = { _ in }
    var onTogglePause: () -> Void = {}
    var onStop: () -> Void = {}
    var onToggleCollapse: () -> Void = {}
}

// MARK: - HUDView

struct HUDView: View {
    @ObservedObject var viewModel: HUDViewModel
    let actions: HUDActions

    private let timerPublisher = Timer.publish(every: 1, on: .main, in: .common).autoconnect()

    var body: some View {
        Group {
            if viewModel.isCollapsed {
                collapsedPill
            } else {
                expandedCard
            }
        }
        .onReceive(timerPublisher) { date in
            viewModel.tick = date
        }
    }

    private var collapsedPill: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(viewModel.isRecording ? (viewModel.isPaused ? Color.yellow : Color.red) : Color.gray)
                .frame(width: 8, height: 8)
            Text(viewModel.isRecording ? elapsedText : "CallScribe")
                .font(.system(.caption, design: .monospaced).weight(.semibold))
                .foregroundStyle(.primary)

            if viewModel.isRecording {
                WaveformSineView(
                    micLevel: viewModel.micLevel,
                    systemLevel: viewModel.systemLevel,
                    showSystemWave: viewModel.showSystemWave,
                    isPaused: viewModel.isPaused,
                    compact: true
                )
            } else {
                Spacer()
            }

            if viewModel.isRecording {
                Button {
                    actions.onTogglePause()
                } label: {
                    Image(systemName: viewModel.isPaused ? "play.circle.fill" : "pause.circle.fill")
                        .font(.system(size: 16))
                        .foregroundStyle(viewModel.isPaused ? .green : .yellow)
                }
                .buttonStyle(.plain)
                .help(viewModel.isPaused ? "Продолжить" : "Пауза")

                Button {
                    actions.onStop()
                } label: {
                    Image(systemName: "stop.circle.fill")
                        .font(.system(size: 16))
                        .foregroundStyle(.red)
                }
                .buttonStyle(.plain)
                .help("Остановить")
            }

            Button {
                viewModel.isCollapsed = false
                actions.onToggleCollapse()
            } label: {
                Image(systemName: "chevron.down.circle.fill")
                    .font(.system(size: 15))
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .help("Развернуть HUD")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .frame(width: 340, height: 54)
        .background(WindowDragArea())
        .background(
            ZStack {
                VisualEffectBackground(material: .hudWindow, blendingMode: .behindWindow)
                Color(nsColor: .windowBackgroundColor).opacity(0.28)
            }
            .clipShape(Capsule(style: .continuous))
        )
        .overlay(
            Capsule(style: .continuous)
                .strokeBorder(Color.white.opacity(0.28), lineWidth: 1)
        )
    }

    private var expandedCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            header
            if viewModel.isRecording {
                WaveformSineView(
                    micLevel: viewModel.micLevel,
                    systemLevel: viewModel.systemLevel,
                    showSystemWave: viewModel.showSystemWave,
                    isPaused: viewModel.isPaused,
                    compact: false
                )
            }
            transcriptList
            if !viewModel.answer.isEmpty || viewModel.isAnswerBusy {
                answerSection
            }
            if viewModel.isRecording {
                quickButtons
                customQuestionRow
                stopButton
            } else {
                startButtons
            }
        }
        .padding(14)
        .frame(width: 380)
        .background(
            ZStack {
                VisualEffectBackground(material: .hudWindow, blendingMode: .behindWindow)
                Color(nsColor: .windowBackgroundColor).opacity(0.26)
            }
            .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(Color.white.opacity(0.26), lineWidth: 1)
        )
    }

    private var header: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(viewModel.isRecording ? (viewModel.isPaused ? Color.yellow : Color.red) : Color.gray)
                .frame(width: 9, height: 9)
            Text(viewModel.isRecording ? elapsedText : "Ожидание записи")
                .font(.system(.caption, design: .monospaced))
                .foregroundStyle(viewModel.isRecording ? .primary : .secondary)
            Spacer(minLength: 4)
            if !viewModel.statusText.isEmpty && !viewModel.isCollapsed {
                Text(viewModel.statusText)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            if viewModel.isCollapsed && viewModel.isRecording {
                Button {
                    actions.onTogglePause()
                } label: {
                    Image(systemName: viewModel.isPaused ? "play.circle.fill" : "pause.circle.fill")
                        .foregroundStyle(viewModel.isPaused ? .green : .yellow)
                }
                .buttonStyle(.plain)
                .help(viewModel.isPaused ? "Продолжить запись" : "Пауза")

                Button {
                    actions.onStop()
                } label: {
                    Image(systemName: "stop.circle.fill")
                        .foregroundStyle(.red)
                }
                .buttonStyle(.plain)
                .help("Остановить запись")
            }
            Button {
                viewModel.isCollapsed.toggle()
                actions.onToggleCollapse()
            } label: {
                Image(systemName: viewModel.isCollapsed ? "chevron.down" : "chevron.up")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .frame(width: 20, height: 20)
            }
            .buttonStyle(.plain)
            .help(viewModel.isCollapsed ? "Развернуть HUD" : "Свернуть HUD")
        }
        .background(WindowDragArea())
    }

    private var elapsedText: String {
        let interval = viewModel.currentElapsed(at: viewModel.tick)
        let minutes = Int(interval) / 60
        let seconds = Int(interval) % 60
        return viewModel.isPaused
            ? String(format: "PAUSED %02d:%02d", minutes, seconds)
            : String(format: "REC %02d:%02d", minutes, seconds)
    }

    private var transcriptList: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 4) {
                    if viewModel.entries.isEmpty {
                        Text("Лента реплик появится здесь…")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, alignment: .center)
                            .padding(.vertical, 20)
                    }
                    ForEach(viewModel.entries) { entry in
                        HStack(alignment: .top, spacing: 6) {
                            Text(entry.speaker)
                                .font(.caption2.weight(.semibold))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .foregroundStyle(entry.speaker == "Вы" ? Color.accentColor : Color.orange)
                                .background(
                                    Capsule().fill(
                                        (entry.speaker == "Вы" ? Color.accentColor : Color.orange).opacity(0.16)
                                    )
                                )
                            Text(entry.text)
                                .font(entry.isFinal ? .caption : .caption.italic())
                                .foregroundStyle(entry.isFinal ? .primary : .secondary)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .id(entry.id)
                    }
                }
                .padding(.vertical, 2)
            }
            .frame(minHeight: 110, maxHeight: 170)
            .onChange(of: viewModel.entries) { _, newEntries in
                if let last = newEntries.last {
                    withAnimation(.easeOut(duration: 0.15)) {
                        proxy.scrollTo(last.id, anchor: .bottom)
                    }
                }
            }
        }
    }

    private func attributedEntry(_ entry: TranscriptEntry) -> AttributedString {
        var speaker = AttributedString("\(entry.speaker): ")
        speaker.foregroundColor = entry.speaker == "Вы" ? Color.accentColor : Color.orange
        speaker.font = .caption.bold()
        var text = AttributedString(entry.text)
        text.foregroundColor = entry.isFinal ? .primary : .secondary
        text.font = entry.isFinal ? .caption : .caption.italic()
        return speaker + text
    }

    private var answerSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Подсказка ИИ")
                    .font(.caption2.bold())
                    .foregroundStyle(.secondary)
                Spacer()
                Button {
                    viewModel.answer = ""
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
            }
            if viewModel.isAnswerBusy {
                HStack(spacing: 6) {
                    ProgressView()
                        .controlSize(.small)
                    Text("Думает…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            } else {
                ScrollView {
                    Text(viewModel.answer)
                        .font(.caption)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(maxHeight: 90)
            }
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.white.opacity(0.08)))
    }

    private var quickButtons: some View {
        HStack(spacing: 6) {
            Button("Что я пропустил?") { actions.onMissed() }
                .controlSize(.small)
            Button("Подскажи ответ") { actions.onSuggest() }
                .controlSize(.small)
            Spacer()
        }
    }

    private var customQuestionRow: some View {
        HStack(spacing: 6) {
            TextField("Свой вопрос…", text: $viewModel.customQuestion)
                .textFieldStyle(.roundedBorder)
                .controlSize(.small)
                .onSubmit {
                    submitCustomQuestion()
                }
            Button("→") {
                submitCustomQuestion()
            }
            .controlSize(.small)
        }
    }

    private func submitCustomQuestion() {
        let question = viewModel.customQuestion.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !question.isEmpty else { return }
        viewModel.customQuestion = ""
        actions.onCustom(question)
    }

    private var startButtons: some View {
        HStack(spacing: 8) {
            Button {
                actions.onStartDictaphone()
            } label: {
                Label("Диктофон (микрофон)", systemImage: "mic.fill")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)

            Button {
                actions.onStartCall()
            } label: {
                Label("Созвон", systemImage: "waveform")
            }
            .controlSize(.small)
        }
    }

    private var stopButton: some View {
        HStack(spacing: 8) {
            Button {
                actions.onTogglePause()
            } label: {
                Label(
                    viewModel.isPaused ? "Продолжить" : "Пауза",
                    systemImage: viewModel.isPaused ? "play.circle.fill" : "pause.circle.fill"
                )
                .frame(maxWidth: .infinity)
            }
            .controlSize(.small)

            Button(role: .destructive) {
                actions.onStop()
            } label: {
                Label("Стоп", systemImage: "stop.circle.fill")
                    .frame(maxWidth: .infinity)
            }
            .controlSize(.small)
        }
    }
}

// MARK: - WaveformSineView

/// Двухканальная живая синусоида: синяя волна — «Вы» (микрофон), оранжевая — «Собеседник» (системный звук).
struct WaveformSineView: View {
    let micLevel: Double
    let systemLevel: Double
    let showSystemWave: Bool
    let isPaused: Bool
    var compact: Bool = false

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0)) { context in
            Canvas { graphics, size in
                let width = size.width
                let height = size.height
                let midY = height / 2.0
                let time = isPaused ? 0.0 : context.date.timeIntervalSinceReferenceDate

                var baseline = Path()
                baseline.move(to: CGPoint(x: 0, y: midY))
                baseline.addLine(to: CGPoint(x: width, y: midY))
                graphics.stroke(baseline, with: .color(.white.opacity(0.12)), lineWidth: 1)

                if showSystemWave {
                    let sysClamped = isPaused ? 0.0 : min(max(systemLevel, 0.0), 1.0)
                    let sysAmp = (height * 0.40) * max(0.03, sysClamped)
                    let sysSpeed = 3.6 + sysClamped * 5.5
                    let sysPath = makeSinePath(
                        width: width,
                        midY: midY,
                        amplitude: sysAmp,
                        cycles: 2.9,
                        phase: -time * sysSpeed
                    )
                    graphics.stroke(
                        sysPath,
                        with: .color(Color.orange.opacity(0.45 + sysClamped * 0.50)),
                        style: StrokeStyle(lineWidth: 1.8, lineCap: .round, lineJoin: .round)
                    )
                }

                let micClamped = isPaused ? 0.0 : min(max(micLevel, 0.0), 1.0)
                let micAmp = (height * 0.42) * max(0.04, micClamped)
                let micSpeed = 4.0 + micClamped * 6.0
                let micPath = makeSinePath(
                    width: width,
                    midY: midY,
                    amplitude: micAmp,
                    cycles: 2.3,
                    phase: time * micSpeed
                )
                graphics.stroke(
                    micPath,
                    with: .color(isPaused ? Color.gray : (micClamped > 0.78 ? Color.cyan : Color.accentColor)),
                    style: StrokeStyle(lineWidth: 2.2, lineCap: .round, lineJoin: .round)
                )
            }
        }
        .frame(height: compact ? 24 : 34)
        .padding(.horizontal, compact ? 4 : 6)
        .background(
            RoundedRectangle(cornerRadius: compact ? 12 : 8, style: .continuous)
                .fill(Color.black.opacity(compact ? 0.12 : 0.16))
        )
    }

    private func makeSinePath(
        width: CGFloat,
        midY: CGFloat,
        amplitude: CGFloat,
        cycles: Double,
        phase: Double
    ) -> Path {
        var path = Path()
        let steps = max(Int(width / 2), 40)
        for step in 0...steps {
            let progress = Double(step) / Double(steps)
            let x = CGFloat(progress) * width
            // Плавное затухание амплитуды к краям (окно Ханна-подобное)
            let envelope = sin(progress * .pi)
            let angle = progress * cycles * 2.0 * .pi + phase
            let y = midY + CGFloat(sin(angle) * envelope) * amplitude
            if step == 0 {
                path.move(to: CGPoint(x: x, y: y))
            } else {
                path.addLine(to: CGPoint(x: x, y: y))
            }
        }
        return path
    }
}

// MARK: - WindowDragArea & MovableHostingView

/// Прозрачная область, позволяющая перетаскивать borderless-окно за заголовок.
struct WindowDragArea: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView {
        let view = DragHandleNSView()
        return view
    }

    func updateNSView(_ nsView: NSView, context: Context) {}

    private final class DragHandleNSView: NSView {
        override var mouseDownCanMoveWindow: Bool { true }

        override func mouseDown(with event: NSEvent) {
            window?.performDrag(with: event)
        }
    }
}

private final class MovableHostingView<Content: View>: NSHostingView<Content> {
    override var mouseDownCanMoveWindow: Bool { true }
}

// MARK: - FloatingHUDPanel

/// Полупрозрачная панель поверх всех окон, не забирающая фокус ввода.
final class FloatingHUDPanel: NSPanel {
    static let expandedSize = NSSize(width: 380, height: 470)
    static let collapsedSize = NSSize(width: 340, height: 54)

    private let viewModel: HUDViewModel
    private var hasPositionedOnce = false

    /// Панель должна уметь принимать фокус ввода для поля «Свой вопрос…»,
    /// оставаясь non-activating и не забирая активность приложения.
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }

    init(viewModel: HUDViewModel, actions: HUDActions) {
        self.viewModel = viewModel
        var mergedActions = actions
        weak var weakSelf: FloatingHUDPanel?

        super.init(
            contentRect: NSRect(origin: .zero, size: Self.expandedSize),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        weakSelf = self
        let originalToggle = actions.onToggleCollapse
        mergedActions.onToggleCollapse = {
            originalToggle()
            weakSelf?.updatePanelHeight(animated: true)
        }

        isFloatingPanel = true
        level = .floating
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        isOpaque = false
        backgroundColor = .clear
        alphaValue = 0.92
        hasShadow = true
        isMovable = true
        isMovableByWindowBackground = true
        hidesOnDeactivate = false
        isReleasedWhenClosed = false
        animationBehavior = .utilityWindow

        let hostingView = MovableHostingView(rootView: HUDView(viewModel: viewModel, actions: mergedActions))
        hostingView.autoresizingMask = [.width, .height]
        contentView = hostingView
    }

    func show() {
        if !hasPositionedOnce {
            positionAtTopRight()
            hasPositionedOnce = true
        }
        updatePanelHeight(animated: false)
        orderFrontRegardless()
    }

    func hide() {
        orderOut(nil)
    }

    func updatePanelHeight(animated: Bool) {
        let targetSize = viewModel.isCollapsed ? Self.collapsedSize : Self.expandedSize
        var newFrame = frame
        let topY = newFrame.maxY
        let rightX = newFrame.maxX
        newFrame.size = targetSize
        newFrame.origin.y = topY - targetSize.height
        newFrame.origin.x = rightX - targetSize.width
        setFrame(newFrame, display: true, animate: animated)
    }

    private func positionAtTopRight() {
        guard let screen = NSScreen.main else { return }
        let visibleFrame = screen.visibleFrame
        let width = Self.expandedSize.width
        let height = Self.expandedSize.height
        let origin = NSPoint(
            x: visibleFrame.maxX - width - 24,
            y: visibleFrame.maxY - height - 4
        )
        setFrameOrigin(origin)
    }
}
