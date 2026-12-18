import AVFoundation
import AppKit
import SwiftUI
import UniformTypeIdentifiers

// MARK: - AudioPlayerController

@MainActor
final class AudioPlayerController: ObservableObject {
    @Published var isPlaying = false
    @Published var currentTimeSec: Double = 0
    @Published var durationSec: Double = 0
    @Published var playbackRate: Float = 1.0
    @Published var loadedMeetingID: String?

    private var player: AVPlayer?
    private var timeObserver: Any?
    private var endObserver: NSObjectProtocol?

    func loadIfNeeded(meetingID: String, url: URL, fallbackDuration: Double?) {
        guard loadedMeetingID != meetingID else { return }
        stop()
        loadedMeetingID = meetingID
        durationSec = fallbackDuration ?? 0
        let item = AVPlayerItem(url: url)
        let newPlayer = AVPlayer(playerItem: item)
        player = newPlayer

        let interval = CMTime(seconds: 0.2, preferredTimescale: 600)
        timeObserver = newPlayer.addPeriodicTimeObserver(forInterval: interval, queue: .main) { [weak self] time in
            Task { @MainActor in
                guard let self else { return }
                let secs = CMTimeGetSeconds(time)
                if secs.isFinite {
                    self.currentTimeSec = max(0, secs)
                }
                if let itemDuration = newPlayer.currentItem?.duration {
                    let dur = CMTimeGetSeconds(itemDuration)
                    if dur.isFinite && dur > 0 {
                        self.durationSec = dur
                    }
                }
            }
        }
        endObserver = NotificationCenter.default.addObserver(
            forName: .AVPlayerItemDidPlayToEndTime,
            object: item,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.isPlaying = false
                self?.currentTimeSec = 0
                self?.player?.seek(to: .zero)
            }
        }
    }

    func togglePlayPause() {
        guard let player else { return }
        if isPlaying {
            player.pause()
            isPlaying = false
        } else {
            player.play()
            player.rate = playbackRate
            isPlaying = true
        }
    }

    func seek(toSeconds seconds: Double, autoPlay: Bool = false) {
        guard let player else { return }
        let target = CMTime(seconds: max(0, seconds), preferredTimescale: 600)
        player.seek(to: target, toleranceBefore: .zero, toleranceAfter: .zero) { [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                self.currentTimeSec = max(0, seconds)
                if autoPlay {
                    player.play()
                    player.rate = self.playbackRate
                    self.isPlaying = true
                }
            }
        }
    }

    func cycleRate() {
        let next: Float = playbackRate < 1.25 ? 1.5 : (playbackRate < 1.75 ? 2.0 : 1.0)
        playbackRate = next
        if isPlaying {
            player?.rate = next
        }
    }

    func stop() {
        if let observer = timeObserver, let player {
            player.removeTimeObserver(observer)
        }
        timeObserver = nil
        if let endObserver {
            NotificationCenter.default.removeObserver(endObserver)
        }
        endObserver = nil
        player?.pause()
        player = nil
        isPlaying = false
        currentTimeSec = 0
        durationSec = 0
        loadedMeetingID = nil
    }
}

// MARK: - WorkspaceSection

enum WorkspaceSection: String, CaseIterable, Identifiable {
    case all
    case dictaphone
    case calls
    case tasks
    case memory
    case stats

    var id: String { rawValue }

    var title: String {
        switch self {
        case .all: return "Все записи"
        case .dictaphone: return "Диктофон"
        case .calls: return "Созвоны"
        case .tasks: return "Задачи"
        case .memory: return "Память ИИ"
        case .stats: return "Статистика"
        }
    }

    var systemImage: String {
        switch self {
        case .all: return "tray.full"
        case .dictaphone: return "mic"
        case .calls: return "waveform"
        case .tasks: return "checklist"
        case .memory: return "brain"
        case .stats: return "chart.bar"
        }
    }

    var showsMeetingsList: Bool {
        self == .all || self == .dictaphone || self == .calls
    }
}

// MARK: - HistoryViewModel

@MainActor
final class HistoryViewModel: ObservableObject {
    @Published var meetings: [MeetingSummary] = []
    @Published var selectedMeetingID: String?
    @Published var detail: MeetingDetail?
    @Published var isLoadingMeetings = false
    @Published var isLoadingDetail = false
    @Published var isImporting = false
    @Published var chatQuery = ""
    @Published var chatAnswer = ""
    @Published var chatSources: [SearchSource] = []
    @Published var isChatBusy = false
    @Published var errorMessage: String?

    // Inline editing state
    @Published var isEditingTitle = false
    @Published var editingTitleText = ""
    @Published var editingSegmentID: Int?
    @Published var editingSegmentText = ""
    @Published var isRenamingSpeaker = false
    @Published var renameOldSpeaker = "Собеседник"
    @Published var renameNewSpeaker = ""

    // Action items & follow-up
    @Published var actionItems: [TrackedActionItem] = []
    @Published var showOnlyOpenTasks = true
    @Published var isLoadingTasks = false
    @Published var followUpText = ""
    @Published var isGeneratingFollowUp = false
    @Published var selectedSection: WorkspaceSection = .all
    @Published var searchText = ""

    // Stats & backup
    @Published var stats: StatsDTO?
    @Published var isLoadingStats = false
    @Published var isBackingUp = false
    @Published var isRetranscribing = false
    @Published var backupMessage = ""

    let client: BackendClient

    var filteredMeetings: [MeetingSummary] {
        let bySection: [MeetingSummary]
        switch selectedSection {
        case .dictaphone:
            bySection = meetings.filter { $0.appSource == "dictaphone" }
        case .calls:
            bySection = meetings.filter { $0.appSource != "dictaphone" }
        default:
            bySection = meetings
        }
        let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if q.isEmpty { return bySection }
        return bySection.filter {
            $0.displayTitle.lowercased().contains(q)
                || ($0.appSource ?? "").lowercased().contains(q)
        }
    }
    let audioPlayer = AudioPlayerController()

    init(client: BackendClient) {
        self.client = client
    }

    func loadMeetings() async {
        isLoadingMeetings = true
        errorMessage = nil
        defer { isLoadingMeetings = false }
        do {
            meetings = try await client.listMeetings()
        } catch {
            errorMessage = "Не удалось загрузить встречи: \(error.localizedDescription)"
        }
    }

    func loadDetail(for meetingID: String) async {
        isLoadingDetail = true
        detail = nil
        isEditingTitle = false
        editingSegmentID = nil
        isRenamingSpeaker = false
        followUpText = ""
        defer { isLoadingDetail = false }
        do {
            let loaded = try await client.getMeeting(meetingID)
            // Ответ устаревшей загрузки не должен затирать выбранную встречу.
            guard selectedMeetingID == meetingID else { return }
            detail = loaded
            if let audioPath = loaded.audioPath, !audioPath.isEmpty {
                audioPlayer.loadIfNeeded(
                    meetingID: meetingID,
                    url: client.audioURL(for: meetingID),
                    fallbackDuration: loaded.durationSec
                )
            } else {
                audioPlayer.stop()
            }
        } catch {
            guard selectedMeetingID == meetingID else { return }
            errorMessage = "Не удалось загрузить встречу: \(error.localizedDescription)"
        }
    }

    func selectMeeting(_ meetingID: String?) {
        selectedMeetingID = meetingID
        guard let meetingID else {
            detail = nil
            audioPlayer.stop()
            return
        }
        Task { await loadDetail(for: meetingID) }
    }

    func beginEditTitle() {
        guard let detail else { return }
        editingTitleText = detail.displayTitle
        isEditingTitle = true
    }

    func saveTitle() async {
        guard let detail else { return }
        let trimmed = editingTitleText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        do {
            try await client.updateMeetingTitle(detail.id, title: trimmed)
            isEditingTitle = false
            await loadMeetings()
            await loadDetail(for: detail.id)
        } catch {
            errorMessage = "Не удалось переименовать: \(error.localizedDescription)"
        }
    }

    func beginEditSegment(_ segment: Segment) {
        guard let dbID = segment.databaseID else { return }
        editingSegmentID = dbID
        editingSegmentText = segment.displayText
    }

    func saveSegment(_ segmentID: Int) async {
        guard let detail else { return }
        let trimmed = editingSegmentText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        do {
            try await client.updateSegment(segmentID, cleanText: trimmed, speaker: nil)
            editingSegmentID = nil
            await loadDetail(for: detail.id)
        } catch {
            errorMessage = "Не удалось сохранить реплику: \(error.localizedDescription)"
        }
    }

    func saveSpeakerRename() async {
        guard let detail else { return }
        let oldName = renameOldSpeaker.trimmingCharacters(in: .whitespacesAndNewlines)
        let newName = renameNewSpeaker.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !oldName.isEmpty, !newName.isEmpty else { return }
        do {
            try await client.renameSpeaker(detail.id, oldSpeaker: oldName, newSpeaker: newName)
            isRenamingSpeaker = false
            renameNewSpeaker = ""
            await loadDetail(for: detail.id)
        } catch {
            errorMessage = "Не удалось переименовать спикера: \(error.localizedDescription)"
        }
    }

    func importFile(url: URL) async {
        guard !isImporting else { return }
        isImporting = true
        errorMessage = nil
        defer { isImporting = false }
        do {
            let meetingID = try await client.importMedia(fileURL: url)
            await loadMeetings()
            if !meetingID.isEmpty {
                selectMeeting(meetingID)
            }
        } catch {
            errorMessage = "Ошибка импорта: \(error.localizedDescription)"
        }
    }

    func openImportPanel() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.audio, .movie, .mpeg4Audio, .mp3, .wav]
        panel.prompt = "Импортировать"
        if panel.runModal() == .OK, let url = panel.url {
            Task { await importFile(url: url) }
        }
    }

    func loadActionItems() async {
        isLoadingTasks = true
        defer { isLoadingTasks = false }
        do {
            actionItems = try await client.listActionItems(onlyOpen: showOnlyOpenTasks)
        } catch {
            errorMessage = "Не удалось загрузить задачи: \(error.localizedDescription)"
        }
    }

    func toggleActionItem(_ item: TrackedActionItem) async {
        do {
            _ = try await client.updateActionItem(item.id, isDone: !item.isDone)
            await loadActionItems()
        } catch {
            errorMessage = "Не удалось обновить задачу: \(error.localizedDescription)"
        }
    }

    func generateFollowUp(format: String) async {
        guard let detail, !isGeneratingFollowUp else { return }
        isGeneratingFollowUp = true
        followUpText = ""
        defer { isGeneratingFollowUp = false }
        do {
            let response = try await client.generateFollowUp(detail.id, format: format)
            followUpText = response.text
        } catch {
            errorMessage = "Ошибка генерации follow-up: \(error.localizedDescription)"
        }
    }

    func openMeetingFromTask(_ meetingID: String) {
        selectedSection = .all
        selectMeeting(meetingID)
    }

    func confirmAndDeleteMeeting(id: String, title: String) {
        let alert = NSAlert()
        alert.messageText = "Удалить запись?"
        alert.informativeText = "Запись «\(title)», её транскрипт, задачи и аудиофайл будут удалены без возможности восстановления."
        alert.alertStyle = .warning
        alert.addButton(withTitle: "Удалить")
        alert.addButton(withTitle: "Отмена")
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        Task {
            await deleteMeeting(id: id)
        }
    }

    func deleteMeeting(id: String) async {
        do {
            try await client.deleteMeeting(id)
            if selectedMeetingID == id {
                audioPlayer.stop()
                selectedMeetingID = nil
                detail = nil
            }
            await loadMeetings()
            await loadActionItems()
            await loadStats()
            NotificationCenter.default.post(name: .callScribeMeetingsChanged, object: nil)
        } catch {
            errorMessage = "Не удалось удалить запись: \(error.localizedDescription)"
        }
    }

    func loadStats() async {
        isLoadingStats = true
        defer { isLoadingStats = false }
        do {
            stats = try await client.getStats()
        } catch {
            errorMessage = "Не удалось загрузить статистику: \(error.localizedDescription)"
        }
    }

    func runBackup() async {
        guard !isBackingUp else { return }
        isBackingUp = true
        backupMessage = ""
        defer { isBackingUp = false }
        do {
            let res = try await client.createBackup()
            let kb = max(res.sizeBytes / 1024, 1)
            backupMessage = "Бэкап сохранён (\(res.filesCount) файлов, \(kb) КБ): \(res.backupPath)"
        } catch {
            backupMessage = "Ошибка бэкапа: \(error.localizedDescription)"
        }
    }

    func retranscribeCurrentMeeting() async {
        guard let detail, !isRetranscribing else { return }
        isRetranscribing = true
        errorMessage = nil
        defer { isRetranscribing = false }
        do {
            try await client.retranscribeMeeting(detail.id)
            await loadMeetings()
            await loadDetail(for: detail.id)
        } catch {
            errorMessage = "Ошибка перераспознавания: \(error.localizedDescription)"
        }
    }

    func askMemory() async {
        let query = chatQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty, !isChatBusy else { return }
        isChatBusy = true
        chatAnswer = ""
        chatSources = []
        errorMessage = nil
        defer { isChatBusy = false }
        do {
            let response = try await client.searchChat(SearchChatRequest(query: query, meetingId: nil))
            chatAnswer = response.answer
            chatSources = response.sources ?? []
        } catch {
            errorMessage = "Ошибка поиска: \(error.localizedDescription)"
        }
    }

    func copyMarkdown() {
        guard let detail else { return }
        let markdown = Self.buildMarkdown(from: detail)
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(markdown, forType: .string)
    }

    // MARK: Markdown

    static func formatDuration(_ seconds: Double) -> String {
        let total = Int(seconds)
        let hours = total / 3600
        let minutes = (total % 3600) / 60
        let secs = total % 60
        if hours > 0 {
            return String(format: "%d ч %02d мин", hours, minutes)
        }
        return String(format: "%02d:%02d", minutes, secs)
    }

    static func timecode(_ ms: Double?) -> String {
        guard let ms else { return "--:--" }
        let total = Int(ms / 1000)
        let minutes = total / 60
        let seconds = total % 60
        return String(format: "%02d:%02d", minutes, seconds)
    }

    static func buildMarkdown(from detail: MeetingDetail) -> String {
        var lines: [String] = []
        lines.append("# \(detail.displayTitle)")
        if let startedAt = detail.startedAt {
            lines.append("_Дата: \(startedAt)_")
        }
        if let duration = detail.durationSec {
            lines.append("_Длительность: \(formatDuration(duration))_")
        }
        lines.append("")

        if let notes = detail.notes {
            if let summary = notes.summary, !summary.isEmpty {
                lines.append("## Краткое саммари")
                lines.append("")
                lines.append(summary)
                lines.append("")
            }
            if let decisions = notes.decisions, !decisions.isEmpty {
                lines.append("## Ключевые решения")
                lines.append("")
                for decision in decisions {
                    lines.append("- \(decision)")
                }
                lines.append("")
            }
            if let actionItems = notes.actionItems, !actionItems.isEmpty {
                lines.append("## Action Items")
                lines.append("")
                for item in actionItems {
                    var text = "- [ ] "
                    if let owner = item.owner, !owner.isEmpty {
                        text += "**\(owner):** "
                    }
                    text += item.task
                    if let deadline = item.deadline, !deadline.isEmpty {
                        text += " _(до \(deadline))_"
                    }
                    lines.append(text)
                }
                lines.append("")
            }
        }

        if let segments = detail.segments, !segments.isEmpty {
            lines.append("## Транскрипт")
            lines.append("")
            for segment in segments {
                let text = segment.displayText
                lines.append("**\(segment.displaySpeaker)** \\[\(timecode(segment.startMs))] — \(text)")
            }
        }
        return lines.joined(separator: "\n")
    }
}

// MARK: - HistoryView

struct HistoryView: View {
    @ObservedObject var viewModel: HistoryViewModel

    init(viewModel: HistoryViewModel) {
        self.viewModel = viewModel
    }

    var body: some View {
        NavigationSplitView {
            VStack(spacing: 0) {
                List {
                    Section("Навигация") {
                        ForEach(WorkspaceSection.allCases) { section in
                            SidebarSectionRow(
                                section: section,
                                isSelected: viewModel.selectedSection == section,
                                badgeCount: badgeCount(for: section)
                            ) {
                                viewModel.selectedSection = section
                            }
                        }
                    }

                    if viewModel.selectedSection.showsMeetingsList {
                        Section("Записи") {
                            ForEach(viewModel.filteredMeetings) { meeting in
                                Button {
                                    viewModel.selectMeeting(meeting.id)
                                } label: {
                                    MeetingSidebarRow(
                                        meeting: meeting,
                                        isSelected: viewModel.selectedMeetingID == meeting.id
                                    )
                                }
                                .buttonStyle(.plain)
                                .contextMenu {
                                    Button("Удалить запись", role: .destructive) {
                                        viewModel.confirmAndDeleteMeeting(id: meeting.id, title: meeting.displayTitle)
                                    }
                                }
                            }
                        }
                    }
                }
                .listStyle(.sidebar)
                .searchable(text: $viewModel.searchText, placement: .sidebar, prompt: "Поиск записей…")
            }
            .navigationSplitViewColumnWidth(min: 260, ideal: 290, max: 340)
            .toolbar {
                ToolbarItem(placement: .automatic) {
                    Button {
                        viewModel.openImportPanel()
                    } label: {
                        if viewModel.isImporting {
                            ProgressView().controlSize(.small)
                        } else {
                            Label("Импорт", systemImage: "square.and.arrow.down")
                        }
                    }
                    .disabled(viewModel.isImporting)
                    .help("Импортировать аудио или видео (.mp3, .m4a, .wav, .mp4)")
                }
            }
        } detail: {
            Group {
                switch viewModel.selectedSection {
                case .tasks:
                    ActionItemsTabView(viewModel: viewModel)
                case .memory:
                    MemoryTabView(viewModel: viewModel)
                case .stats:
                    StatsTabView(viewModel: viewModel)
                case .all, .dictaphone, .calls:
                    MeetingDetailView(viewModel: viewModel)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(minWidth: 940, minHeight: 600)
        .onDrop(of: [.fileURL], isTargeted: nil) { providers in
            guard let provider = providers.first else { return false }
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                guard let data = item as? Data,
                      let url = URL(dataRepresentation: data, relativeTo: nil) else { return }
                Task { @MainActor in
                    await viewModel.importFile(url: url)
                }
            }
            return true
        }
        .task {
            await viewModel.loadMeetings()
            await viewModel.loadActionItems()
            await viewModel.loadStats()
        }
        .onReceive(NotificationCenter.default.publisher(for: .callScribeMeetingsChanged)) { _ in
            Task {
                await viewModel.loadMeetings()
                await viewModel.loadActionItems()
                await viewModel.loadStats()
            }
        }
    }

    private func badgeCount(for section: WorkspaceSection) -> Int? {
        switch section {
        case .tasks:
            let count = viewModel.stats?.openActionItems ?? 0
            return count > 0 ? count : nil
        case .all:
            return viewModel.meetings.isEmpty ? nil : viewModel.meetings.count
        default:
            return nil
        }
    }
}

// MARK: - SidebarSectionRow

struct SidebarSectionRow: View {
    let section: WorkspaceSection
    let isSelected: Bool
    let badgeCount: Int?
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Image(systemName: section.systemImage)
                    .frame(width: 18)
                    .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)
                Text(section.title)
                    .font(.subheadline.weight(isSelected ? .semibold : .regular))
                Spacer()
                if let badgeCount {
                    if section == .tasks {
                        PillBadge(text: "\(badgeCount)", color: .orange)
                    } else {
                        Text("\(badgeCount)")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .padding(.vertical, 4)
            .padding(.horizontal, 6)
            .background(
                RoundedRectangle(cornerRadius: 7)
                    .fill(isSelected ? Color.accentColor.opacity(0.14) : Color.clear)
            )
        }
        .buttonStyle(.plain)
    }
}

// MARK: - MeetingSidebarRow

struct MeetingSidebarRow: View {
    let meeting: MeetingSummary
    let isSelected: Bool

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: meeting.appSource == "dictaphone" ? "mic.circle.fill" : "waveform.circle.fill")
                .font(.title3)
                .foregroundStyle(meeting.appSource == "dictaphone" ? Color.accentColor : Color.orange)
                .padding(.top, 2)
            VStack(alignment: .leading, spacing: 3) {
                Text(meeting.displayTitle)
                    .font(.subheadline.weight(.medium))
                    .lineLimit(1)
                HStack(spacing: 6) {
                    if let startedAt = meeting.startedAt {
                        Text(String(startedAt.prefix(10)))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    if let duration = meeting.durationSec {
                        Text(HistoryViewModel.formatDuration(duration))
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                    }
                }
            }
            Spacer()
        }
        .padding(.vertical, 5)
        .padding(.horizontal, 6)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(isSelected ? Color.accentColor.opacity(0.16) : Color.clear)
        )
    }
}

// MARK: - AudioPlayerBar

struct AudioPlayerBar: View {
    @ObservedObject var player: AudioPlayerController

    var body: some View {
        HStack(spacing: 10) {
            Button {
                player.togglePlayPause()
            } label: {
                Image(systemName: player.isPlaying ? "pause.circle.fill" : "play.circle.fill")
                    .font(.title2)
            }
            .buttonStyle(.plain)

            Text(HistoryViewModel.formatDuration(player.currentTimeSec))
                .font(.caption.monospaced())
                .frame(width: 44, alignment: .trailing)

            Slider(
                value: Binding(
                    get: { player.currentTimeSec },
                    set: { player.seek(toSeconds: $0, autoPlay: false) }
                ),
                in: 0...max(player.durationSec, 1)
            )

            Text(HistoryViewModel.formatDuration(player.durationSec))
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
                .frame(width: 44, alignment: .leading)

            Button("\(String(format: "%.1gx", player.playbackRate))") {
                player.cycleRate()
            }
            .controlSize(.small)
            .help("Скорость воспроизведения")
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color.accentColor.opacity(0.08)))
    }
}

// MARK: - MeetingDetailView

struct MeetingDetailView: View {
    @ObservedObject var viewModel: HistoryViewModel

    var body: some View {
        Group {
            if let detail = viewModel.detail {
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        HStack(alignment: .top, spacing: 12) {
                            VStack(alignment: .leading, spacing: 4) {
                                if viewModel.isEditingTitle {
                                    HStack(spacing: 6) {
                                        TextField("Название встречи", text: $viewModel.editingTitleText)
                                            .textFieldStyle(.roundedBorder)
                                            .onSubmit { Task { await viewModel.saveTitle() } }
                                        Button("Сохранить") {
                                            Task { await viewModel.saveTitle() }
                                        }
                                        .controlSize(.small)
                                        Button("Отмена") {
                                            viewModel.isEditingTitle = false
                                        }
                                        .controlSize(.small)
                                    }
                                } else {
                                    HStack(spacing: 6) {
                                        Text(detail.displayTitle)
                                            .font(.title2.bold())
                                        Button {
                                            viewModel.beginEditTitle()
                                        } label: {
                                            Image(systemName: "pencil")
                                                .font(.caption)
                                                .foregroundStyle(.secondary)
                                        }
                                        .buttonStyle(.plain)
                                        .help("Переименовать встречу")
                                    }
                                }
                                HStack(spacing: 10) {
                                    if let startedAt = detail.startedAt {
                                        Label(startedAt, systemImage: "calendar")
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                    }
                                    if let duration = detail.durationSec {
                                        Label(HistoryViewModel.formatDuration(duration), systemImage: "timer")
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                    }
                                    if let appSource = detail.appSource, !appSource.isEmpty {
                                        Label(appSource, systemImage: "app")
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                    }
                                }
                            }
                            Spacer(minLength: 8)
                            Button {
                                viewModel.isRenamingSpeaker.toggle()
                            } label: {
                                Label("Спикеры", systemImage: "person.2")
                            }
                            .controlSize(.small)
                            .help("Переименовать спикера")

                            if let audioPath = detail.audioPath, !audioPath.isEmpty {
                                Button {
                                    Task { await viewModel.retranscribeCurrentMeeting() }
                                } label: {
                                    if viewModel.isRetranscribing {
                                        ProgressView().controlSize(.small)
                                    } else {
                                        Label("Перераспознать", systemImage: "arrow.triangle.2.circlepath")
                                    }
                                }
                                .controlSize(.small)
                                .disabled(viewModel.isRetranscribing)
                                .help("Повторный точный 2-й проход по аудиофайлу")
                            }

                            Menu {
                                Button("Для Telegram") {
                                    Task { await viewModel.generateFollowUp(format: "telegram") }
                                }
                                Button("Для Slack") {
                                    Task { await viewModel.generateFollowUp(format: "slack") }
                                }
                                Button("Для Email") {
                                    Task { await viewModel.generateFollowUp(format: "email") }
                                }
                            } label: {
                                Label("Follow-up", systemImage: "paperplane")
                            }
                            .controlSize(.small)
                            .disabled(viewModel.isGeneratingFollowUp)

                            Button {
                                viewModel.copyMarkdown()
                            } label: {
                                Label("Копировать Markdown", systemImage: "doc.on.doc")
                            }
                            .controlSize(.small)
                            .help("Скопировать заметки в буфер обмена")

                            Button(role: .destructive) {
                                viewModel.confirmAndDeleteMeeting(id: detail.id, title: detail.displayTitle)
                            } label: {
                                Image(systemName: "trash")
                            }
                            .controlSize(.small)
                            .help("Удалить запись")
                        }

                        if viewModel.isRenamingSpeaker {
                            HStack(spacing: 8) {
                                TextField("Старое имя (напр. Собеседник)", text: $viewModel.renameOldSpeaker)
                                    .textFieldStyle(.roundedBorder)
                                    .frame(width: 170)
                                Text("→")
                                TextField("Новое имя", text: $viewModel.renameNewSpeaker)
                                    .textFieldStyle(.roundedBorder)
                                    .frame(width: 170)
                                    .onSubmit { Task { await viewModel.saveSpeakerRename() } }
                                Button("Применить") {
                                    Task { await viewModel.saveSpeakerRename() }
                                }
                                .controlSize(.small)
                                Button("Закрыть") {
                                    viewModel.isRenamingSpeaker = false
                                }
                                .controlSize(.small)
                            }
                            .padding(8)
                            .background(RoundedRectangle(cornerRadius: 8).fill(Color.gray.opacity(0.08)))
                        }

                        if let audioPath = detail.audioPath, !audioPath.isEmpty {
                            AudioPlayerBar(player: viewModel.audioPlayer)
                        }

                        if viewModel.isGeneratingFollowUp || !viewModel.followUpText.isEmpty {
                            section(title: "Follow-up сообщение") {
                                if viewModel.isGeneratingFollowUp {
                                    HStack(spacing: 6) {
                                        ProgressView().controlSize(.small)
                                        Text("Генерирую итоги…")
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                    }
                                } else {
                                    HStack(alignment: .top) {
                                        Text(viewModel.followUpText)
                                            .font(.body)
                                            .textSelection(.enabled)
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                        Button {
                                            let pb = NSPasteboard.general
                                            pb.clearContents()
                                            pb.setString(viewModel.followUpText, forType: .string)
                                        } label: {
                                            Label("Копировать", systemImage: "doc.on.doc")
                                        }
                                        .controlSize(.small)
                                    }
                                }
                            }
                        }

                        if let notes = detail.notes {
                            if let summary = notes.summary, !summary.isEmpty {
                                section(title: "Краткое саммари") {
                                    Text(summary)
                                        .textSelection(.enabled)
                                }
                            }
                            if let decisions = notes.decisions, !decisions.isEmpty {
                                section(title: "Ключевые решения") {
                                    ForEach(Array(decisions.enumerated()), id: \.offset) { _, decision in
                                        Label(decision, systemImage: "checkmark.seal")
                                            .textSelection(.enabled)
                                    }
                                }
                            }
                            if let actionItems = notes.actionItems, !actionItems.isEmpty {
                                section(title: "Action Items") {
                                    ForEach(actionItems) { item in
                                        HStack(alignment: .top, spacing: 4) {
                                            Image(systemName: "square")
                                                .font(.caption)
                                            Text(actionItemText(item))
                                                .textSelection(.enabled)
                                        }
                                    }
                                }
                            }
                            if let entities = notes.entities, !entities.isEmpty {
                                section(title: "Сущности и цифры") {
                                    if let deadlines = entities.deadlines, !deadlines.isEmpty {
                                        entityRow(label: "Сроки", values: deadlines)
                                    }
                                    if let budgets = entities.budgets, !budgets.isEmpty {
                                        entityRow(label: "Бюджеты и цифры", values: budgets)
                                    }
                                    if let people = entities.people, !people.isEmpty {
                                        entityRow(label: "Люди", values: people)
                                    }
                                    if let links = entities.linksServices, !links.isEmpty {
                                        entityRow(label: "Сервисы и ссылки", values: links)
                                    }
                                }
                            }
                        }

                        if let segments = detail.segments, !segments.isEmpty {
                            section(title: "Транскрипт") {
                                ForEach(segments) { segment in
                                    SegmentRowView(
                                        segment: segment,
                                        isActive: isSegmentActive(segment),
                                        hasAudio: (detail.audioPath ?? "").isEmpty == false,
                                        viewModel: viewModel
                                    )
                                }
                            }
                        } else {
                            section(title: "Транскрипт") {
                                Text("Распознанных реплик нет.")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }
                    .padding(20)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .toolbar {
                    ToolbarItem(placement: .primaryAction) {
                        Button {
                            viewModel.copyMarkdown()
                        } label: {
                            Label("Копировать Markdown", systemImage: "doc.on.doc")
                        }
                        .help("Скопировать заметки в буфер обмена")
                    }
                }
            } else if viewModel.isLoadingDetail {
                ProgressView("Загрузка…")
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ContentUnavailableView(
                    "Встреча не выбрана",
                    systemImage: "bubble.left.and.text.bubble.right",
                    description: Text("Выберите встречу слева, чтобы увидеть саммари, решения и задачи.")
                )
            }
        }
        .navigationTitle("CallScribe")
    }

    private func isSegmentActive(_ segment: Segment) -> Bool {
        guard viewModel.audioPlayer.isPlaying || viewModel.audioPlayer.currentTimeSec > 0 else {
            return false
        }
        let currentMs = viewModel.audioPlayer.currentTimeSec * 1000.0
        guard let start = segment.startMs else { return false }
        let end = segment.endMs ?? (start + 3000)
        return currentMs >= start && currentMs <= end
    }

    private func entityRow(label: String, values: [String]) -> some View {
        HStack(alignment: .top, spacing: 6) {
            Text("\(label):")
                .font(.caption.bold())
                .foregroundStyle(.secondary)
            Text(values.joined(separator: ", "))
                .font(.caption)
                .textSelection(.enabled)
        }
    }

    private func actionItemText(_ item: ActionItem) -> String {
        var text = ""
        if let owner = item.owner, !owner.isEmpty {
            text += "\(owner): "
        }
        text += item.task
        if let deadline = item.deadline, !deadline.isEmpty {
            text += " (до \(deadline))"
        }
        return text
    }

    private func section<Content: View>(title: String, @ViewBuilder content: @escaping () -> Content) -> some View {
        GlassCard(cornerRadius: 12) {
            VStack(alignment: .leading, spacing: 8) {
                Text(title)
                    .font(.headline)
                content()
            }
        }
    }
}

// MARK: - SegmentRowView

struct SegmentRowView: View {
    let segment: Segment
    let isActive: Bool
    let hasAudio: Bool
    @ObservedObject var viewModel: HistoryViewModel

    private var isEditing: Bool {
        guard let dbID = segment.databaseID else { return false }
        return viewModel.editingSegmentID == dbID
    }

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Text(segment.displaySpeaker)
                .font(.caption.bold())
                .foregroundStyle(segment.displaySpeaker == "Вы" ? Color.accentColor : Color.orange)
                .frame(width: 80, alignment: .trailing)

            Button {
                if let startMs = segment.startMs, hasAudio {
                    viewModel.audioPlayer.seek(toSeconds: startMs / 1000.0, autoPlay: true)
                }
            } label: {
                Text(HistoryViewModel.timecode(segment.startMs))
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .help("Перемотать к этой реплике")

            if isEditing, let dbID = segment.databaseID {
                VStack(alignment: .leading, spacing: 4) {
                    TextField("Текст реплики", text: $viewModel.editingSegmentText)
                        .textFieldStyle(.roundedBorder)
                        .onSubmit { Task { await viewModel.saveSegment(dbID) } }
                    HStack(spacing: 6) {
                        Button("Сохранить") {
                            Task { await viewModel.saveSegment(dbID) }
                        }
                        .controlSize(.mini)
                        Button("Отмена") {
                            viewModel.editingSegmentID = nil
                        }
                        .controlSize(.mini)
                    }
                }
            } else {
                Text(segment.displayText)
                    .font(.body)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .onTapGesture {
                        if let startMs = segment.startMs, hasAudio {
                            viewModel.audioPlayer.seek(toSeconds: startMs / 1000.0, autoPlay: true)
                        }
                    }
                if segment.databaseID != nil {
                    Button {
                        viewModel.beginEditSegment(segment)
                    } label: {
                        Image(systemName: "pencil")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .help("Редактировать реплику")
                }
            }
        }
        .padding(.vertical, 2)
        .padding(.horizontal, 4)
        .background(
            RoundedRectangle(cornerRadius: 6)
                .fill(isActive ? Color.accentColor.opacity(0.12) : Color.clear)
        )
    }
}

// MARK: - ActionItemsTabView

struct ActionItemsTabView: View {
    @ObservedObject var viewModel: HistoryViewModel

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Toggle("Только открытые", isOn: Binding(
                    get: { viewModel.showOnlyOpenTasks },
                    set: { newValue in
                        viewModel.showOnlyOpenTasks = newValue
                        Task { await viewModel.loadActionItems() }
                    }
                ))
                Spacer()
                Button {
                    Task { await viewModel.loadActionItems() }
                } label: {
                    Label("Обновить", systemImage: "arrow.clockwise")
                }
                .controlSize(.small)
            }
            .padding(.horizontal, 14)
            .padding(.top, 10)

            if viewModel.isLoadingTasks {
                ProgressView("Загрузка задач…")
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if viewModel.actionItems.isEmpty {
                ContentUnavailableView(
                    "Нет задач",
                    systemImage: "checkmark.circle",
                    description: Text("Задачи из ваших созвонов появятся здесь автоматически.")
                )
            } else {
                List(viewModel.actionItems) { item in
                    HStack(alignment: .top, spacing: 10) {
                        Button {
                            Task { await viewModel.toggleActionItem(item) }
                        } label: {
                            Image(systemName: item.isDone ? "checkmark.square.fill" : "square")
                                .foregroundStyle(item.isDone ? Color.green : Color.secondary)
                        }
                        .buttonStyle(.plain)

                        VStack(alignment: .leading, spacing: 3) {
                            Text(item.task)
                                .strikethrough(item.isDone)
                                .foregroundStyle(item.isDone ? .secondary : .primary)
                            HStack(spacing: 8) {
                                if let owner = item.owner, !owner.isEmpty {
                                    Text("@\(owner)")
                                        .font(.caption)
                                        .foregroundStyle(Color.accentColor)
                                }
                                if let deadline = item.deadline, !deadline.isEmpty {
                                    Text("до \(deadline)")
                                        .font(.caption)
                                        .foregroundStyle(.orange)
                                }
                                if let title = item.meetingTitle, !title.isEmpty {
                                    Button(title) {
                                        viewModel.openMeetingFromTask(item.meetingId)
                                    }
                                    .buttonStyle(.link)
                                    .font(.caption)
                                }
                            }
                        }
                    }
                    .padding(.vertical, 3)
                }
            }
        }
    }
}

// MARK: - MemoryTabView

struct MemoryTabView: View {
    @ObservedObject var viewModel: HistoryViewModel

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                TextField("О чём мы договаривались с командой по API?", text: $viewModel.chatQuery)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit {
                        Task { await viewModel.askMemory() }
                    }
                Button {
                    Task { await viewModel.askMemory() }
                } label: {
                    Label("Спросить", systemImage: "paperplane.fill")
                }
                .disabled(viewModel.isChatBusy || viewModel.chatQuery.trimmingCharacters(in: .whitespaces).isEmpty)
            }
            .padding(.horizontal, 12)
            .padding(.top, 8)

            if viewModel.isChatBusy {
                HStack {
                    ProgressView()
                        .controlSize(.small)
                    Text("Ищу в памяти созвонов…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding(.horizontal, 12)
            }

            if let errorMessage = viewModel.errorMessage {
                Text(errorMessage)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .padding(.horizontal, 12)
            }

            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    if !viewModel.chatAnswer.isEmpty {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("Ответ")
                                    .font(.headline)
                                Spacer()
                                Button {
                                    let pasteboard = NSPasteboard.general
                                    pasteboard.clearContents()
                                    pasteboard.setString(viewModel.chatAnswer, forType: .string)
                                } label: {
                                    Label("Копировать", systemImage: "doc.on.doc")
                                        .labelStyle(.iconOnly)
                                }
                                .buttonStyle(.borderless)
                            }
                            Text(viewModel.chatAnswer)
                                .font(.body)
                                .textSelection(.enabled)
                        }
                        .padding(12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(RoundedRectangle(cornerRadius: 10).fill(Color.blue.opacity(0.06)))
                    }

                    if !viewModel.chatSources.isEmpty {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Источники")
                                .font(.headline)
                            ForEach(viewModel.chatSources) { source in
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack(spacing: 6) {
                                        Image(systemName: "doc.text.magnifyingglass")
                                            .foregroundStyle(.secondary)
                                        Text(source.displayTitle)
                                            .font(.caption.bold())
                                        if let speaker = source.speaker, !speaker.isEmpty {
                                            Text(speaker)
                                                .font(.caption2)
                                                .foregroundStyle(.secondary)
                                        }
                                        if let startedAt = source.startedAt ?? source.date, !startedAt.isEmpty {
                                            Spacer()
                                            Text(startedAt)
                                                .font(.caption2)
                                                .foregroundStyle(.secondary)
                                                .lineLimit(1)
                                        }
                                    }
                                    if let snippet = source.displaySnippet {
                                        Text(snippet)
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                            .lineLimit(3)
                                    }
                                }
                                .padding(8)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(RoundedRectangle(cornerRadius: 8).fill(Color.gray.opacity(0.08)))
                            }
                        }
                    }

                    if viewModel.chatAnswer.isEmpty && viewModel.chatSources.isEmpty && !viewModel.isChatBusy {
                        Text("Задайте вопрос по прошлым созвонам — например: «О чём мы договаривались по API на прошлой неделе?»")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, alignment: .center)
                            .padding(.top, 30)
                    }
                    if viewModel.chatAnswer.isEmpty && !viewModel.chatSources.isEmpty && !viewModel.isChatBusy {
                        Text("LLM недоступен — показаны найденные фрагменты транскрипта.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(12)
            }
        }
        .navigationTitle("Память созвонов")
    }
}

// MARK: - StatsTabView

struct StatsTabView: View {
    @ObservedObject var viewModel: HistoryViewModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    Text("Аналитика и резервное копирование")
                        .font(.title3.bold())
                    Spacer()
                    Button {
                        Task { await viewModel.loadStats() }
                    } label: {
                        Label("Обновить", systemImage: "arrow.clockwise")
                    }
                    .controlSize(.small)
                }

                if let stats = viewModel.stats {
                    HStack(spacing: 12) {
                        statCard(title: "Встреч / записей", value: "\(stats.totalMeetings)")
                        statCard(title: "Общее время", value: HistoryViewModel.formatDuration(Double(stats.totalDurationSec)))
                        statCard(title: "Задачи (откр. / закр.)", value: "\(stats.openActionItems) / \(stats.doneActionItems)")
                    }

                    VStack(alignment: .leading, spacing: 8) {
                        Text("Баланс речи (Вы / Собеседник)")
                            .font(.headline)
                        HStack {
                            Text("Вы: \(String(format: "%.1f", stats.micSharePct))%")
                                .font(.caption.bold())
                                .foregroundStyle(Color.accentColor)
                            Spacer()
                            Text("Собеседник: \(String(format: "%.1f", stats.systemSharePct))%")
                                .font(.caption.bold())
                                .foregroundStyle(.orange)
                        }
                        GeometryReader { geo in
                            let micWidth = max(0, min(geo.size.width, geo.size.width * CGFloat(stats.micSharePct / 100.0)))
                            HStack(spacing: 0) {
                                Rectangle()
                                    .fill(Color.accentColor)
                                    .frame(width: micWidth)
                                Rectangle()
                                    .fill(Color.orange)
                            }
                            .clipShape(Capsule())
                        }
                        .frame(height: 12)
                    }
                    .padding(12)
                    .background(RoundedRectangle(cornerRadius: 10).fill(Color.gray.opacity(0.08)))
                } else if viewModel.isLoadingStats {
                    ProgressView("Загрузка статистики…")
                }

                VStack(alignment: .leading, spacing: 8) {
                    Text("Локальный бэкап")
                        .font(.headline)
                    Text("Сохраняет callscribe.db и все заметки (.md) в архив ZIP в папке ~/Documents/CallScribe/backups/.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    HStack(spacing: 10) {
                        Button {
                            Task { await viewModel.runBackup() }
                        } label: {
                            Label("Создать резервную копию (.zip)", systemImage: "archivebox")
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(viewModel.isBackingUp)

                        if viewModel.isBackingUp {
                            ProgressView().controlSize(.small)
                        }
                    }
                    if !viewModel.backupMessage.isEmpty {
                        Text(viewModel.backupMessage)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                    }
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 10).fill(Color.gray.opacity(0.08)))
            }
            .padding(16)
        }
    }

    private func statCard(title: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.title2.bold())
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color.gray.opacity(0.08)))
    }
}

// MARK: - HistoryWindowController

final class HistoryWindowController {
    private var window: NSWindow?
    private var viewModel: HistoryViewModel?

    func show(client: BackendClient, initialMeetingID: String? = nil) {
        Task { @MainActor in
            if let window, let vm = viewModel {
                if let initialMeetingID {
                    vm.selectedSection = .all
                    vm.selectMeeting(initialMeetingID)
                }
                window.makeKeyAndOrderFront(nil)
                NSApp.activate(ignoringOtherApps: true)
                return
            }
            let vm = HistoryViewModel(client: client)
            if let initialMeetingID {
                vm.selectedSection = .all
                vm.selectMeeting(initialMeetingID)
            }
            self.viewModel = vm
            let window = NSWindow(
                contentRect: NSRect(x: 0, y: 0, width: 980, height: 640),
                styleMask: [.titled, .closable, .miniaturizable, .resizable],
                backing: .buffered,
                defer: false
            )
            window.title = "CallScribe — Workspace"
            window.isReleasedWhenClosed = false
            window.contentView = NSHostingView(rootView: HistoryView(viewModel: vm))
            window.center()
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            self.window = window
        }
    }
}

// MARK: - Notification.Name

extension Notification.Name {
    static let callScribeMeetingsChanged = Notification.Name("CallScribeMeetingsChanged")
}
