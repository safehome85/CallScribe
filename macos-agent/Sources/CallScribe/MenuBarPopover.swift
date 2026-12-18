import AppKit
import CoreAudio
import SwiftUI

// MARK: - MenuBarViewModel

final class MenuBarViewModel: ObservableObject {
    @Published var statusText = "Инициализация…"
    @Published var isRecording = false
    @Published var isPaused = false
    @Published var isHUDVisible = false
    @Published var hasMicPermission = true
    @Published var hasScreenPermission = true
    @Published var inputDevices: [AudioInputDevice] = []
    @Published var selectedDeviceID: AudioDeviceID?
    @Published var recentMeetings: [MeetingSummary] = []

    func refreshPermissions() {
        hasMicPermission = AudioCaptureManager.microphonePermissionStatus()
        hasScreenPermission = AudioCaptureManager.screenCapturePermissionStatus()
    }

    func refreshDevices(selectedID: AudioDeviceID?) {
        inputDevices = AudioCaptureManager.availableInputDevices()
        selectedDeviceID = selectedID
    }
}

// MARK: - MenuBarActions

struct MenuBarActions {
    var onStartDictaphone: () -> Void = {}
    var onStartCall: () -> Void = {}
    var onTogglePause: () -> Void = {}
    var onStop: () -> Void = {}
    var onToggleHUD: () -> Void = {}
    var onSelectDevice: (AudioDeviceID?) -> Void = { _ in }
    var onOpenHistory: (String?) -> Void = { _ in }
    var onOpenSettings: () -> Void = {}
    var onRequestPermissions: () -> Void = {}
    var onQuit: () -> Void = {}
}

// MARK: - MenuBarPopoverView

struct MenuBarPopoverView: View {
    @ObservedObject var viewModel: MenuBarViewModel
    let actions: MenuBarActions

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            headerRow
            if !viewModel.hasMicPermission || !viewModel.hasScreenPermission {
                permissionsCard
            }
            if viewModel.isRecording {
                activeRecordingCard
            } else {
                startActionsGrid
            }
            micPickerRow
            if !viewModel.recentMeetings.isEmpty {
                recentSection
            }
            Divider().opacity(0.4)
            footerRow
        }
        .padding(14)
        .frame(width: 340)
        .background(VisualEffectBackground(material: .popover, blendingMode: .behindWindow))
    }

    private var headerRow: some View {
        HStack(spacing: 10) {
            ZStack {
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [Color(red: 0.12, green: 0.48, blue: 0.85), Color(red: 0.20, green: 0.78, blue: 0.86)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .frame(width: 30, height: 30)
                Image(systemName: "waveform")
                    .font(.system(size: 14, weight: .bold))
                    .foregroundStyle(.white)
            }
            VStack(alignment: .leading, spacing: 1) {
                Text("CallScribe")
                    .font(.headline)
                Text(viewModel.statusText)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Spacer()
            Button {
                actions.onOpenSettings()
            } label: {
                Image(systemName: "gearshape")
                    .font(.system(size: 14))
                    .foregroundStyle(.secondary)
                    .frame(width: 26, height: 26)
            }
            .buttonStyle(.plain)
            .help("Настройки (⌘,)")
        }
    }

    private var permissionsCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "exclamationmark.shield.fill")
                    .foregroundStyle(.orange)
                Text("Требуются разрешения macOS")
                    .font(.caption.bold())
            }
            HStack(spacing: 10) {
                Label(
                    "Микрофон",
                    systemImage: viewModel.hasMicPermission ? "checkmark.circle.fill" : "xmark.circle.fill"
                )
                .font(.caption2)
                .foregroundStyle(viewModel.hasMicPermission ? .green : .red)

                Label(
                    "Системный звук",
                    systemImage: viewModel.hasScreenPermission ? "checkmark.circle.fill" : "xmark.circle.fill"
                )
                .font(.caption2)
                .foregroundStyle(viewModel.hasScreenPermission ? .green : .orange)
            }
            Button("Проверить / Выдать доступ") {
                actions.onRequestPermissions()
            }
            .controlSize(.small)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color.orange.opacity(0.12)))
    }

    private var startActionsGrid: some View {
        HStack(spacing: 10) {
            Button {
                actions.onStartDictaphone()
            } label: {
                VStack(alignment: .leading, spacing: 6) {
                    Image(systemName: "mic.fill")
                        .font(.title3)
                        .foregroundStyle(.white)
                    Text("Диктофон")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.white)
                    Text("Только микрофон")
                        .font(.caption2)
                        .foregroundStyle(.white.opacity(0.8))
                }
                .padding(11)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(
                            LinearGradient(
                                colors: [Color.accentColor, Color.blue.opacity(0.85)],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                )
            }
            .buttonStyle(.plain)

            Button {
                actions.onStartCall()
            } label: {
                VStack(alignment: .leading, spacing: 6) {
                    Image(systemName: "waveform.and.mic")
                        .font(.title3)
                        .foregroundStyle(Color.orange)
                    Text("Созвон")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.primary)
                    Text("Вы + Собеседник ⌥⇧R")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                .padding(11)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(Color(nsColor: .controlBackgroundColor).opacity(0.75))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(Color.primary.opacity(0.10), lineWidth: 1)
                )
            }
            .buttonStyle(.plain)
        }
    }

    private var activeRecordingCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Circle()
                    .fill(viewModel.isPaused ? Color.yellow : Color.red)
                    .frame(width: 8, height: 8)
                Text(viewModel.isPaused ? "Запись на паузе" : "Идёт запись")
                    .font(.subheadline.weight(.semibold))
                Spacer()
                Button(viewModel.isHUDVisible ? "Скрыть HUD" : "Показать HUD") {
                    actions.onToggleHUD()
                }
                .controlSize(.mini)
            }
            HStack(spacing: 8) {
                Button {
                    actions.onTogglePause()
                } label: {
                    Label(
                        viewModel.isPaused ? "Продолжить" : "Пауза",
                        systemImage: viewModel.isPaused ? "play.fill" : "pause.fill"
                    )
                    .frame(maxWidth: .infinity)
                }
                .controlSize(.small)

                Button(role: .destructive) {
                    actions.onStop()
                } label: {
                    Label("Стоп", systemImage: "stop.fill")
                        .frame(maxWidth: .infinity)
                }
                .controlSize(.small)
            }
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 12).fill(Color.red.opacity(0.09)))
    }

    private var micPickerRow: some View {
        HStack(spacing: 8) {
            Image(systemName: "mic")
                .font(.caption)
                .foregroundStyle(.secondary)
            Picker(
                "Микрофон",
                selection: Binding(
                    get: { viewModel.selectedDeviceID ?? 0 },
                    set: { newVal in
                        actions.onSelectDevice(newVal == 0 ? nil : newVal)
                    }
                )
            ) {
                Text("Системный (по умолчанию)").tag(AudioDeviceID(0))
                ForEach(viewModel.inputDevices) { device in
                    Text(device.name).tag(device.id)
                }
            }
            .labelsHidden()
            .controlSize(.small)
        }
    }

    private var recentSection: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text("Недавние записи")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.secondary)
            ForEach(viewModel.recentMeetings.prefix(3)) { meeting in
                Button {
                    actions.onOpenHistory(meeting.id)
                } label: {
                    HStack(spacing: 8) {
                        Image(systemName: meeting.appSource == "dictaphone" ? "mic.circle" : "waveform.circle")
                            .foregroundStyle(meeting.appSource == "dictaphone" ? Color.accentColor : Color.orange)
                        Text(meeting.displayTitle)
                            .font(.caption)
                            .lineLimit(1)
                        Spacer()
                        if let dur = meeting.durationSec {
                            Text(HistoryViewModel.formatDuration(dur))
                                .font(.caption2.monospaced())
                                .foregroundStyle(.secondary)
                        }
                    }
                    .padding(.vertical, 4)
                    .padding(.horizontal, 6)
                    .background(RoundedRectangle(cornerRadius: 6).fill(Color.primary.opacity(0.04)))
                }
                .buttonStyle(.plain)
            }
        }
    }

    private var footerRow: some View {
        HStack {
            Button {
                actions.onOpenHistory(nil)
            } label: {
                Label("Открыть Workspace", systemImage: "macwindow")
            }
            .controlSize(.small)

            Spacer()

            Button {
                actions.onToggleHUD()
            } label: {
                Image(systemName: viewModel.isHUDVisible ? "rectangle.inset.filled" : "rectangle")
            }
            .controlSize(.small)
            .help(viewModel.isHUDVisible ? "Скрыть HUD" : "Показать HUD")

            Button("Выйти") {
                actions.onQuit()
            }
            .controlSize(.small)
        }
    }
}
