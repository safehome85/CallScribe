import AppKit
import SwiftUI

// MARK: - SettingsViewModel

@MainActor
final class SettingsViewModel: ObservableObject {
    @Published var dataDir = "~/Documents/CallScribe"
    @Published var retentionDays = 30
    @Published var whisperModel = "mlx-community/whisper-large-v3-turbo"
    @Published var whisperLanguage = "auto"
    @Published var initialPrompt = ""
    @Published var sttProvider = "local"
    @Published var parakeetModel = "mlx-community/parakeet-tdt-0.6b-v3"
    @Published var groqSttModel = "whisper-large-v3"
    @Published var groqApiKeyMasked = ""
    @Published var newGroqApiKey = ""
    @Published var smallBaseUrl = "https://ai.skiftrade.kz/v1"
    @Published var smallPrimaryModel = "vllm/deepseek-latest"
    @Published var smallFallbackModel = "vllm/glm-latest"
    @Published var apiKeyMasked = ""
    @Published var newApiKey = ""
    @Published var autoDetectCalls = true

    @Published var isLoading = false
    @Published var isSaving = false
    @Published var statusMessage = ""

    private let client: BackendClient
    private let processManager: BackendProcessManager
    private let onCallDetectorChanged: (Bool) -> Void

    nonisolated static let autoDetectKey = "callscribe.callDetectorEnabled"

    init(
        client: BackendClient,
        processManager: BackendProcessManager,
        onCallDetectorChanged: @escaping (Bool) -> Void
    ) {
        self.client = client
        self.processManager = processManager
        self.onCallDetectorChanged = onCallDetectorChanged
        if UserDefaults.standard.object(forKey: Self.autoDetectKey) != nil {
            self.autoDetectCalls = UserDefaults.standard.bool(forKey: Self.autoDetectKey)
        }
    }

    func load() async {
        isLoading = true
        statusMessage = ""
        defer { isLoading = false }
        let ready = await processManager.ensureRunning()
        guard ready else {
            statusMessage = "Бэкенд недоступен — запустите запись или проверьте uv."
            return
        }
        do {
            let dto = try await client.getSettings()
            dataDir = dto.callscribeDataDir
            retentionDays = dto.audioRetentionDays
            whisperModel = dto.whisperModel
            whisperLanguage = dto.whisperLanguage ?? "auto"
            initialPrompt = dto.whisperInitialPrompt
            sttProvider = dto.sttProvider ?? "local"
            parakeetModel = dto.parakeetModel ?? "mlx-community/parakeet-tdt-0.6b-v3"
            groqSttModel = dto.groqSttModel ?? "whisper-large-v3"
            groqApiKeyMasked = (dto.groqApiKeyConfigured == true) ? (dto.groqApiKeyMasked ?? "") : "Не задан"
            smallBaseUrl = dto.smallBaseUrl
            smallPrimaryModel = dto.smallPrimaryModel
            smallFallbackModel = dto.smallFallbackModel
            apiKeyMasked = dto.smallApiKeyConfigured ? dto.smallApiKeyMasked : "Не задан"
        } catch {
            statusMessage = "Ошибка загрузки: \(error.localizedDescription)"
        }
    }

    func save() async {
        isSaving = true
        statusMessage = ""
        defer { isSaving = false }

        UserDefaults.standard.set(autoDetectCalls, forKey: Self.autoDetectKey)
        onCallDetectorChanged(autoDetectCalls)

        let ready = await processManager.ensureRunning()
        guard ready else {
            statusMessage = "Бэкенд недоступен."
            return
        }
        do {
            let payload = UpdateSettingsDTO(
                callscribeDataDir: dataDir,
                audioRetentionDays: retentionDays,
                whisperModel: whisperModel,
                whisperLanguage: whisperLanguage,
                whisperInitialPrompt: initialPrompt,
                sttProvider: sttProvider,
                parakeetModel: parakeetModel,
                groqSttModel: groqSttModel,
                groqApiKey: newGroqApiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : newGroqApiKey,
                smallBaseUrl: smallBaseUrl,
                smallPrimaryModel: smallPrimaryModel,
                smallFallbackModel: smallFallbackModel,
                smallApiKey: newApiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : newApiKey
            )
            let updated = try await client.updateSettings(payload)
            apiKeyMasked = updated.smallApiKeyConfigured ? updated.smallApiKeyMasked : "Не задан"
            newApiKey = ""
            groqApiKeyMasked = (updated.groqApiKeyConfigured == true) ? (updated.groqApiKeyMasked ?? "") : "Не задан"
            newGroqApiKey = ""
            statusMessage = "Настройки сохранены в .env и применены."
        } catch {
            statusMessage = "Ошибка сохранения: \(error.localizedDescription)"
        }
    }

    func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = "Выбрать папку"
        if panel.runModal() == .OK, let url = panel.url {
            dataDir = url.path
        }
    }
}

// MARK: - SettingsView

struct SettingsView: View {
    @ObservedObject var viewModel: SettingsViewModel

    var body: some View {
        VStack(spacing: 0) {
            TabView {
                generalTab
                    .tabItem {
                        Label("Общие", systemImage: "gearshape")
                    }
                transcriptionTab
                    .tabItem {
                        Label("Транскрибация", systemImage: "waveform")
                    }
                aiTab
                    .tabItem {
                        Label("ИИ и ключи", systemImage: "sparkles")
                    }
            }
            .padding(16)

            Divider()

            HStack {
                if !viewModel.statusMessage.isEmpty {
                    Text(viewModel.statusMessage)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer()
                if viewModel.isLoading || viewModel.isSaving {
                    ProgressView().controlSize(.small)
                }
                Button("Сохранить") {
                    Task { await viewModel.save() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.isSaving)
            }
            .padding(12)
        }
        .frame(width: 540, height: 360)
        .task {
            await viewModel.load()
        }
    }

    private var generalTab: some View {
        Form {
            HStack {
                TextField("Папка экспорта (.md и БД):", text: $viewModel.dataDir)
                    .textFieldStyle(.roundedBorder)
                Button("Обзор…") {
                    viewModel.chooseFolder()
                }
            }
            Picker("Хранение аудио (.m4a):", selection: $viewModel.retentionDays) {
                Text("Удалять сразу (0 дней)").tag(0)
                Text("7 дней").tag(7)
                Text("30 дней").tag(30)
                Text("90 дней").tag(90)
                Text("Хранить всегда (-1)").tag(-1)
            }
            Toggle("Авто-детект созвонов (Zoom, Telegram, Teams, Slack)", isOn: $viewModel.autoDetectCalls)
            Text("Глобальный хоткей старт/стоп: ⌥⇧R (Option + Shift + R)")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    private var transcriptionTab: some View {
        Form {
            Picker("Движок STT:", selection: $viewModel.sttProvider) {
                Text("Parakeet TDT v3 (Быстрый, без галлюцинаций)").tag("parakeet")
                Text("Локально (mlx-whisper)").tag("local")
                Text("Groq Cloud (Whisper Large)").tag("groq")
            }
            if viewModel.sttProvider == "groq" {
                Picker("Модель Groq:", selection: $viewModel.groqSttModel) {
                    Text("whisper-large-v3").tag("whisper-large-v3")
                    Text("whisper-large-v3-turbo").tag("whisper-large-v3-turbo")
                }
                HStack {
                    Text("Ключ Groq:")
                    Spacer()
                    Text(viewModel.groqApiKeyMasked.isEmpty ? "Не задан" : viewModel.groqApiKeyMasked)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                }
                SecureField("Новый GROQ_API_KEY (оставьте пустым, чтобы не менять):", text: $viewModel.newGroqApiKey)
                    .textFieldStyle(.roundedBorder)
            } else if viewModel.sttProvider == "parakeet" {
                TextField("Модель Parakeet (MLX):", text: $viewModel.parakeetModel)
                    .textFieldStyle(.roundedBorder)
            } else {
                TextField("Модель Whisper (MLX):", text: $viewModel.whisperModel)
                    .textFieldStyle(.roundedBorder)
            }
            Picker("Язык распознавания:", selection: $viewModel.whisperLanguage) {
                Text("Авто (ru / kk / en)").tag("auto")
                Text("Русский (ru)").tag("ru")
                Text("Қазақша (kk)").tag("kk")
                Text("English (en)").tag("en")
            }
            VStack(alignment: .leading, spacing: 4) {
                Text("Словарь терминов и имён (initial_prompt):")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                TextEditor(text: $viewModel.initialPrompt)
                    .font(.body)
                    .frame(height: 80)
                    .border(Color.gray.opacity(0.25))
            }
            Text("При сбое Groq STT автоматически переключается на локальный mlx-whisper.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    private var aiTab: some View {
        Form {
            HStack {
                Text("Текущий ключ:")
                Spacer()
                Text(viewModel.apiKeyMasked.isEmpty ? "Не задан" : viewModel.apiKeyMasked)
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
            }
            SecureField("Новый SMALL_API_KEY (оставьте пустым, чтобы не менять):", text: $viewModel.newApiKey)
                .textFieldStyle(.roundedBorder)
            TextField("Base URL:", text: $viewModel.smallBaseUrl)
                .textFieldStyle(.roundedBorder)
            TextField("Primary модель:", text: $viewModel.smallPrimaryModel)
                .textFieldStyle(.roundedBorder)
            TextField("Fallback модель:", text: $viewModel.smallFallbackModel)
                .textFieldStyle(.roundedBorder)
        }
    }
}

// MARK: - SettingsWindowController

final class SettingsWindowController {
    private var window: NSWindow?

    @MainActor
    func show(
        client: BackendClient,
        processManager: BackendProcessManager,
        onCallDetectorChanged: @escaping (Bool) -> Void
    ) {
        if let window {
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }
        let vm = SettingsViewModel(
            client: client,
            processManager: processManager,
            onCallDetectorChanged: onCallDetectorChanged
        )
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 540, height: 360),
            styleMask: [.titled, .closable],
            backing: .buffered,
            defer: false
        )
        window.title = "CallScribe — Настройки"
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(rootView: SettingsView(viewModel: vm))
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        self.window = window
    }
}
