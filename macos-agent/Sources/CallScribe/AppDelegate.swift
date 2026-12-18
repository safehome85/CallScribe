import AppKit
import CoreAudio
import SwiftUI
import UserNotifications

// MARK: - AppDelegate

final class AppDelegate: NSObject, NSApplicationDelegate, CallDetectorDelegate, UNUserNotificationCenterDelegate {
    let client = BackendClient()
    let processManager = BackendProcessManager()
    let audioManager = AudioCaptureManager()
    let callDetector = CallDetector()
    let hotkeyManager = HotkeyManager()
    let hudViewModel = HUDViewModel()
    let menuBarViewModel = MenuBarViewModel()
    let historyWindowController = HistoryWindowController()
    let settingsWindowController = SettingsWindowController()

    private var statusItem: NSStatusItem?
    private var popover: NSPopover?
    private var audioSocket: AudioSocket?
    private var currentMeetingID: String?
    private(set) var isRecording = false
    private var isStarting = false
    private var isStopping = false
    private var lastDetectedAppSource = "manual"
    private var lastSoundDate = Date()
    private var wasAutoPaused = false
    private var silenceTimer: Timer?
    private var proactiveTimer: Timer?
    private var hasNewSegmentsForHint = false
    private let autoPauseSilenceSeconds: TimeInterval = 120

    /// Потокобезопасная ссылка на сокет: читается из аудио-потоков (onChunk).
    private let socketBox = LockedValueBox<AudioSocket>()

    private lazy var hudPanel = FloatingHUDPanel(
        viewModel: hudViewModel,
        actions: HUDActions(
            onStartDictaphone: { [weak self] in
                guard let self else { return }
                self.startDictaphone()
            },
            onStartCall: { [weak self] in
                guard let self else { return }
                self.toggleRecording()
            },
            onMissed: { [weak self] in
                guard let self else { return }
                Task { @MainActor in self.runLiveAsk(mode: LiveAskMode.missed, prompt: nil) }
            },
            onSuggest: { [weak self] in
                guard let self else { return }
                Task { @MainActor in self.runLiveAsk(mode: LiveAskMode.suggest, prompt: nil) }
            },
            onCustom: { [weak self] question in
                guard let self else { return }
                Task { @MainActor in self.runLiveAsk(mode: LiveAskMode.custom, prompt: question) }
            },
            onTogglePause: { [weak self] in
                guard let self else { return }
                self.togglePause()
            },
            onStop: { [weak self] in
                guard let self else { return }
                Task { @MainActor in await self.performStop() }
            }
        )
    )

    // MARK: Lifecycle

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)

        callDetectorSetup()
        hotkeySetup()
        audioSetup()
        notificationsSetup()
        statusItemSetup()

        // Автозапуск бэкенда и фоновый прогрев Whisper при старте приложения.
        Task { @MainActor in
            updateStatusLine("Запуск бэкенда…")
            let ready = await processManager.ensureRunning()
            guard ready else {
                updateStatusLine("Бэкенд не запущен — запустится при записи")
                return
            }
            if let initialHealth = try? await client.health(), initialHealth.whisperLoaded == true {
                let ramText = initialHealth.memoryMb.map { " (RAM: \(Int($0)) МБ)" } ?? ""
                updateStatusLine("Готов к записи\(ramText)")
                return
            }
            updateStatusLine("Прогрев Whisper…")
            try? await client.warmupSTT()
            if let h = try? await client.health() {
                let ramText = h.memoryMb.map { " (RAM: \(Int($0)) МБ)" } ?? ""
                updateStatusLine("Готов к записи\(ramText)")
            } else {
                updateStatusLine("Готов к записи")
            }
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        stopRecordingTimers()
        callDetectorTeardown()
        hotkeyManager.uninstall()
        audioManager.stopObservingDeviceChanges()
        socketBox.set(nil)
        let meetingID = currentMeetingID
        let wasRecording = isRecording
        audioManager.stop()
        audioSocket?.close()
        audioSocket = nil
        // Best-effort: корректно завершаем встречу на бэкенде, если она шла.
        if wasRecording, let meetingID {
            let semaphore = DispatchSemaphore(value: 0)
            let client = self.client
            Task {
                _ = try? await client.stopMeeting(meetingID)
                semaphore.signal()
            }
            _ = semaphore.wait(timeout: .now() + 5)
        }
        processManager.terminate()
    }

    // MARK: Setup

    private func callDetectorSetup() {
        callDetector.delegate = self
        if UserDefaults.standard.object(forKey: SettingsViewModel.autoDetectKey) != nil {
            callDetector.isEnabled = UserDefaults.standard.bool(forKey: SettingsViewModel.autoDetectKey)
        }
        callDetector.startMonitoring()
    }

    private func callDetectorTeardown() {
        callDetector.stopMonitoring()
    }

    private func hotkeySetup() {
        hotkeyManager.onToggle = { [weak self] in
            self?.toggleRecording()
        }
        hotkeyManager.onInstallError = { [weak self] message in
            self?.showNotification(title: "CallScribe — хоткей", body: message, category: nil)
        }
        hotkeyManager.install()
    }

    private func audioSetup() {
        // Замыкание вызывается из аудио-потоков: захватываем конкретный сокет
        // через потокобезопасный контейнер, а не свойство AppDelegate.
        audioManager.onChunk = { [socketBox] channel, pcmData in
            socketBox.get()?.send(channel: channel.rawValue, pcmData: pcmData)
        }
        audioManager.onMicLevel = { [weak self] level in
            guard let self else { return }
            self.hudViewModel.updateMicLevel(level)
            if level > 0.03 {
                self.lastSoundDate = Date()
                if self.wasAutoPaused, level > 0.08, self.isRecording, self.audioManager.isPaused {
                    self.wasAutoPaused = false
                    self.togglePause(auto: true)
                }
            }
        }
        audioManager.onSystemLevel = { [weak self] level in
            guard let self else { return }
            self.hudViewModel.updateSystemLevel(level)
            if level > 0.03 {
                self.lastSoundDate = Date()
                if self.wasAutoPaused, level > 0.08, self.isRecording, self.audioManager.isPaused {
                    self.wasAutoPaused = false
                    self.togglePause(auto: true)
                }
            }
        }
        audioManager.onInputDevicesChanged = { [weak self] in
            self?.rebuildMenu()
        }
        audioManager.startObservingDeviceChanges()
    }

    /// UNUserNotificationCenter требует настоящий .app-бандл с bundle identifier.
    /// При запуске голого SwiftPM-бинарника уведомления заменяются статусом в меню-баре.
    private var isBundledApp: Bool {
        Bundle.main.bundleIdentifier != nil
    }

    private func notificationsSetup() {
        guard isBundledApp else { return }
        let center = UNUserNotificationCenter.current()
        center.delegate = self
        let recordAction = UNNotificationAction(identifier: "START_RECORDING", title: "Записать", options: [])
        let category = UNNotificationCategory(
            identifier: Self.callCategory,
            actions: [recordAction],
            intentIdentifiers: [],
            options: []
        )
        center.setNotificationCategories([category])
        Task {
            _ = try? await center.requestAuthorization(options: [.alert])
        }
    }

    private func statusItemSetup() {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let button = item.button {
            button.image = NSImage(systemSymbolName: "waveform.circle", accessibilityDescription: "CallScribe")
            button.image?.isTemplate = true
            button.toolTip = "CallScribe"
            button.action = #selector(togglePopoverAction(_:))
            button.target = self
        }
        statusItem = item

        let actions = MenuBarActions(
            onStartDictaphone: { [weak self] in
                self?.closePopover()
                self?.startDictaphone()
            },
            onStartCall: { [weak self] in
                self?.closePopover()
                self?.toggleRecording()
            },
            onTogglePause: { [weak self] in
                self?.togglePause()
            },
            onStop: { [weak self] in
                guard let self else { return }
                Task { @MainActor in await self.performStop() }
            },
            onToggleHUD: { [weak self] in
                self?.closePopover()
                self?.toggleHUDAction()
            },
            onSelectDevice: { [weak self] deviceID in
                self?.audioManager.setSelectedInputDevice(deviceID)
                Task { @MainActor in
                    self?.menuBarViewModel.refreshDevices(selectedID: deviceID)
                }
            },
            onOpenHistory: { [weak self] meetingID in
                self?.closePopover()
                self?.historyWindowController.show(client: self!.client, initialMeetingID: meetingID)
            },
            onOpenSettings: { [weak self] in
                self?.closePopover()
                self?.showSettingsAction()
            },
            onRequestPermissions: { [weak self] in
                guard let self else { return }
                Task { @MainActor in
                    _ = await self.audioManager.requestPermissions()
                    self.menuBarViewModel.refreshPermissions()
                }
            },
            onQuit: { [weak self] in
                self?.quitAction()
            }
        )
        let pop = NSPopover()
        pop.behavior = .transient
        pop.animates = true
        pop.contentViewController = NSHostingController(
            rootView: MenuBarPopoverView(viewModel: menuBarViewModel, actions: actions)
        )
        popover = pop
        rebuildMenu()
    }

    @objc private func togglePopoverAction(_ sender: AnyObject?) {
        guard let button = statusItem?.button, let popover else { return }
        if popover.isShown {
            popover.performClose(sender)
        } else {
            Task { @MainActor in
                menuBarViewModel.refreshPermissions()
                menuBarViewModel.refreshDevices(selectedID: audioManager.selectedInputDeviceID)
                menuBarViewModel.isHUDVisible = hudPanel.isVisible
                if let list = try? await client.listMeetings() {
                    menuBarViewModel.recentMeetings = Array(list.prefix(3))
                }
            }
            popover.show(relativeTo: button.bounds, of: button, preferredEdge: .minY)
            NSApp.activate(ignoringOtherApps: true)
        }
    }

    private func closePopover() {
        popover?.performClose(nil)
    }

    // MARK: Status Item menu

    private func statusLineTitle() -> String {
        if isRecording {
            return audioManager.isPaused ? "❚❚ Запись на паузе" : "● Идёт запись"
        }
        return hudViewModel.statusText.isEmpty ? "CallScribe: ожидание" : hudViewModel.statusText
    }

    private func rebuildMenu() {
        Task { @MainActor in
            menuBarViewModel.statusText = statusLineTitle()
            menuBarViewModel.isRecording = isRecording
            menuBarViewModel.isPaused = audioManager.isPaused
            menuBarViewModel.isHUDVisible = hudPanel.isVisible
            menuBarViewModel.refreshDevices(selectedID: audioManager.selectedInputDeviceID)
        }
        updateStatusBarButton()
    }

    private func updateStatusBarButton() {
        guard let button = statusItem?.button else { return }
        let symbolName = isRecording ? "record.circle.fill" : "waveform.circle"
        button.image = NSImage(systemSymbolName: symbolName, accessibilityDescription: "CallScribe")
        button.image?.isTemplate = true
    }

    private func updateStatusLine(_ text: String) {
        hudViewModel.statusText = text
        rebuildMenu()
    }

    // MARK: Recording control

    func startDictaphone() {
        Task { @MainActor in
            guard !isRecording, !isStarting, !isStopping else { return }
            await performStart(appSource: "dictaphone", captureMode: .dictaphone)
        }
    }

    func togglePause(auto: Bool = false) {
        Task { @MainActor in
            guard isRecording, !isStarting, !isStopping, let meetingID = currentMeetingID else { return }
            let nextPaused = !audioManager.isPaused
            audioManager.setPaused(nextPaused)
            if nextPaused {
                wasAutoPaused = auto
                if let start = hudViewModel.recordingStartDate {
                    hudViewModel.accumulatedDuration += max(0, Date().timeIntervalSince(start))
                    hudViewModel.recordingStartDate = nil
                }
                hudViewModel.isPaused = true
                updateStatusLine(auto ? "❚❚ Авто-пауза (тишина)" : "❚❚ На паузе")
                try? await client.pauseMeeting(meetingID)
            } else {
                wasAutoPaused = false
                lastSoundDate = Date()
                hudViewModel.recordingStartDate = Date()
                hudViewModel.isPaused = false
                updateStatusLine(hudViewModel.showSystemWave ? "● Идёт запись" : "● Диктофон (микрофон)")
                try? await client.resumeMeeting(meetingID)
            }
        }
    }

    private func startRecordingTimers() {
        stopRecordingTimers()
        lastSoundDate = Date()
        wasAutoPaused = false
        hasNewSegmentsForHint = false

        let sTimer = Timer(timeInterval: 5, repeats: true) { [weak self] _ in
            guard let self else { return }
            if self.isRecording, !self.audioManager.isPaused,
               Date().timeIntervalSince(self.lastSoundDate) >= self.autoPauseSilenceSeconds {
                self.togglePause(auto: true)
            }
        }
        RunLoop.main.add(sTimer, forMode: .common)
        silenceTimer = sTimer

        let pTimer = Timer(timeInterval: 60, repeats: true) { [weak self] _ in
            guard let self else { return }
            Task { @MainActor in
                await self.runProactiveHintIfNeeded()
            }
        }
        RunLoop.main.add(pTimer, forMode: .common)
        proactiveTimer = pTimer
    }

    private func stopRecordingTimers() {
        silenceTimer?.invalidate()
        silenceTimer = nil
        proactiveTimer?.invalidate()
        proactiveTimer = nil
        wasAutoPaused = false
        hasNewSegmentsForHint = false
    }

    @MainActor
    private func runProactiveHintIfNeeded() async {
        guard isRecording, !audioManager.isPaused, hasNewSegmentsForHint,
              !hudViewModel.isAnswerBusy, hudViewModel.answer.isEmpty,
              let meetingID = currentMeetingID else { return }
        hasNewSegmentsForHint = false
        if let response = try? await client.proactiveHint(meetingID),
           let hint = response.hint, !hint.isEmpty {
            guard isRecording, currentMeetingID == meetingID, hudViewModel.answer.isEmpty else { return }
            hudViewModel.answer = "💡 Суфлёр: \(hint)"
        }
    }

    func toggleRecording() {
        Task { @MainActor in
            guard !isStarting, !isStopping else { return }
            if isRecording {
                await performStop()
            } else {
                let source = lastDetectedAppSource == "manual" ? "manual" : lastDetectedAppSource
                await performStart(appSource: source, captureMode: .call)
            }
        }
    }

    @MainActor
    private func performStart(appSource: String, captureMode: AudioCaptureManager.CaptureMode = .call) async {
        guard !isRecording, !isStarting, !isStopping else { return }
        isStarting = true
        defer { isStarting = false }

        updateStatusLine("Подключение к бэкенду…")
        let backendReady = await processManager.ensureRunning()
        guard backendReady else {
            updateStatusLine("Бэкенд недоступен")
            showNotification(
                title: "CallScribe — бэкенд недоступен",
                body: processManager.lastError ?? "Не удалось запустить backend/ (uv run uvicorn app.main:app --port 8765).",
                category: nil
            )
            return
        }

        var startedMeetingID: String?
        do {
            let startResponse = try await client.startMeeting(appSource: appSource, title: nil)
            startedMeetingID = startResponse.meetingId

            updateStatusLine("Запуск захвата звука…")
            let socket = client.makeAudioSocket(meetingID: startResponse.meetingId)
            socket.handlers.onEvent = { [weak self] event in
                DispatchQueue.main.async {
                    self?.handleTranscript(event)
                }
            }
            socket.open()
            audioSocket = socket
            socketBox.set(socket)

            try await audioManager.start(mode: captureMode)

            isRecording = true
            callDetector.isRecording = true
            currentMeetingID = startResponse.meetingId
            startRecordingTimers()

            hudViewModel.clear()
            hudViewModel.isRecording = true
            hudViewModel.recordingStartDate = Date()
            let channels = audioManager.activeChannels
            hudViewModel.showSystemWave = (captureMode == .call && channels.contains(.system))
            hudViewModel.statusText = captureMode == .dictaphone
                ? "Диктофон (только микрофон)"
                : "Запись: \(startResponse.meetingId.prefix(8))…"
            hudPanel.show()

            // Предупреждаем о частичном захвате в режиме созвона (например, нет доступа к системному звуку).
            if captureMode == .call, !channels.contains(.system) {
                hudViewModel.statusText = "Запись: только микрофон (системный звук недоступен)"
            }

            updateStatusLine(captureMode == .dictaphone ? "● Диктофон (микрофон)" : "● Идёт запись")
        } catch {
            socketBox.set(nil)
            audioSocket?.close()
            audioSocket = nil
            audioManager.stop()
            currentMeetingID = nil
            hudViewModel.isRecording = false
            if let startedMeetingID {
                // Не оставляем «висящую» запись в бэкенде, если захват не стартовал.
                _ = try? await client.deleteMeeting(startedMeetingID)
            }
            updateStatusLine("Ошибка запуска записи")
            showNotification(title: "CallScribe — ошибка", body: error.localizedDescription, category: nil)
        }
        rebuildMenu()
    }

    @MainActor
    private func performStop() async {
        guard isRecording, !isStarting, !isStopping else { return }
        isStopping = true
        defer { isStopping = false }
        isRecording = false
        callDetector.isRecording = false
        stopRecordingTimers()
        socketBox.set(nil)
        audioManager.stop()
        audioSocket?.close()
        audioSocket = nil
        hudViewModel.isRecording = false
        hudViewModel.isPaused = false
        hudViewModel.micLevel = 0.0
        hudViewModel.systemLevel = 0.0
        hudViewModel.showSystemWave = false
        hudPanel.hide()

        let meetingID = currentMeetingID
        currentMeetingID = nil
        lastDetectedAppSource = "manual"
        updateStatusLine("Обработка встречи…")
        rebuildMenu()

        if let meetingID {
            do {
                let stopResponse = try await client.stopMeeting(meetingID)
                let status = stopResponse.status ?? "ready"
                if !isRecording {
                    updateStatusLine(status == "ready" || status == "processing" ? "Встреча сохранена" : "Статус: \(status)")
                }
            } catch {
                if !isRecording {
                    updateStatusLine("Ошибка остановки: \(error.localizedDescription)")
                }
            }
            NotificationCenter.default.post(name: .callScribeMeetingsChanged, object: nil)
        }
        rebuildMenu()
    }

    private func handleTranscript(_ event: TranscriptEvent) {
        if event.type == "error" {
            if let message = event.message, !message.isEmpty {
                hudViewModel.statusText = "Ошибка STT: \(message)"
            }
            return
        }
        if event.isFinal {
            hasNewSegmentsForHint = true
        }
        hudViewModel.append(event: event)
    }

    @MainActor
    private func runLiveAsk(mode: String, prompt: String?) {
        guard isRecording, let meetingID = currentMeetingID else {
            hudViewModel.answer = "Нет активной записи."
            return
        }
        guard !hudViewModel.isAnswerBusy else { return }
        hudViewModel.isAnswerBusy = true
        Task { @MainActor in
            defer { hudViewModel.isAnswerBusy = false }
            do {
                let request = LiveAskRequest(mode: mode, prompt: prompt)
                let response = try await client.liveAsk(meetingID, request)
                // Ответ устаревшей сессии не показываем в новом разговоре.
                guard isRecording, currentMeetingID == meetingID else { return }
                hudViewModel.answer = response.answer
            } catch {
                guard isRecording, currentMeetingID == meetingID else { return }
                hudViewModel.answer = "Ошибка: \(error.localizedDescription)"
            }
        }
    }

    // MARK: CallDetectorDelegate

    func callDetector(_ detector: CallDetector, didDetectCall appSource: String) {
        guard !isRecording else { return }
        lastDetectedAppSource = appSource
        let appName = Self.friendlyAppName(for: appSource)
        showNotification(
            title: CallDetector.callDetectedTitle,
            body: "CallScribe заметил активность (\(appName)). Нажмите, чтобы начать запись.",
            category: Self.callCategory
        )
        updateStatusLine("Обнаружен созвон (\(appName)) — ⌥⇧R для записи")
    }

    static func friendlyAppName(for appSource: String) -> String {
        switch appSource {
        case "zoom": return "Zoom"
        case "telegram": return "Telegram"
        case "teams": return "Microsoft Teams"
        case "slack": return "Slack"
        case "meet": return "Google Meet"
        case "dictaphone": return "Диктофон"
        case "unknown_call": return "микрофон активен"
        default: return "звонок"
        }
    }

    // MARK: UNUserNotificationCenterDelegate

    func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        willPresent notification: UNNotification,
        withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void
    ) {
        completionHandler([.banner, .list])
    }

    func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        didReceive response: UNNotificationResponse,
        withCompletionHandler completionHandler: @escaping () -> Void
    ) {
        // Старт записи — только для уведомлений о созвоне, а не для кликов по ошибкам.
        let isCallNotification = response.notification.request.content.categoryIdentifier == Self.callCategory
        let isStartAction = response.actionIdentifier == "START_RECORDING"
            || response.actionIdentifier == UNNotificationDefaultActionIdentifier
        if isCallNotification, isStartAction {
            let appSource = response.notification.request.content.userInfo["appSource"] as? String ?? lastDetectedAppSource
            Task { @MainActor in
                await performStart(appSource: appSource)
            }
        }
        completionHandler()
    }

    // MARK: Notifications

    static let callCategory = "CALL_DETECTED"

    private func showNotification(title: String, body: String, category: String?) {
        guard isBundledApp else {
            // Без .app-бандла системный центр уведомлений недоступен — показываем
            // ненавязчивый статус в меню-баре и обновляем HUD.
            hudViewModel.statusText = "\(title) \(body)"
            rebuildMenu()
            return
        }
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = body
        content.sound = nil
        if let category {
            content.categoryIdentifier = category
        }
        if category == Self.callCategory {
            content.userInfo = ["appSource": lastDetectedAppSource]
        }
        let request = UNNotificationRequest(
            identifier: UUID().uuidString,
            content: content,
            trigger: nil
        )
        UNUserNotificationCenter.current().add(request)
    }

    // MARK: Menu actions

    @objc private func startDictaphoneAction() {
        startDictaphone()
    }

    @objc private func togglePauseAction() {
        togglePause()
    }

    @objc private func selectMicDeviceAction(_ sender: NSMenuItem) {
        if let number = sender.representedObject as? NSNumber {
            audioManager.setSelectedInputDevice(AudioDeviceID(number.uint32Value))
        } else {
            audioManager.setSelectedInputDevice(nil)
        }
        rebuildMenu()
    }

    @objc private func toggleRecordingAction() {
        toggleRecording()
    }

    @objc private func toggleHUDAction() {
        if hudPanel.isVisible {
            hudPanel.hide()
        } else {
            hudPanel.show()
        }
        rebuildMenu()
    }

    @objc private func showHistoryAction() {
        historyWindowController.show(client: client)
    }

    @objc private func showSettingsAction() {
        Task { @MainActor in
            settingsWindowController.show(
                client: client,
                processManager: processManager
            ) { [weak self] enabled in
                self?.callDetector.isEnabled = enabled
            }
        }
    }

    @objc private func quitAction() {
        NSApp.terminate(nil)
    }
}
