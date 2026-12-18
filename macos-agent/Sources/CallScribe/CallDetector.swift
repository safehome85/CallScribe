import AppKit
import CoreAudio
import Foundation

// MARK: - CallDetectorDelegate

protocol CallDetectorDelegate: AnyObject {
    /// Вызывается на main-очереди, когда созвон устойчиво обнаружен.
    func callDetector(_ detector: CallDetector, didDetectCall appSource: String)
}

// MARK: - CallDetector

/// Отслеживает запущенные приложения-«созвоны» и активность микрофона.
/// После устойчивых срабатываний (дебаунс) сообщает делегату о созвоне,
/// если запись ещё не идёт.
final class CallDetector {
    struct AppRule {
        let bundleID: String
        let appSource: String
        let displayName: String
    }

    static let knownApps: [AppRule] = [
        AppRule(bundleID: "zoom.us", appSource: "zoom", displayName: "Zoom"),
        AppRule(bundleID: "us.zoom.xos", appSource: "zoom", displayName: "Zoom"),
        AppRule(bundleID: "ru.keepcoder.Telegram", appSource: "telegram", displayName: "Telegram"),
        AppRule(bundleID: "com.microsoft.teams2", appSource: "teams", displayName: "Microsoft Teams"),
        AppRule(bundleID: "com.tinyspeck.slackmacgap", appSource: "slack", displayName: "Slack"),
    ]

    /// Заголовок ненавязчивого уведомления/подсказки при обнаружении созвона.
    static let callDetectedTitle = "Обнаружен созвон — Записать?"

    weak var delegate: CallDetectorDelegate?
    /// true, пока идёт запись — тогда промпты не показываются.
    var isRecording = false
    var isEnabled = true
    var promptCooldown: TimeInterval = 15 * 60
    var requiredHits = 2
    var pollInterval: TimeInterval = 2.0

    private var timer: Timer?
    private var hitCount = 0
    private var lastPromptDate: Date?

    func startMonitoring() {
        guard timer == nil else { return }
        let timer = Timer.scheduledTimer(withTimeInterval: pollInterval, repeats: true) { [weak self] _ in
            self?.poll()
        }
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
    }

    func stopMonitoring() {
        timer?.invalidate()
        timer = nil
        hitCount = 0
    }

    deinit {
        timer?.invalidate()
    }

    /// Ручной сброс после старта/остановки записи.
    func reset() {
        hitCount = 0
    }

    // MARK: Polling

    private func poll() {
        guard isEnabled, !isRecording else {
            hitCount = 0
            return
        }
        let activity = detectCallActivity()
        if activity.isActive {
            hitCount += 1
        } else {
            hitCount = 0
        }
        guard hitCount >= requiredHits, canPrompt() else { return }

        lastPromptDate = Date()
        hitCount = 0
        let appSource = activity.appSource
        DispatchQueue.main.async { [weak self] in
            guard let self, !self.isRecording else { return }
            self.delegate?.callDetector(self, didDetectCall: appSource)
        }
    }

    private func canPrompt() -> Bool {
        guard let lastPromptDate else { return true }
        return Date().timeIntervalSince(lastPromptDate) >= promptCooldown
    }

    // MARK: Detection

    /// Сигнал созвона: занятый микрофон (любое приложение, включая браузерный Meet)
    /// либо известное приложение-«созвон» на переднем плане.
    /// Просто запущенный в фоне Telegram/Slack/Zoom созвоном не считается.
    private func detectCallActivity() -> (isActive: Bool, appSource: String) {
        if Self.isMicrophoneBusy() {
            // Атрибуция источника по известным запущенным приложениям.
            for application in NSWorkspace.shared.runningApplications
            where application.activationPolicy == .regular {
                guard let bundleID = application.bundleIdentifier else { continue }
                if let rule = Self.knownApps.first(where: { $0.bundleID == bundleID }) {
                    return (true, rule.appSource)
                }
            }
            return (true, "unknown_call")
        }
        if let frontmost = NSWorkspace.shared.frontmostApplication,
           let bundleID = frontmost.bundleIdentifier,
           let rule = Self.knownApps.first(where: { $0.bundleID == bundleID }) {
            return (true, rule.appSource)
        }
        return (false, "manual")
    }

    /// Проверяет через CoreAudio, используется ли микрофон каким-либо процессом
    /// (kAudioDevicePropertyDeviceIsRunningSomewhere) — покрывает звонки в браузере.
    static func isMicrophoneBusy() -> Bool {
        var deviceID = AudioDeviceID(0)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultInputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let status = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &address,
            0,
            nil,
            &size,
            &deviceID
        )
        guard status == noErr, deviceID != 0 else { return false }

        var running: UInt32 = 0
        var runningSize = UInt32(MemoryLayout<UInt32>.size)
        var runningAddress = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyDeviceIsRunningSomewhere,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let runningStatus = AudioObjectGetPropertyData(
            deviceID,
            &runningAddress,
            0,
            nil,
            &runningSize,
            &running
        )
        return runningStatus == noErr && running != 0
    }
}
