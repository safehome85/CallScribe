import AVFoundation
import AudioToolbox
import CoreAudio
import CoreGraphics
import Foundation
import ScreenCaptureKit

// MARK: - AudioInputDevice

struct AudioInputDevice: Equatable, Identifiable {
    let id: AudioDeviceID
    let name: String
}

// MARK: - Resampler

/// Конвертер любого входного аудиоформата в 16 kHz / mono / Int16 (PCM16).
final class Resampler {
    let outputFormat: AVAudioFormat
    private let sourceFormat: AVAudioFormat
    private let converter: AVAudioConverter

    init?(from source: AVAudioFormat) {
        guard let output = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: 16000,
            channels: 1,
            interleaved: true
        ), let converter = AVAudioConverter(from: source, to: output) else { return nil }
        self.sourceFormat = source
        self.outputFormat = output
        self.converter = converter
    }

    /// Возвращает PCM16-байты чанка (interleaved mono Int16, 16 kHz).
    func convert(_ input: AVAudioPCMBuffer) -> Data? {
        guard input.frameLength > 0 else { return nil }
        let ratio = outputFormat.sampleRate / sourceFormat.sampleRate
        let capacity = max(AVAudioFrameCount(Double(input.frameLength) * ratio) + 64, 64)
        guard let output = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: capacity) else { return nil }

        var suppliedInput = false
        var conversionError: NSError?
        let status = converter.convert(to: output, error: &conversionError) { _, inputStatus in
            if suppliedInput {
                inputStatus.pointee = .noDataNow
                return nil
            }
            suppliedInput = true
            inputStatus.pointee = .haveData
            return input
        }
        guard status == .haveData || status == .inputRanDry,
              conversionError == nil,
              output.frameLength > 0 else { return nil }
        guard let int16Channel = output.int16ChannelData?[0] else { return nil }
        let byteCount = Int(output.frameLength) * MemoryLayout<Int16>.size * Int(outputFormat.channelCount)
        return Data(bytes: int16Channel, count: byteCount)
    }
}

// MARK: - AudioCaptureManager

/// Одновременный захват двух каналов:
/// - `mic` (0x01): микрофон через AVAudioEngine input tap;
/// - `system` (0x02): системный звук через ScreenCaptureKit SCStream (audio-only).
/// Оба канала ресемплятся в 16 kHz mono PCM16 и отдаются через `onChunk`.
///
/// Всё изменяемое состояние пайплайна защищено `stateQueue`;
/// колбэки аудио-потоков входят в него через `sync`.
final class AudioCaptureManager: NSObject {
    enum Channel: UInt8 {
        case mic = 0x01
        case system = 0x02
    }

    enum CaptureMode {
        case call
        case dictaphone
    }

    enum CaptureError: LocalizedError {
        case allPermissionsDenied
        case microphonePermissionDenied
        case engineStartFailed(String)
        case streamSetupFailed(String)

        var errorDescription: String? {
            switch self {
            case .allPermissionsDenied:
                return "Нет доступа к микрофону и записи экрана. Разрешите доступ в Системных настройках."
            case .microphonePermissionDenied:
                return "Нет доступа к микрофону. Разрешите доступ в Системных настройках."
            case let .engineStartFailed(message):
                return "Не удалось запустить захват микрофона: \(message)"
            case let .streamSetupFailed(message):
                return "Не удалось запустить захват системного звука: \(message)"
            }
        }
    }

    /// Вызывается из аудио-очередей с PCM16-чанком канала.
    /// Должен быть установлен один раз до начала записи (потокобезопасное замыкание).
    var onChunk: ((Channel, Data) -> Void)?
    /// Вызывается на main-очереди при изменении набора активных каналов.
    var onActiveChannelsChanged: ((Set<Channel>) -> Void)?
    /// Вызывается на main-очереди с нормализованным уровнем громкости микрофона (0.0...1.0).
    var onMicLevel: ((Double) -> Void)?
    /// Вызывается на main-очереди с нормализованным уровнем системного звука (0.0...1.0).
    var onSystemLevel: ((Double) -> Void)?
    /// Вызывается на main-очереди при подключении/отключении аудиоустройств.
    var onInputDevicesChanged: (() -> Void)?

    private let stateQueue = DispatchQueue(label: "callscribe.capture-state")

    // Состояние, защищённое stateQueue.
    private var activeChannelsStore: Set<Channel> = []
    private var micResampler: Resampler?
    private var systemResampler: Resampler?
    private var systemSourceKey = ""
    private var scStream: SCStream?
    private var isStopping = false
    private var isPausedStore = false
    private var selectedInputDeviceIDStore: AudioDeviceID?
    private var deviceListenerBlock: AudioObjectPropertyListenerBlock?
    private var defaultDeviceListenerBlock: AudioObjectPropertyListenerBlock?

    /// Ошибки последнего запуска по каналам (для UI).
    private(set) var lastChannelErrors: [String] = []

    var activeChannels: Set<Channel> {
        stateQueue.sync { activeChannelsStore }
    }

    var isPaused: Bool {
        stateQueue.sync { isPausedStore }
    }

    var selectedInputDeviceID: AudioDeviceID? {
        stateQueue.sync { selectedInputDeviceIDStore }
    }

    func setSelectedInputDevice(_ deviceID: AudioDeviceID?) {
        stateQueue.sync {
            selectedInputDeviceIDStore = deviceID
        }
    }

    func setPaused(_ paused: Bool) {
        stateQueue.sync {
            isPausedStore = paused
        }
        if paused {
            DispatchQueue.main.async { [weak self] in
                self?.onMicLevel?(0.0)
                self?.onSystemLevel?(0.0)
            }
        }
    }

    /// Возвращает список доступных микрофонов / входных аудиоустройств.
    static func availableInputDevices() -> [AudioInputDevice] {
        var propertyAddress = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var dataSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &propertyAddress, 0, nil, &dataSize) == noErr,
              dataSize > 0 else {
            return []
        }
        let deviceCount = Int(dataSize) / MemoryLayout<AudioDeviceID>.size
        var deviceIDs = [AudioDeviceID](repeating: 0, count: deviceCount)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &propertyAddress, 0, nil, &dataSize, &deviceIDs) == noErr else {
            return []
        }

        var result: [AudioInputDevice] = []
        for id in deviceIDs {
            var inputAddress = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyStreamConfiguration,
                mScope: kAudioDevicePropertyScopeInput,
                mElement: kAudioObjectPropertyElementMain
            )
            var configSize: UInt32 = 0
            guard AudioObjectGetPropertyDataSize(id, &inputAddress, 0, nil, &configSize) == noErr,
                  configSize >= MemoryLayout<AudioBufferList>.size else {
                continue
            }
            let rawBuffer = UnsafeMutableRawPointer.allocate(byteCount: Int(configSize), alignment: MemoryLayout<AudioBufferList>.alignment)
            defer { rawBuffer.deallocate() }
            let bufferList = rawBuffer.assumingMemoryBound(to: AudioBufferList.self)
            guard AudioObjectGetPropertyData(id, &inputAddress, 0, nil, &configSize, bufferList) == noErr else {
                continue
            }
            let buffers = UnsafeMutableAudioBufferListPointer(bufferList)
            let hasInputChannels = buffers.contains { $0.mNumberChannels > 0 }
            guard hasInputChannels else { continue }

            var nameAddress = AudioObjectPropertyAddress(
                mSelector: kAudioObjectPropertyName,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            var cfName: CFString = "" as CFString
            var nameSize = UInt32(MemoryLayout<CFString>.size)
            let nameStatus = withUnsafeMutablePointer(to: &cfName) { pointer in
                AudioObjectGetPropertyData(id, &nameAddress, 0, nil, &nameSize, pointer)
            }
            let name = (nameStatus == noErr) ? (cfName as String) : "Устройство #\(id)"
            result.append(AudioInputDevice(id: id, name: name))
        }
        return result
    }

    func startObservingDeviceChanges() {
        let queue = DispatchQueue.main
        var devicesAddr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            self?.onInputDevicesChanged?()
        }
        deviceListenerBlock = block
        AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &devicesAddr, queue, block)

        var defaultAddr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultInputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let defaultBlock: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            self?.onInputDevicesChanged?()
        }
        defaultDeviceListenerBlock = defaultBlock
        AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &defaultAddr, queue, defaultBlock)
    }

    func stopObservingDeviceChanges() {
        if let block = deviceListenerBlock {
            var devicesAddr = AudioObjectPropertyAddress(
                mSelector: kAudioHardwarePropertyDevices,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            AudioObjectRemovePropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &devicesAddr, DispatchQueue.main, block)
            deviceListenerBlock = nil
        }
        if let block = defaultDeviceListenerBlock {
            var defaultAddr = AudioObjectPropertyAddress(
                mSelector: kAudioHardwarePropertyDefaultInputDevice,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            AudioObjectRemovePropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &defaultAddr, DispatchQueue.main, block)
            defaultDeviceListenerBlock = nil
        }
    }

    private let engine = AVAudioEngine()
    private let scAudioQueue = DispatchQueue(label: "callscribe.sc-audio")

    // MARK: Permissions

    static func microphonePermissionStatus() -> Bool {
        AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
    }

    static func screenCapturePermissionStatus() -> Bool {
        CGPreflightScreenCaptureAccess()
    }

    static func requestMicrophonePermission() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            return true
        case .notDetermined:
            return await AVCaptureDevice.requestAccess(for: .audio)
        default:
            return false
        }
    }

    static func requestScreenCapturePermission() async -> Bool {
        if CGPreflightScreenCaptureAccess() { return true }
        // Показывает системный запрос «Запись экрана и звука».
        _ = CGRequestScreenCaptureAccess()
        if let content = try? await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true) {
            return !content.displays.isEmpty
        }
        return CGPreflightScreenCaptureAccess()
    }

    /// Запрашивает оба разрешения, возвращает фактический доступ.
    func requestPermissions() async -> (mic: Bool, screen: Bool) {
        async let mic = Self.requestMicrophonePermission()
        async let screen = Self.requestScreenCapturePermission()
        return await (mic, screen)
    }

    // MARK: Start / Stop

    /// Запускает доступные каналы в выбранном режиме (`call` или `dictaphone`).
    /// Бросает ошибку, если ни один канал не удалось запустить.
    func start(mode: CaptureMode = .call) async throws {
        lastChannelErrors = []

        if mode == .dictaphone {
            let micAllowed = await Self.requestMicrophonePermission()
            guard micAllowed else {
                throw CaptureError.microphonePermissionDenied
            }
            do {
                try startMicrophone()
            } catch {
                lastChannelErrors.append("микрофон: \(error.localizedDescription)")
                throw CaptureError.streamSetupFailed("микрофон: \(error.localizedDescription)")
            }
            guard !activeChannels.isEmpty else {
                throw CaptureError.streamSetupFailed("канал микрофона не активен")
            }
            return
        }

        let permissions = await requestPermissions()
        guard permissions.mic || permissions.screen else {
            throw CaptureError.allPermissionsDenied
        }

        if permissions.mic {
            do {
                try startMicrophone()
            } catch {
                lastChannelErrors.append("микрофон: \(error.localizedDescription)")
            }
        }
        if permissions.screen {
            do {
                try await startSystemCapture()
            } catch {
                lastChannelErrors.append("системный звук: \(error.localizedDescription)")
            }
        }

        guard !activeChannels.isEmpty else {
            let details = lastChannelErrors.joined(separator: "; ")
            throw CaptureError.streamSetupFailed(details.isEmpty ? "ни один канал не активен" : details)
        }
    }

    func stop() {
        let stream: SCStream? = stateQueue.sync {
            isStopping = true
            isPausedStore = false
            engine.inputNode.removeTap(onBus: 0)
            if engine.isRunning {
                engine.stop()
            }
            engine.reset()
            let stream = scStream
            scStream = nil
            micResampler = nil
            activeChannelsStore = []
            let channels = activeChannelsStore
            DispatchQueue.main.async { [weak self] in
                self?.onActiveChannelsChanged?(channels)
                self?.onMicLevel?(0.0)
                self?.onSystemLevel?(0.0)
            }
            return stream
        }

        if let stream {
            Task { [weak self] in
                guard let self else { return }
                try? await stream.stopCapture()
                try? stream.removeStreamOutput(self, type: .audio)
                self.stateQueue.async { [weak self] in
                    self?.isStopping = false
                    self?.systemResampler = nil
                    self?.systemSourceKey = ""
                }
            }
        } else {
            stateQueue.async { [weak self] in
                self?.isStopping = false
            }
        }
    }

    // MARK: Microphone (AVAudioEngine)

    private func startMicrophone() throws {
        let input = engine.inputNode
        if let selectedID = selectedInputDeviceID,
           Self.availableInputDevices().contains(where: { $0.id == selectedID }),
           let audioUnit = input.audioUnit {
            var deviceID = selectedID
            AudioUnitSetProperty(
                audioUnit,
                kAudioOutputUnitProperty_CurrentDevice,
                kAudioUnitScope_Global,
                0,
                &deviceID,
                UInt32(MemoryLayout<AudioDeviceID>.size)
            )
        }
        // Включаем нативный аппаратный DSP macOS (AGC + шумоподавление + эхоподавление),
        // строго до чтения inputFormat и installTap.
        try? input.setVoiceProcessingEnabled(true)
        let inputFormat = input.inputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            throw CaptureError.engineStartFailed("недоступен входной формат аудио")
        }
        guard let resampler = Resampler(from: inputFormat) else {
            throw CaptureError.engineStartFailed("не удалось создать ресемплер")
        }
        stateQueue.sync {
            micResampler = resampler
        }

        input.installTap(onBus: 0, bufferSize: 4096, format: inputFormat) { [weak self] buffer, _ in
            guard let self else { return }
            let (pcmData, paused): (Data?, Bool) = self.stateQueue.sync {
                if self.isPausedStore { return (nil, true) }
                return (self.micResampler?.convert(buffer), false)
            }
            guard !paused, let pcmData else { return }
            self.onChunk?(.mic, pcmData)
            let level = Self.normalizedRMS(pcm16Data: pcmData)
            DispatchQueue.main.async { [weak self] in
                self?.onMicLevel?(level)
            }
        }

        engine.prepare()
        do {
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)
            stateQueue.sync {
                micResampler = nil
            }
            throw CaptureError.engineStartFailed(error.localizedDescription)
        }
        stateQueue.sync {
            activeChannelsStore.insert(.mic)
            let channels = activeChannelsStore
            DispatchQueue.main.async { [weak self] in
                self?.onActiveChannelsChanged?(channels)
                self?.onMicLevel?(0.0)
            }
        }
    }

    // MARK: System audio (ScreenCaptureKit)

    /// Возвращает нормализованный уровень громкости (0.0...1.0) для PCM16 mono чанка.
    static func normalizedRMS(pcm16Data: Data) -> Double {
        let sampleCount = pcm16Data.count / MemoryLayout<Int16>.size
        guard sampleCount > 0 else { return 0.0 }
        var sumSquares: Double = 0.0
        pcm16Data.withUnsafeBytes { rawBuffer in
            let samples = rawBuffer.bindMemory(to: Int16.self)
            for i in 0..<sampleCount {
                let normalized = Double(samples[i]) / 32768.0
                sumSquares += normalized * normalized
            }
        }
        let rms = sqrt(sumSquares / Double(sampleCount))
        // Нелинейное усиление: тихая речь заметна, фоновый шум остаётся у нуля.
        if rms < 0.002 { return 0.0 }
        return min(1.0, pow(rms * 5.5, 0.72))
    }

    private func startSystemCapture() async throws {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        guard let display = content.displays.first else {
            throw CaptureError.streamSetupFailed("не найден дисплей")
        }

        let filter = SCContentFilter(display: display, excludingWindows: [])
        let configuration = SCStreamConfiguration()
        // Минимальное видео 2x2 с редкими кадрами — чтобы audio-only поток работал чисто.
        configuration.width = 2
        configuration.height = 2
        configuration.minimumFrameInterval = CMTime(value: 1, timescale: 5)
        configuration.queueDepth = 3
        configuration.showsCursor = false
        configuration.capturesAudio = true
        configuration.excludesCurrentProcessAudio = true
        configuration.sampleRate = 48000
        configuration.channelCount = 2

        let stream = SCStream(filter: filter, configuration: configuration, delegate: self)
        do {
            try stream.addStreamOutput(self, type: .audio, sampleHandlerQueue: scAudioQueue)
            try await stream.startCapture()
        } catch {
            throw CaptureError.streamSetupFailed(error.localizedDescription)
        }
        stateQueue.sync {
            scStream = stream
            activeChannelsStore.insert(.system)
            let channels = activeChannelsStore
            DispatchQueue.main.async { [weak self] in
                self?.onActiveChannelsChanged?(channels)
                self?.onMicLevel?(0.0)
            }
        }
    }

    // MARK: PCM buffer из CMSampleBuffer

    static func pcmBuffer(from sampleBuffer: CMSampleBuffer) -> AVAudioPCMBuffer? {
        guard sampleBuffer.isValid, CMSampleBufferDataIsReady(sampleBuffer) else { return nil }
        let numSamples = CMSampleBufferGetNumSamples(sampleBuffer)
        guard numSamples > 0 else { return nil }
        guard let formatDescription = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPointer = CMAudioFormatDescriptionGetStreamBasicDescription(formatDescription) else {
            return nil
        }
        var asbd = asbdPointer.pointee
        guard let format = AVAudioFormat(streamDescription: &asbd),
              let pcmBuffer = AVAudioPCMBuffer(
                  pcmFormat: format,
                  frameCapacity: AVAudioFrameCount(numSamples)
              ) else { return nil }
        pcmBuffer.frameLength = AVAudioFrameCount(numSamples)
        let status = CMSampleBufferCopyPCMDataIntoAudioBufferList(
            sampleBuffer,
            at: 0,
            frameCount: Int32(numSamples),
            into: pcmBuffer.mutableAudioBufferList
        )
        guard status == noErr else { return nil }
        return pcmBuffer
    }

    /// Ключ формата для отслеживания смены ASBD системного потока.
    private static func formatKey(_ format: AVAudioFormat) -> String {
        let asbd = format.streamDescription.pointee
        return "\(asbd.mSampleRate)_\(asbd.mFormatID)_\(asbd.mFormatFlags)_\(asbd.mChannelsPerFrame)_\(format.channelLayout?.description ?? "nil")"
    }
}

// MARK: - Sendable

// Потокобезопасность класса обеспечивается stateQueue и Lock; к AudioCaptureManager
// обращаются из аудио-потоков, поэтому помечаем его @unchecked Sendable.
extension AudioCaptureManager: @unchecked Sendable {}

// MARK: - SCStreamOutput & SCStreamDelegate

extension AudioCaptureManager: SCStreamOutput, SCStreamDelegate {
    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .audio else { return }
        guard let pcmBuffer = Self.pcmBuffer(from: sampleBuffer) else { return }

        let pcmData: Data? = stateQueue.sync {
            guard !isStopping, !isPausedStore else { return nil }
            let sourceKey = Self.formatKey(pcmBuffer.format)
            if sourceKey != systemSourceKey {
                systemSourceKey = sourceKey
                systemResampler = Resampler(from: pcmBuffer.format)
            }
            return systemResampler?.convert(pcmBuffer)
        }
        guard let pcmData else { return }
        onChunk?(.system, pcmData)
        let level = Self.normalizedRMS(pcm16Data: pcmData)
        DispatchQueue.main.async { [weak self] in
            self?.onSystemLevel?(level)
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        stateQueue.async { [weak self] in
            guard let self, self.scStream === stream else { return }
            self.scStream = nil
            self.systemResampler = nil
            self.systemSourceKey = ""
            self.activeChannelsStore.remove(.system)
            let channels = self.activeChannelsStore
            DispatchQueue.main.async {
                self.onActiveChannelsChanged?(channels)
            }
        }
    }
}
