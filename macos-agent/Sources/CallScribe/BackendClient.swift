import Foundation

// MARK: - Errors

enum BackendError: LocalizedError {
    case http(status: Int, body: String)
    case invalidResponse
    case decodeFailed(String)
    case encodeFailed(String)
    case transport(Error)

    var errorDescription: String? {
        switch self {
        case let .http(status, body):
            return body.isEmpty ? "HTTP \(status)" : "HTTP \(status): \(body)"
        case .invalidResponse:
            return "Некорректный ответ бэкенда"
        case let .decodeFailed(message):
            return "Не удалось разобрать ответ бэкенда: \(message)"
        case let .encodeFailed(message):
            return "Не удалось закодировать запрос: \(message)"
        case let .transport(error):
            return "Нет связи с бэкендом: \(error.localizedDescription)"
        }
    }
}

// MARK: - LockedValueBox

/// Потокобезопасная обёртка над значением (для доступа из аудио-потоков).
final class LockedValueBox<T> {
    private var value: T?
    private let lock = NSLock()

    func set(_ newValue: T?) {
        lock.lock()
        value = newValue
        lock.unlock()
    }

    func get() -> T? {
        lock.lock()
        defer { lock.unlock() }
        return value
    }
}

// MARK: - BackendClient

/// Асинхронный REST-клиент к локальному бэкенду (127.0.0.1:8765)
/// и менеджер WebSocket-стрима аудио.
final class BackendClient {
    static let defaultBaseURL = URL(string: "http://127.0.0.1:8765")!

    /// Таймаут по умолчанию для быстрых локальных запросов.
    static let defaultTimeout: TimeInterval = 15
    /// Таймаут для LLM-запросов (live-ask, stop, search-chat) — модель может думать долго.
    static let llmTimeout: TimeInterval = 180

    let baseURL: URL
    private let session: URLSession
    private let decoder = JSONDecoder()

    init(baseURL: URL = BackendClient.defaultBaseURL) {
        self.baseURL = baseURL
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = BackendClient.defaultTimeout
        configuration.timeoutIntervalForResource = 600
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        session = URLSession(configuration: configuration)
    }

    // MARK: REST

    func health() async throws -> HealthResponse {
        try await get("health")
    }

    func startMeeting(appSource: String, title: String?) async throws -> StartMeetingResponse {
        try await post("api/meetings/start", body: StartMeetingRequest(appSource: appSource, title: title))
    }

    func stopMeeting(_ meetingID: String) async throws -> StopMeetingResponse {
        try await post("api/meetings/\(meetingID)/stop", body: Optional<EmptyBody>.none, timeout: Self.llmTimeout)
    }

    func pauseMeeting(_ meetingID: String) async throws {
        let request = makeRequest(path: "api/meetings/\(meetingID)/pause", method: "POST", body: Data("{}".utf8), timeout: Self.defaultTimeout)
        _ = try await perform(request)
    }

    func resumeMeeting(_ meetingID: String) async throws {
        let request = makeRequest(path: "api/meetings/\(meetingID)/resume", method: "POST", body: Data("{}".utf8), timeout: Self.defaultTimeout)
        _ = try await perform(request)
    }

    func liveAsk(_ meetingID: String, _ request: LiveAskRequest) async throws -> LiveAskResponse {
        try await post("api/meetings/\(meetingID)/live-ask", body: request, timeout: Self.llmTimeout)
    }

    func listMeetings() async throws -> [MeetingSummary] {
        let data = try await getRaw("api/meetings")
        return try MeetingSummary.decodeList(from: data)
    }

    func getMeeting(_ meetingID: String) async throws -> MeetingDetail {
        try await get("api/meetings/\(meetingID)")
    }

    func searchChat(_ request: SearchChatRequest) async throws -> SearchChatResponse {
        try await post("api/search-chat", body: request, timeout: Self.llmTimeout)
    }

    func listActionItems(onlyOpen: Bool = false) async throws -> [TrackedActionItem] {
        var components = URLComponents(
            url: baseURL.appendingPathComponent("api/action-items"),
            resolvingAgainstBaseURL: false
        )!
        components.queryItems = [
            URLQueryItem(name: "only_open", value: onlyOpen ? "true" : "false")
        ]
        var request = URLRequest(url: components.url!)
        request.httpMethod = "GET"
        request.timeoutInterval = Self.defaultTimeout
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        let data = try await perform(request)
        return try decoder.decode([TrackedActionItem].self, from: data)
    }

    func updateActionItem(_ itemID: Int, isDone: Bool) async throws -> TrackedActionItem {
        let bodyData = try JSONSerialization.data(withJSONObject: ["is_done": isDone])
        let request = makeRequest(path: "api/action-items/\(itemID)", method: "PATCH", body: bodyData, timeout: Self.defaultTimeout)
        let data = try await perform(request)
        return try decoder.decode(TrackedActionItem.self, from: data)
    }

    func generateFollowUp(_ meetingID: String, format: String) async throws -> FollowUpResponse {
        let bodyData = try JSONSerialization.data(withJSONObject: ["format": format])
        let request = makeRequest(path: "api/meetings/\(meetingID)/follow-up", method: "POST", body: bodyData, timeout: Self.llmTimeout)
        let data = try await perform(request)
        return try decoder.decode(FollowUpResponse.self, from: data)
    }

    func getSettings() async throws -> AppSettingsDTO {
        try await get("api/settings")
    }

    func updateSettings(_ payload: UpdateSettingsDTO) async throws -> AppSettingsDTO {
        let bodyData = try JSONEncoder().encode(payload)
        let request = makeRequest(path: "api/settings", method: "PATCH", body: bodyData, timeout: Self.defaultTimeout)
        let data = try await perform(request)
        return try decoder.decode(AppSettingsDTO.self, from: data)
    }

    func warmupSTT() async throws {
        let request = makeRequest(path: "api/stt/warmup", method: "POST", body: Data("{}".utf8), timeout: 120)
        _ = try await perform(request)
    }

    func proactiveHint(_ meetingID: String) async throws -> ProactiveHintResponse {
        let request = makeRequest(path: "api/meetings/\(meetingID)/proactive-hint", method: "POST", body: Data("{}".utf8), timeout: Self.llmTimeout)
        let data = try await perform(request)
        return try decoder.decode(ProactiveHintResponse.self, from: data)
    }

    func getStats() async throws -> StatsDTO {
        try await get("api/stats")
    }

    func createBackup() async throws -> BackupResponse {
        let request = makeRequest(path: "api/backup", method: "POST", body: Data("{}".utf8), timeout: 60)
        let data = try await perform(request)
        return try decoder.decode(BackupResponse.self, from: data)
    }

    func retranscribeMeeting(_ meetingID: String) async throws {
        let request = makeRequest(path: "api/meetings/\(meetingID)/retranscribe", method: "POST", body: Data("{}".utf8), timeout: 300)
        _ = try await perform(request)
    }

    func audioURL(for meetingID: String) -> URL {
        baseURL.appendingPathComponent("api/meetings/\(meetingID)/audio")
    }

    func updateMeetingTitle(_ meetingID: String, title: String) async throws {
        let bodyData = try JSONSerialization.data(withJSONObject: ["title": title])
        let request = makeRequest(path: "api/meetings/\(meetingID)", method: "PATCH", body: bodyData, timeout: Self.defaultTimeout)
        _ = try await perform(request)
    }

    func updateSegment(_ segmentID: Int, cleanText: String?, speaker: String?) async throws {
        var payload: [String: Any] = [:]
        if let cleanText { payload["clean_text"] = cleanText }
        if let speaker { payload["speaker"] = speaker }
        let bodyData = try JSONSerialization.data(withJSONObject: payload)
        let request = makeRequest(path: "api/segments/\(segmentID)", method: "PATCH", body: bodyData, timeout: Self.defaultTimeout)
        _ = try await perform(request)
    }

    func renameSpeaker(_ meetingID: String, oldSpeaker: String, newSpeaker: String) async throws {
        let bodyData = try JSONSerialization.data(withJSONObject: [
            "old_speaker": oldSpeaker,
            "new_speaker": newSpeaker,
        ])
        let request = makeRequest(path: "api/meetings/\(meetingID)/speakers/rename", method: "POST", body: bodyData, timeout: Self.defaultTimeout)
        _ = try await perform(request)
    }

    func importMedia(fileURL: URL) async throws -> String {
        let fileData = try Data(contentsOf: fileURL)
        let boundary = "CallScribe-\(UUID().uuidString)"
        var body = Data()
        let filename = fileURL.lastPathComponent
        body.append(Data("--\(boundary)\r\n".utf8))
        body.append(Data("Content-Disposition: form-data; name=\"file\"; filename=\"\(filename)\"\r\n".utf8))
        body.append(Data("Content-Type: application/octet-stream\r\n\r\n".utf8))
        body.append(fileData)
        body.append(Data("\r\n--\(boundary)--\r\n".utf8))

        var request = URLRequest(url: baseURL.appendingPathComponent("api/meetings/import"))
        request.httpMethod = "POST"
        request.httpBody = body
        request.timeoutInterval = 300
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json", forHTTPHeaderField: "Accept")

        let data = try await perform(request)
        if let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let meetingID = json["meeting_id"] as? String {
            return meetingID
        }
        return ""
    }

    // MARK: WebSocket

    func makeAudioSocket(meetingID: String) -> AudioSocket {
        var components = URLComponents(url: baseURL, resolvingAgainstBaseURL: false)!
        components.scheme = "ws"
        let url = components.url!.appendingPathComponent("ws/audio/\(meetingID)")
        return AudioSocket(url: url)
    }

    // MARK: Private plumbing

    private struct EmptyBody: Encodable {}

    private func makeRequest(path: String, method: String, body: Data?, timeout: TimeInterval) -> URLRequest {
        var request = URLRequest(url: baseURL.appendingPathComponent(path))
        request.httpMethod = method
        request.httpBody = body
        request.timeoutInterval = timeout
        if body != nil {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        return request
    }

    private func perform(_ request: URLRequest) async throws -> Data {
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: request)
        } catch {
            throw BackendError.transport(error)
        }
        guard let http = response as? HTTPURLResponse else {
            throw BackendError.invalidResponse
        }
        guard (200..<300).contains(http.statusCode) else {
            let bodyText = String(data: data, encoding: .utf8) ?? ""
            throw BackendError.http(status: http.statusCode, body: bodyText)
        }
        return data
    }

    private func getRaw(_ path: String) async throws -> Data {
        try await perform(makeRequest(path: path, method: "GET", body: nil, timeout: Self.defaultTimeout))
    }

    func deleteMeeting(_ meetingID: String) async throws {
        let encoded = meetingID.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? meetingID
        _ = try await perform(makeRequest(path: "/api/meetings/\(encoded)", method: "DELETE", body: nil, timeout: Self.defaultTimeout))
    }

    private func get<Response: Decodable>(_ path: String) async throws -> Response {
        let data = try await getRaw(path)
        do {
            return try decoder.decode(Response.self, from: data)
        } catch {
            throw BackendError.decodeFailed(String(describing: error))
        }
    }

    private func post<Body: Encodable, Response: Decodable>(
        _ path: String,
        body: Body?,
        timeout: TimeInterval = BackendClient.defaultTimeout
    ) async throws -> Response {
        let bodyData: Data?
        do {
            bodyData = try body.map { try JSONEncoder().encode($0) }
        } catch {
            throw BackendError.encodeFailed(String(describing: error))
        }
        let data = try await perform(makeRequest(path: path, method: "POST", body: bodyData, timeout: timeout))
        do {
            return try decoder.decode(Response.self, from: data)
        } catch {
            throw BackendError.decodeFailed(String(describing: error))
        }
    }
}

// MARK: - AudioSocket

/// WebSocket-стрим аудио: бинарные чанки `[0x01|0x02][PCM16 16kHz mono]`,
/// входящие JSON-события `TranscriptEvent`.
///
/// Надёжность: чанки уходят строго по одному (серийный «насос»), чанк остаётся
/// в голове очереди до подтверждения отправки; при разрыве соединение
/// переоткрывается, буфер не теряется. Устаревшие колбэки старых task
/// игнорируются по идентичности task.
final class AudioSocket {
    struct Handlers {
        var onEvent: (TranscriptEvent) -> Void = { _ in }
        var onStateChange: (Bool) -> Void = { _ in }
    }

    static let micTag: UInt8 = 0x01
    static let systemTag: UInt8 = 0x02

    let url: URL
    var handlers = Handlers()
    private(set) var isConnected = false

    private let session: URLSession
    private var task: URLSessionWebSocketTask?
    private let queue = DispatchQueue(label: "callscribe.audiosocket")
    private var pendingChunks: [Data] = []
    private var pendingBytes = 0
    private let maxPendingBytes = 12 * 1024 * 1024
    private var isClosed = true
    private var isReconnecting = false
    private var isPumping = false
    private var pingTimer: Timer?

    init(url: URL) {
        self.url = url
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 10
        session = URLSession(configuration: configuration)
    }

    deinit {
        let timer = pingTimer
        DispatchQueue.main.async {
            timer?.invalidate()
        }
    }

    func open() {
        queue.async { [weak self] in
            guard let self, self.isClosed else { return }
            self.isClosed = false
            self.connectLocked()
        }
        DispatchQueue.main.async { [weak self] in
            guard let self, self.pingTimer == nil else { return }
            let timer = Timer(timeInterval: 20, repeats: true) { [weak self] _ in
                guard let self else { return }
                self.queue.async {
                    guard !self.isClosed, let task = self.task else { return }
                    task.sendPing(pongReceiveHandler: { _ in })
                }
            }
            RunLoop.main.add(timer, forMode: .common)
            self.pingTimer = timer
        }
    }

    func close() {
        DispatchQueue.main.async { [weak self] in
            self?.pingTimer?.invalidate()
            self?.pingTimer = nil
        }
        queue.async { [weak self] in
            guard let self else { return }
            self.isClosed = true
            self.isReconnecting = false
            self.isPumping = false
            self.isConnected = false
            self.task?.cancel(with: .goingAway, reason: nil)
            self.task = nil
            self.pendingChunks.removeAll()
            self.pendingBytes = 0
        }
    }

    /// Отправка PCM-чанка канала; при недоступном соединении чанк буферизуется.
    func send(channel: UInt8, pcmData: Data) {
        var chunk = Data([channel])
        chunk.append(pcmData)
        queue.async { [weak self] in
            guard let self, !self.isClosed else { return }
            self.enqueueLocked(chunk)
            self.drainQueueLocked()
        }
    }

    // MARK: Private (вызывается только на queue)

    private func connectLocked() {
        guard !isClosed else { return }
        let task = session.webSocketTask(with: url)
        self.task = task
        task.resume()
        isConnected = true
        notifyState(true)
        scheduleReceive(for: task)
        drainQueueLocked()
    }

    private func enqueueLocked(_ chunk: Data) {
        pendingChunks.append(chunk)
        pendingBytes += chunk.count
        while pendingBytes > maxPendingBytes, !pendingChunks.isEmpty {
            pendingBytes -= pendingChunks.removeFirst().count
        }
    }

    /// Последовательная отправка: следующий чанк — только после подтверждения предыдущего.
    private func drainQueueLocked() {
        guard !isPumping, !isClosed, isConnected, !pendingChunks.isEmpty, let task else { return }
        isPumping = true
        let chunk = pendingChunks[0]
        task.send(.data(chunk)) { [weak self] error in
            self?.queue.async { [weak self] in
                guard let self else { return }
                self.isPumping = false
                guard !self.isClosed, self.task === task else { return }
                if let error {
                    // Чанк остаётся в голове очереди — отправим после реконнекта.
                    _ = error
                    self.handleDisconnectLocked(task: task)
                    return
                }
                if !self.pendingChunks.isEmpty {
                    self.pendingChunks.removeFirst()
                    self.pendingBytes = max(0, self.pendingBytes - chunk.count)
                }
                self.drainQueueLocked()
            }
        }
    }

    private func handleDisconnectLocked(task: URLSessionWebSocketTask) {
        guard !isClosed else { return }
        guard self.task === task else { return } // устаревший колбэк от старого task
        isConnected = false
        notifyState(false)
        task.cancel(with: .goingAway, reason: nil)
        self.task = nil
        guard !isReconnecting else { return }
        isReconnecting = true
        queue.asyncAfter(deadline: .now() + 1.5) { [weak self] in
            guard let self else { return }
            self.isReconnecting = false
            guard !self.isClosed else { return }
            self.connectLocked()
        }
    }

    private func scheduleReceive(for task: URLSessionWebSocketTask) {
        task.receive { [weak self] result in
            self?.queue.async { [weak self] in
                guard let self, !self.isClosed, self.task === task else { return }
                switch result {
                case let .success(message):
                    self.handleMessageLocked(message)
                    self.scheduleReceive(for: task)
                case .failure:
                    self.handleDisconnectLocked(task: task)
                }
            }
        }
    }

    private func handleMessageLocked(_ message: URLSessionWebSocketTask.Message) {
        let data: Data?
        switch message {
        case let .string(text):
            data = text.data(using: .utf8)
        case let .data(binary):
            data = binary
        @unknown default:
            data = nil
        }
        guard let data,
              let event = try? JSONDecoder().decode(TranscriptEvent.self, from: data) else { return }
        let handler = handlers.onEvent
        DispatchQueue.main.async { handler(event) }
    }

    private func notifyState(_ state: Bool) {
        let handler = handlers.onStateChange
        DispatchQueue.main.async { handler(state) }
    }
}

// MARK: - BackendProcessManager

/// Автозапуск Python-бэкенда (`uv run uvicorn app.main:app --host 127.0.0.1 --port 8765`)
/// из каталога `backend/`, если `/health` недоступен.
final class BackendProcessManager {
    static let defaultPort = 8765

    let baseURL: URL
    private var process: Process?
    private var logFileHandle: FileHandle?
    private(set) var lastError: String?
    private var healthSession: URLSession

    init(port: Int = BackendProcessManager.defaultPort) {
        baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 1.0
        healthSession = URLSession(configuration: configuration)
    }

    /// Быстрая проверка живости бэкенда.
    func healthCheck() async -> Bool {
        var request = URLRequest(url: baseURL.appendingPathComponent("health"))
        request.timeoutInterval = 1.0
        guard let (_, response) = try? await healthSession.data(for: request),
              let http = response as? HTTPURLResponse else { return false }
        return (200..<300).contains(http.statusCode)
    }

    /// Гарантирует, что бэкенд поднят: проверяет `/health`, иначе запускает uvicorn и ждёт готовности.
    func ensureRunning(timeout: TimeInterval = 60) async -> Bool {
        if await healthCheck() { return true }

        // Упавший прошлый запуск не должен блокировать перезапуск.
        if let process, !process.isRunning {
            cleanupProcess()
        }
        guard process == nil else {
            lastError = "Предыдущий процесс бэкенда ещё запущен, но не отвечает"
            return false
        }
        guard let directory = locateBackendDirectory() else {
            lastError = "Каталог backend/ не найден (задайте CALLSCRIBE_BACKEND_DIR)"
            return false
        }
        guard launch(in: directory) else { return false }

        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if await healthCheck() { return true }
            if let process, !process.isRunning {
                lastError = "Процесс uvicorn завершился с кодом \(process.terminationStatus)"
                return false
            }
            try? await Task.sleep(nanoseconds: 500_000_000)
        }
        lastError = "Бэкенд не ответил за \(Int(timeout)) с"
        return false
    }

    func terminate() {
        if let process, process.isRunning {
            killChildProcesses(of: process.processIdentifier)
            process.terminate()
        }
        cleanupProcess()
    }

    // MARK: Private

    private func cleanupProcess() {
        process = nil
        logFileHandle?.closeFile()
        logFileHandle = nil
    }

    @discardableResult
    private func launch(in directory: URL) -> Bool {
        guard process == nil else { return true }

        let process = Process()
        let uvPath = resolveUVPath()
        if let uvPath {
            // Прямой запуск без шелла — чистое дерево процессов.
            process.executableURL = uvPath
            process.arguments = ["run", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8765"]
        } else {
            // Фолбэк: login-шелл (+ exec) — PATH из профиля, шелл заменяется на uv.
            process.executableURL = URL(fileURLWithPath: "/bin/zsh")
            process.arguments = ["-lc", "exec uv run uvicorn app.main:app --host 127.0.0.1 --port 8765"]
        }
        process.currentDirectoryURL = directory

        let logPath = logFileURL()
        let fileManager = FileManager.default
        let logDirectory = URL(fileURLWithPath: logPath).deletingLastPathComponent()
        try? fileManager.createDirectory(at: logDirectory, withIntermediateDirectories: true)
        if !fileManager.fileExists(atPath: logPath) {
            fileManager.createFile(atPath: logPath, contents: nil)
        }
        if let handle = FileHandle(forWritingAtPath: logPath) {
            handle.seekToEndOfFile()
            logFileHandle = handle
            process.standardOutput = handle
            process.standardError = handle
        }

        do {
            try process.run()
            self.process = process
            lastError = nil
            return true
        } catch {
            lastError = "Не удалось запустить uvicorn: \(error.localizedDescription)"
            logFileHandle?.closeFile()
            logFileHandle = nil
            return false
        }
    }

    private func resolveUVPath() -> URL? {
        let fileManager = FileManager.default
        let home = fileManager.homeDirectoryForCurrentUser
        let candidates = [
            home.appendingPathComponent(".local/bin/uv"),
            URL(fileURLWithPath: "/opt/homebrew/bin/uv"),
            URL(fileURLWithPath: "/usr/local/bin/uv"),
        ]
        return candidates.first { fileManager.isExecutableFile(atPath: $0.path) }
    }

    private func logFileURL() -> String {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/CallScribe/backend.log", isDirectory: false)
            .path
    }

    /// Завершает дочерние процессы (uv → uvicorn), т.к. terminate() бьёт только по родителю.
    private func killChildProcesses(of parentPID: pid_t) {
        let pgrep = Process()
        pgrep.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
        pgrep.arguments = ["-P", String(parentPID)]
        let pipe = Pipe()
        pgrep.standardOutput = pipe
        pgrep.standardError = FileHandle.nullDevice
        guard (try? pgrep.run()) != nil else { return }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        pgrep.waitUntilExit()
        let text = String(data: data, encoding: .utf8) ?? ""
        for token in text.split(whereSeparator: \.isNewline) {
            if let childPID = pid_t(token) {
                kill(childPID, SIGTERM)
            }
        }
    }

    private func locateBackendDirectory() -> URL? {
        let environment = ProcessInfo.processInfo.environment
        if let configured = environment["CALLSCRIBE_BACKEND_DIR"], !configured.isEmpty {
            return URL(fileURLWithPath: configured, isDirectory: true)
        }
        if let bundledPath = Bundle.main.object(forInfoDictionaryKey: "CallScribeBackendPath") as? String,
           !bundledPath.isEmpty {
            let url = URL(fileURLWithPath: bundledPath, isDirectory: true)
            if FileManager.default.fileExists(atPath: url.appendingPathComponent("app/main.py").path) {
                return url
            }
        }
        var roots: [URL] = [
            URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true),
        ]
        if let executableURL = Bundle.main.executableURL {
            roots.append(executableURL.deletingLastPathComponent())
        }
        if let argument = CommandLine.arguments.first {
            roots.append(URL(fileURLWithPath: argument).deletingLastPathComponent())
        }
        for root in roots {
            if let found = searchBackendUpward(from: root) { return found }
        }
        return nil
    }

    private func searchBackendUpward(from start: URL) -> URL? {
        let fileManager = FileManager.default
        var candidate = start
        for _ in 0..<6 {
            let backend = candidate.appendingPathComponent("backend", isDirectory: true)
            let hasPyProject = fileManager.fileExists(atPath: backend.appendingPathComponent("pyproject.toml").path)
            let hasApp = fileManager.fileExists(atPath: backend.appendingPathComponent("app/main.py").path)
            if hasPyProject || hasApp { return backend }
            let parent = candidate.deletingLastPathComponent()
            if parent.path == candidate.path { return nil }
            candidate = parent
        }
        return nil
    }
}
