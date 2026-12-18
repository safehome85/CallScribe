import Foundation

// MARK: - Flexible decoding helpers

private func decodeFlexibleDouble<K: CodingKey>(
    _ container: KeyedDecodingContainer<K>,
    forKey key: K
) -> Double? {
    if let value = try? container.decodeIfPresent(Double.self, forKey: key) {
        return value
    }
    if let value = try? container.decodeIfPresent(Int.self, forKey: key) {
        return Double(value)
    }
    if let value = try? container.decodeIfPresent(String.self, forKey: key) {
        return Double(value)
    }
    return nil
}

private func decodeFlexibleInt<K: CodingKey>(
    _ container: KeyedDecodingContainer<K>,
    forKey key: K
) -> Int? {
    if let value = try? container.decodeIfPresent(Int.self, forKey: key) {
        return value
    }
    if let value = try? container.decodeIfPresent(Double.self, forKey: key) {
        return Int(value)
    }
    if let value = try? container.decodeIfPresent(String.self, forKey: key) {
        return Int(value)
    }
    return nil
}

// MARK: - Requests

struct StartMeetingRequest: Codable {
    var appSource: String
    var title: String?

    enum CodingKeys: String, CodingKey {
        case appSource = "app_source"
        case title
    }

    init(appSource: String = "manual", title: String? = nil) {
        self.appSource = appSource
        self.title = title
    }
}

struct LiveAskRequest: Codable {
    var mode: String // "missed" | "suggest" | "custom"
    var prompt: String?
    var minutes: Double?

    init(mode: String, prompt: String? = nil, minutes: Double? = nil) {
        self.mode = mode
        self.prompt = prompt
        self.minutes = minutes
    }
}

struct SearchChatRequest: Codable {
    var query: String
    var meetingId: String?
    var limit: Int?

    enum CodingKeys: String, CodingKey {
        case query
        case meetingId = "meeting_id"
        case limit
    }

    init(query: String, meetingId: String? = nil, limit: Int? = nil) {
        self.query = query
        self.meetingId = meetingId
        self.limit = limit
    }
}

// MARK: - Health

struct HealthResponse: Codable, Equatable {
    struct STTInfo: Codable, Equatable {
        var model: String?
        var available: Bool?
        var loaded: Bool?
        var modelLoading: Bool?

        enum CodingKeys: String, CodingKey {
            case model
            case available
            case loaded
            case modelLoading = "model_loading"
        }
    }

    struct LLMInfo: Codable, Equatable {
        var configured: Bool?
        var available: Bool?
        var primaryModel: String?
        var fallbackModel: String?

        enum CodingKeys: String, CodingKey {
            case configured
            case available
            case primaryModel = "primary_model"
            case fallbackModel = "fallback_model"
        }
    }

    var status: String?
    var memoryMb: Double?
    var stt: STTInfo?
    var whisper: STTInfo?
    var llm: LLMInfo?
    var llmAvailable: Bool?

    enum CodingKeys: String, CodingKey {
        case status
        case memoryMb = "memory_mb"
        case stt
        case whisper
        case llm
        case llmAvailable = "llm_available"
    }

    var isHealthy: Bool {
        guard let status else { return true }
        return status.lowercased() == "ok"
    }

    var whisperLoaded: Bool? {
        (stt ?? whisper)?.loaded
    }

    var llmConfigured: Bool? {
        llm?.configured ?? llmAvailable
    }

    var model: String? {
        (stt ?? whisper)?.model
    }
}

// MARK: - Responses

struct StartMeetingResponse: Codable, Equatable {
    var meetingId: String
    var title: String?
    var startedAt: String?
    var status: String?

    enum CodingKeys: String, CodingKey {
        case meetingId = "meeting_id"
        case id
        case title
        case startedAt = "started_at"
        case status
    }

    init(meetingId: String, title: String? = nil, startedAt: String? = nil, status: String? = nil) {
        self.meetingId = meetingId
        self.title = title
        self.startedAt = startedAt
        self.status = status
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        if let value = try container.decodeIfPresent(String.self, forKey: .meetingId) {
            meetingId = value
        } else if let value = try container.decodeIfPresent(String.self, forKey: .id) {
            meetingId = value
        } else {
            throw DecodingError.keyNotFound(
                CodingKeys.meetingId,
                DecodingError.Context(
                    codingPath: container.codingPath,
                    debugDescription: "Expected 'meeting_id' or 'id' in start meeting response"
                )
            )
        }
        title = try container.decodeIfPresent(String.self, forKey: .title)
        startedAt = try container.decodeIfPresent(String.self, forKey: .startedAt)
        status = try container.decodeIfPresent(String.self, forKey: .status)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(meetingId, forKey: .meetingId)
        try container.encodeIfPresent(title, forKey: .title)
        try container.encodeIfPresent(startedAt, forKey: .startedAt)
        try container.encodeIfPresent(status, forKey: .status)
    }
}

struct StopMeetingResponse: Codable, Equatable {
    var meetingId: String?
    var status: String?
    var durationSec: Double?
    var markdownPath: String?
    var audioPath: String?
    var summary: String?
    var decisions: [String]?
    var actionItems: [ActionItem]?
    var meeting: MeetingSummary?

    enum CodingKeys: String, CodingKey {
        case meetingId = "meeting_id"
        case id
        case status
        case durationSec = "duration_sec"
        case markdownPath = "markdown_path"
        case audioPath = "audio_path"
        case summary
        case decisions
        case actionItems = "action_items"
        case meeting
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        meetingId = try container.decodeIfPresent(String.self, forKey: .meetingId)
            ?? container.decodeIfPresent(String.self, forKey: .id)
        status = try container.decodeIfPresent(String.self, forKey: .status)
        meeting = try? container.decodeIfPresent(MeetingSummary.self, forKey: .meeting)
        durationSec = decodeFlexibleDouble(container, forKey: .durationSec) ?? meeting?.durationSec
        markdownPath = try container.decodeIfPresent(String.self, forKey: .markdownPath)
            ?? meeting?.markdownPath
        audioPath = try container.decodeIfPresent(String.self, forKey: .audioPath)
            ?? meeting?.audioPath
        summary = try container.decodeIfPresent(String.self, forKey: .summary)
        decisions = try container.decodeIfPresent([String].self, forKey: .decisions)
        actionItems = try container.decodeIfPresent([ActionItem].self, forKey: .actionItems)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(meetingId, forKey: .meetingId)
        try container.encodeIfPresent(status, forKey: .status)
        try container.encodeIfPresent(durationSec, forKey: .durationSec)
        try container.encodeIfPresent(markdownPath, forKey: .markdownPath)
        try container.encodeIfPresent(audioPath, forKey: .audioPath)
        try container.encodeIfPresent(summary, forKey: .summary)
        try container.encodeIfPresent(decisions, forKey: .decisions)
        try container.encodeIfPresent(actionItems, forKey: .actionItems)
        try container.encodeIfPresent(meeting, forKey: .meeting)
    }
}

/// Событие транскрипции из WebSocket:
/// `{"type": "transcript", "speaker": "Вы", "text": "...", "is_final": true}`
struct TranscriptEvent: Codable, Equatable {
    var type: String?
    var segmentId: Int?
    var speaker: String?
    var channel: String?
    var text: String
    var isFinal: Bool
    var startMs: Int?
    var endMs: Int?
    var message: String?

    enum CodingKeys: String, CodingKey {
        case type
        case segmentId = "segment_id"
        case speaker
        case channel
        case text
        case isFinal = "is_final"
        case startMs = "start_ms"
        case endMs = "end_ms"
        case message
    }

    /// «Вы» для канала микрофона, «Собеседник» — для системного звука.
    var displaySpeaker: String {
        if let speaker, !speaker.isEmpty { return speaker }
        switch channel {
        case "mic": return "Вы"
        case "system": return "Собеседник"
        default: return "Собеседник"
        }
    }

    init(
        type: String? = "transcript",
        segmentId: Int? = nil,
        speaker: String? = nil,
        channel: String? = nil,
        text: String,
        isFinal: Bool,
        startMs: Int? = nil,
        endMs: Int? = nil,
        message: String? = nil
    ) {
        self.type = type
        self.segmentId = segmentId
        self.speaker = speaker
        self.channel = channel
        self.text = text
        self.isFinal = isFinal
        self.startMs = startMs
        self.endMs = endMs
        self.message = message
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        type = try container.decodeIfPresent(String.self, forKey: .type)
        segmentId = decodeFlexibleInt(container, forKey: .segmentId)
        speaker = try container.decodeIfPresent(String.self, forKey: .speaker)
        channel = try container.decodeIfPresent(String.self, forKey: .channel)
        text = (try? container.decode(String.self, forKey: .text)) ?? ""
        isFinal = (try? container.decode(Bool.self, forKey: .isFinal)) ?? true
        startMs = decodeFlexibleInt(container, forKey: .startMs)
        endMs = decodeFlexibleInt(container, forKey: .endMs)
        message = try container.decodeIfPresent(String.self, forKey: .message)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(type, forKey: .type)
        try container.encodeIfPresent(segmentId, forKey: .segmentId)
        try container.encodeIfPresent(speaker, forKey: .speaker)
        try container.encodeIfPresent(channel, forKey: .channel)
        try container.encode(text, forKey: .text)
        try container.encode(isFinal, forKey: .isFinal)
        try container.encodeIfPresent(startMs, forKey: .startMs)
        try container.encodeIfPresent(endMs, forKey: .endMs)
        try container.encodeIfPresent(message, forKey: .message)
    }
}

struct LiveAskResponse: Codable, Equatable {
    var answer: String
    var mode: String?
    var meetingId: String?

    enum CodingKeys: String, CodingKey {
        case answer
        case response
        case mode
        case meetingId = "meeting_id"
    }

    init(answer: String, mode: String? = nil, meetingId: String? = nil) {
        self.answer = answer
        self.mode = mode
        self.meetingId = meetingId
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        answer = try container.decodeIfPresent(String.self, forKey: .answer)
            ?? (try container.decodeIfPresent(String.self, forKey: .response)) ?? ""
        mode = try container.decodeIfPresent(String.self, forKey: .mode)
        meetingId = try container.decodeIfPresent(String.self, forKey: .meetingId)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(answer, forKey: .answer)
        try container.encodeIfPresent(mode, forKey: .mode)
        try container.encodeIfPresent(meetingId, forKey: .meetingId)
    }
}

// MARK: - Meeting data

struct ActionItem: Codable, Equatable, Identifiable {
    var id = UUID()
    var owner: String?
    var task: String
    var deadline: String?

    enum CodingKeys: String, CodingKey {
        case owner
        case task
        case deadline
    }

    init(owner: String? = nil, task: String, deadline: String? = nil) {
        self.id = UUID()
        self.owner = owner
        self.task = task
        self.deadline = deadline
    }

    /// Допускает элементы-строки и объекты {owner, task, deadline}.
    init(from decoder: Decoder) throws {
        id = UUID()
        if let text = try? decoder.singleValueContainer().decode(String.self) {
            owner = nil
            task = text
            deadline = nil
            return
        }
        let container = try decoder.container(keyedBy: CodingKeys.self)
        owner = try container.decodeIfPresent(String.self, forKey: .owner)
        task = (try? container.decode(String.self, forKey: .task)) ?? ""
        deadline = try container.decodeIfPresent(String.self, forKey: .deadline)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(owner, forKey: .owner)
        try container.encode(task, forKey: .task)
        try container.encodeIfPresent(deadline, forKey: .deadline)
    }
}

struct MeetingEntitiesDTO: Codable, Equatable {
    var deadlines: [String]?
    var budgets: [String]?
    var people: [String]?
    var linksServices: [String]?

    enum CodingKeys: String, CodingKey {
        case deadlines
        case budgets
        case people
        case linksServices = "links_services"
    }

    var isEmpty: Bool {
        (deadlines ?? []).isEmpty
            && (budgets ?? []).isEmpty
            && (people ?? []).isEmpty
            && (linksServices ?? []).isEmpty
    }
}

struct AINotes: Codable, Equatable {
    var id: Int?
    var meetingId: String?
    var summary: String?
    var decisions: [String]?
    var actionItems: [ActionItem]?
    var entities: MeetingEntitiesDTO?
    var modelUsed: String?
    var createdAt: String?

    enum CodingKeys: String, CodingKey {
        case id
        case meetingId = "meeting_id"
        case summary
        case decisions
        case actionItems = "action_items"
        case entities
        case modelUsed = "model_used"
        case createdAt = "created_at"
    }
}

struct Segment: Codable, Equatable, Identifiable {
    var id = UUID()
    var databaseID: Int?
    var speaker: String
    var channel: String?
    var startMs: Double?
    var endMs: Double?
    var rawText: String
    var cleanText: String?
    var language: String?

    enum CodingKeys: String, CodingKey {
        case id
        case speaker
        case channel
        case startMs = "start_ms"
        case endMs = "end_ms"
        case rawText = "raw_text"
        case cleanText = "clean_text"
        case language
    }

    var displaySpeaker: String {
        if !speaker.isEmpty { return speaker }
        switch channel {
        case "mic": return "Вы"
        case "system": return "Собеседник"
        default: return "Собеседник"
        }
    }

    var displayText: String {
        if let cleanText, !cleanText.isEmpty { return cleanText }
        return rawText
    }

    init(from decoder: Decoder) throws {
        id = UUID()
        let container = try decoder.container(keyedBy: CodingKeys.self)
        databaseID = decodeFlexibleInt(container, forKey: .id)
        speaker = (try? container.decode(String.self, forKey: .speaker)) ?? ""
        channel = try container.decodeIfPresent(String.self, forKey: .channel)
        startMs = decodeFlexibleDouble(container, forKey: .startMs)
        endMs = decodeFlexibleDouble(container, forKey: .endMs)
        rawText = (try? container.decode(String.self, forKey: .rawText)) ?? ""
        cleanText = try container.decodeIfPresent(String.self, forKey: .cleanText)
        language = try container.decodeIfPresent(String.self, forKey: .language)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(databaseID, forKey: .id)
        try container.encode(speaker, forKey: .speaker)
        try container.encodeIfPresent(channel, forKey: .channel)
        try container.encodeIfPresent(startMs, forKey: .startMs)
        try container.encodeIfPresent(endMs, forKey: .endMs)
        try container.encode(rawText, forKey: .rawText)
        try container.encodeIfPresent(cleanText, forKey: .cleanText)
        try container.encodeIfPresent(language, forKey: .language)
    }
}

struct MeetingSummary: Codable, Equatable, Identifiable {
    var id: String
    var title: String?
    var startedAt: String?
    var endedAt: String?
    var durationSec: Double?
    var appSource: String?
    var audioPath: String?
    var markdownPath: String?
    var status: String?

    enum CodingKeys: String, CodingKey {
        case id
        case meetingId = "meeting_id"
        case title
        case startedAt = "started_at"
        case endedAt = "ended_at"
        case durationSec = "duration_sec"
        case appSource = "app_source"
        case audioPath = "audio_path"
        case markdownPath = "markdown_path"
        case status
    }

    var displayTitle: String {
        if let title, !title.isEmpty { return title }
        return startedAt.map { "Встреча \($0)" } ?? "Без названия"
    }

    init(
        id: String,
        title: String? = nil,
        startedAt: String? = nil,
        endedAt: String? = nil,
        durationSec: Double? = nil,
        appSource: String? = nil,
        audioPath: String? = nil,
        markdownPath: String? = nil,
        status: String? = nil
    ) {
        self.id = id
        self.title = title
        self.startedAt = startedAt
        self.endedAt = endedAt
        self.durationSec = durationSec
        self.appSource = appSource
        self.audioPath = audioPath
        self.markdownPath = markdownPath
        self.status = status
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decodeIfPresent(String.self, forKey: .id)
            ?? container.decodeIfPresent(String.self, forKey: .meetingId)
            ?? UUID().uuidString
        title = try container.decodeIfPresent(String.self, forKey: .title)
        startedAt = try container.decodeIfPresent(String.self, forKey: .startedAt)
        endedAt = try container.decodeIfPresent(String.self, forKey: .endedAt)
        durationSec = decodeFlexibleDouble(container, forKey: .durationSec)
        appSource = try container.decodeIfPresent(String.self, forKey: .appSource)
        audioPath = try container.decodeIfPresent(String.self, forKey: .audioPath)
        markdownPath = try container.decodeIfPresent(String.self, forKey: .markdownPath)
        status = try container.decodeIfPresent(String.self, forKey: .status)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encodeIfPresent(title, forKey: .title)
        try container.encodeIfPresent(startedAt, forKey: .startedAt)
        try container.encodeIfPresent(endedAt, forKey: .endedAt)
        try container.encodeIfPresent(durationSec, forKey: .durationSec)
        try container.encodeIfPresent(appSource, forKey: .appSource)
        try container.encodeIfPresent(audioPath, forKey: .audioPath)
        try container.encodeIfPresent(markdownPath, forKey: .markdownPath)
        try container.encodeIfPresent(status, forKey: .status)
    }
}

struct MeetingDetail: Codable, Equatable, Identifiable {
    var id: String
    var title: String?
    var startedAt: String?
    var endedAt: String?
    var durationSec: Double?
    var appSource: String?
    var audioPath: String?
    var markdownPath: String?
    var status: String?
    var segments: [Segment]?
    var notes: AINotes?

    enum CodingKeys: String, CodingKey {
        case id
        case meetingId = "meeting_id"
        case title
        case startedAt = "started_at"
        case endedAt = "ended_at"
        case durationSec = "duration_sec"
        case appSource = "app_source"
        case audioPath = "audio_path"
        case markdownPath = "markdown_path"
        case status
        case segments
        case notes
        case aiNotes = "ai_notes"
        case meeting
    }

    var displayTitle: String {
        if let title, !title.isEmpty { return title }
        return startedAt.map { "Встреча \($0)" } ?? "Без названия"
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let nested = try? container.decode(MeetingSummary.self, forKey: .meeting)
        id = try container.decodeIfPresent(String.self, forKey: .id)
            ?? container.decodeIfPresent(String.self, forKey: .meetingId)
            ?? nested?.id
            ?? UUID().uuidString
        title = try container.decodeIfPresent(String.self, forKey: .title) ?? nested?.title
        startedAt = try container.decodeIfPresent(String.self, forKey: .startedAt) ?? nested?.startedAt
        endedAt = try container.decodeIfPresent(String.self, forKey: .endedAt) ?? nested?.endedAt
        durationSec = decodeFlexibleDouble(container, forKey: .durationSec) ?? nested?.durationSec
        appSource = try container.decodeIfPresent(String.self, forKey: .appSource) ?? nested?.appSource
        audioPath = try container.decodeIfPresent(String.self, forKey: .audioPath) ?? nested?.audioPath
        markdownPath = try container.decodeIfPresent(String.self, forKey: .markdownPath) ?? nested?.markdownPath
        status = try container.decodeIfPresent(String.self, forKey: .status) ?? nested?.status
        segments = try container.decodeIfPresent([Segment].self, forKey: .segments)
        notes = try container.decodeIfPresent(AINotes.self, forKey: .notes)
            ?? container.decodeIfPresent(AINotes.self, forKey: .aiNotes)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encodeIfPresent(title, forKey: .title)
        try container.encodeIfPresent(startedAt, forKey: .startedAt)
        try container.encodeIfPresent(endedAt, forKey: .endedAt)
        try container.encodeIfPresent(durationSec, forKey: .durationSec)
        try container.encodeIfPresent(appSource, forKey: .appSource)
        try container.encodeIfPresent(audioPath, forKey: .audioPath)
        try container.encodeIfPresent(markdownPath, forKey: .markdownPath)
        try container.encodeIfPresent(status, forKey: .status)
        try container.encodeIfPresent(segments, forKey: .segments)
        try container.encodeIfPresent(notes, forKey: .aiNotes)
    }
}

// MARK: - Search chat

struct SearchSource: Codable, Equatable, Identifiable {
    var segmentId: Int?
    var meetingId: String?
    var title: String?
    var meetingTitle: String?
    var date: String?
    var startedAt: String?
    var speaker: String?
    var text: String?
    var snippet: String?
    var startMs: Double?
    var score: Double?

    enum CodingKeys: String, CodingKey {
        case segmentId = "segment_id"
        case meetingId = "meeting_id"
        case title
        case meetingTitle = "meeting_title"
        case date
        case startedAt = "started_at"
        case speaker
        case text
        case snippet
        case startMs = "start_ms"
        case score
    }

    var id: String {
        if let segmentId {
            return "\(meetingId ?? "")-\(segmentId)"
        }
        return [
            meetingId ?? "",
            title ?? meetingTitle ?? "",
            snippet ?? text ?? "",
            String(startMs ?? 0),
        ].joined(separator: "|")
    }

    var displayTitle: String {
        if let title, !title.isEmpty { return title }
        if let meetingTitle, !meetingTitle.isEmpty { return meetingTitle }
        if let meetingId, !meetingId.isEmpty { return meetingId }
        return "Встреча"
    }

    var displaySnippet: String? {
        if let snippet, !snippet.isEmpty { return snippet }
        if let text, !text.isEmpty { return text }
        return nil
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        segmentId = decodeFlexibleInt(container, forKey: .segmentId)
        meetingId = try container.decodeIfPresent(String.self, forKey: .meetingId)
        title = try container.decodeIfPresent(String.self, forKey: .title)
        meetingTitle = try container.decodeIfPresent(String.self, forKey: .meetingTitle)
        date = try container.decodeIfPresent(String.self, forKey: .date)
        startedAt = try container.decodeIfPresent(String.self, forKey: .startedAt)
        speaker = try container.decodeIfPresent(String.self, forKey: .speaker)
        text = try container.decodeIfPresent(String.self, forKey: .text)
        snippet = try container.decodeIfPresent(String.self, forKey: .snippet)
        startMs = decodeFlexibleDouble(container, forKey: .startMs)
        score = decodeFlexibleDouble(container, forKey: .score)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(segmentId, forKey: .segmentId)
        try container.encodeIfPresent(meetingId, forKey: .meetingId)
        try container.encodeIfPresent(title, forKey: .title)
        try container.encodeIfPresent(meetingTitle, forKey: .meetingTitle)
        try container.encodeIfPresent(date, forKey: .date)
        try container.encodeIfPresent(startedAt, forKey: .startedAt)
        try container.encodeIfPresent(speaker, forKey: .speaker)
        try container.encodeIfPresent(text, forKey: .text)
        try container.encodeIfPresent(snippet, forKey: .snippet)
        try container.encodeIfPresent(startMs, forKey: .startMs)
        try container.encodeIfPresent(score, forKey: .score)
    }
}

struct SearchChatResponse: Codable, Equatable {
    var query: String?
    var answer: String
    var sources: [SearchSource]?
    var llmUsed: Bool?
    var meetingId: String?

    enum CodingKeys: String, CodingKey {
        case query
        case answer
        case response
        case sources
        case results
        case llmUsed = "llm_used"
        case meetingId = "meeting_id"
    }

    init(answer: String, sources: [SearchSource]? = nil, query: String? = nil, llmUsed: Bool? = nil, meetingId: String? = nil) {
        self.query = query
        self.answer = answer
        self.sources = sources
        self.llmUsed = llmUsed
        self.meetingId = meetingId
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        query = try container.decodeIfPresent(String.self, forKey: .query)
        answer = try container.decodeIfPresent(String.self, forKey: .answer)
            ?? (try container.decodeIfPresent(String.self, forKey: .response)) ?? ""
        sources = try container.decodeIfPresent([SearchSource].self, forKey: .sources)
            ?? container.decodeIfPresent([SearchSource].self, forKey: .results)
        llmUsed = try container.decodeIfPresent(Bool.self, forKey: .llmUsed)
        meetingId = try container.decodeIfPresent(String.self, forKey: .meetingId)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(query, forKey: .query)
        try container.encode(answer, forKey: .answer)
        try container.encodeIfPresent(sources, forKey: .sources)
        try container.encodeIfPresent(llmUsed, forKey: .llmUsed)
        try container.encodeIfPresent(meetingId, forKey: .meetingId)
    }
}

// MARK: - Helpers

extension MeetingSummary {
    /// Терпимо декодирует либо список встреч, либо обёртку {"meetings": [...]}.
    static func decodeList(from data: Data) throws -> [MeetingSummary] {
        let decoder = JSONDecoder()
        if let list = try? decoder.decode([MeetingSummary].self, from: data) {
            return list
        }
        struct Wrapper: Decodable {
            var meetings: [MeetingSummary]?
            var results: [MeetingSummary]?
        }
        let wrapper = try decoder.decode(Wrapper.self, from: data)
        return wrapper.meetings ?? wrapper.results ?? []
    }
}

enum LiveAskMode {
    static let missed = "missed"
    static let suggest = "suggest"
    static let custom = "custom"
}

struct TrackedActionItem: Codable, Equatable, Identifiable {
    var id: Int
    var meetingId: String
    var owner: String?
    var task: String
    var deadline: String?
    var isDone: Bool
    var createdAt: String?
    var meetingTitle: String?
    var meetingStartedAt: String?

    enum CodingKeys: String, CodingKey {
        case id
        case meetingId = "meeting_id"
        case owner
        case task
        case deadline
        case isDone = "is_done"
        case createdAt = "created_at"
        case meetingTitle = "meeting_title"
        case meetingStartedAt = "meeting_started_at"
    }
}

struct FollowUpResponse: Codable, Equatable {
    var meetingId: String
    var format: String
    var text: String

    enum CodingKeys: String, CodingKey {
        case meetingId = "meeting_id"
        case format
        case text
    }
}

struct AppSettingsDTO: Codable, Equatable {
    var callscribeDataDir: String
    var audioRetentionDays: Int
    var whisperModel: String
    var whisperLanguage: String?
    var whisperInitialPrompt: String
    var sttProvider: String?
    var parakeetModel: String?
    var groqSttModel: String?
    var groqApiKeyConfigured: Bool?
    var groqApiKeyMasked: String?
    var smallBaseUrl: String
    var smallPrimaryModel: String
    var smallFallbackModel: String
    var smallApiKeyConfigured: Bool
    var smallApiKeyMasked: String

    enum CodingKeys: String, CodingKey {
        case callscribeDataDir = "callscribe_data_dir"
        case audioRetentionDays = "audio_retention_days"
        case whisperModel = "whisper_model"
        case whisperLanguage = "whisper_language"
        case whisperInitialPrompt = "whisper_initial_prompt"
        case sttProvider = "stt_provider"
        case parakeetModel = "parakeet_model"
        case groqSttModel = "groq_stt_model"
        case groqApiKeyConfigured = "groq_api_key_configured"
        case groqApiKeyMasked = "groq_api_key_masked"
        case smallBaseUrl = "small_base_url"
        case smallPrimaryModel = "small_primary_model"
        case smallFallbackModel = "small_fallback_model"
        case smallApiKeyConfigured = "small_api_key_configured"
        case smallApiKeyMasked = "small_api_key_masked"
    }
}

struct UpdateSettingsDTO: Codable {
    var callscribeDataDir: String?
    var audioRetentionDays: Int?
    var whisperModel: String?
    var whisperLanguage: String?
    var whisperInitialPrompt: String?
    var sttProvider: String?
    var parakeetModel: String?
    var groqSttModel: String?
    var groqApiKey: String?
    var smallBaseUrl: String?
    var smallPrimaryModel: String?
    var smallFallbackModel: String?
    var smallApiKey: String?

    enum CodingKeys: String, CodingKey {
        case callscribeDataDir = "callscribe_data_dir"
        case audioRetentionDays = "audio_retention_days"
        case whisperModel = "whisper_model"
        case whisperLanguage = "whisper_language"
        case whisperInitialPrompt = "whisper_initial_prompt"
        case sttProvider = "stt_provider"
        case parakeetModel = "parakeet_model"
        case groqSttModel = "groq_stt_model"
        case groqApiKey = "groq_api_key"
        case smallBaseUrl = "small_base_url"
        case smallPrimaryModel = "small_primary_model"
        case smallFallbackModel = "small_fallback_model"
        case smallApiKey = "small_api_key"
    }
}

struct ProactiveHintResponse: Codable, Equatable {
    var meetingId: String
    var hint: String?

    enum CodingKeys: String, CodingKey {
        case meetingId = "meeting_id"
        case hint
    }
}

struct StatsDTO: Codable, Equatable {
    var totalMeetings: Int
    var totalDurationSec: Int
    var openActionItems: Int
    var doneActionItems: Int
    var micDurationMs: Int
    var systemDurationMs: Int
    var micSharePct: Double
    var systemSharePct: Double

    enum CodingKeys: String, CodingKey {
        case totalMeetings = "total_meetings"
        case totalDurationSec = "total_duration_sec"
        case openActionItems = "open_action_items"
        case doneActionItems = "done_action_items"
        case micDurationMs = "mic_duration_ms"
        case systemDurationMs = "system_duration_ms"
        case micSharePct = "mic_share_pct"
        case systemSharePct = "system_share_pct"
    }
}

struct BackupResponse: Codable, Equatable {
    var backupPath: String
    var filesCount: Int
    var sizeBytes: Int

    enum CodingKeys: String, CodingKey {
        case backupPath = "backup_path"
        case filesCount = "files_count"
        case sizeBytes = "size_bytes"
    }
}
