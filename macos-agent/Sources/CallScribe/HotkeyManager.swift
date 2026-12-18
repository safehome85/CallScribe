import Carbon
import Foundation

/// Глобальный хоткей Option+Shift+R (⌥⇧R) через Carbon RegisterEventHotKey.
/// Работает из любого приложения: переключает запись.
final class HotkeyManager {
    var onToggle: (() -> Void)?
    /// Вызывается, если регистрацию хоткея не удалось выполнить (например, занят другим приложением).
    var onInstallError: ((String) -> Void)?
    private(set) var isInstalled = false

    private var hotKeyRef: EventHotKeyRef?
    private var eventHandlerRef: EventHandlerRef?

    private static let signature: FourCharCode = 0x434C5343 // 'CLSC'
    private static let keyID: UInt32 = 1

    func install() {
        guard eventHandlerRef == nil else { return }

        var eventType = EventTypeSpec(
            eventClass: OSType(kEventClassKeyboard),
            eventKind: UInt32(kEventHotKeyPressed)
        )
        let userData = Unmanaged.passUnretained(self).toOpaque()

        let installStatus = InstallEventHandler(
            GetApplicationEventTarget(),
            { _, _, userData in
                guard let userData else { return noErr }
                let manager = Unmanaged<HotkeyManager>.fromOpaque(userData).takeUnretainedValue()
                DispatchQueue.main.async {
                    manager.onToggle?()
                }
                return noErr
            },
            1,
            &eventType,
            userData,
            &eventHandlerRef
        )
        guard installStatus == noErr else {
            onInstallError?("Не удалось установить обработчик хоткея (ошибка \(installStatus))")
            return
        }

        let hotKeyID = EventHotKeyID(signature: Self.signature, id: Self.keyID)
        let modifiers = UInt32(optionKey | shiftKey)
        let registerStatus = RegisterEventHotKey(
            UInt32(kVK_ANSI_R),
            modifiers,
            hotKeyID,
            GetApplicationEventTarget(),
            0,
            &hotKeyRef
        )
        guard registerStatus == noErr else {
            onInstallError?("Глобальный хоткей ⌥⇧R занят другим приложением, запись можно включать из меню.")
            return
        }
        isInstalled = true
    }

    func uninstall() {
        if let hotKeyRef {
            UnregisterEventHotKey(hotKeyRef)
            self.hotKeyRef = nil
        }
        if let eventHandlerRef {
            RemoveEventHandler(eventHandlerRef)
            self.eventHandlerRef = nil
        }
        isInstalled = false
    }

    deinit {
        uninstall()
    }
}
