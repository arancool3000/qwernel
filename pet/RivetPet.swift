// RivetPet: Qwernel's little corner pet. 4 Dec 2026.
// A transparent, always-on-top, non-activating panel that shows pet.html (next to this file), pinned to the bottom-right corner.
// - Clicks pass straight through everywhere except the robot itself.
// - Click the robot: mini Qwernel chat window (click again to hide). Drag: move it (remembered). Right-click: Open Qwernel / Hide for an hour / Back to the corner / Quit.
// - Reads http://127.0.0.1:4480/pet once a second (twice while a reply runs); the eyes follow the cursor.
// build: ~/Rivet/pet/build.sh
import Cocoa
import WebKit

let W: CGFloat = 300, H: CGFloat = 190
let petRect = NSRect(x: W - 106, y: 2, width: 100, height: 124)        // where the robot sits inside the window (window coords)
let eyeAt = NSPoint(x: W - 56, y: 66)                                   // 4 Dec: chip-bot eyes                                   // between the eyes (window coords)
let pageURL = URL(fileURLWithPath: NSString(string: "~/Rivet/pet/pet.html").expandingTildeInPath)

final class PetPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

final class MiniPanel: NSPanel {              // takes typing without activating the app (like Spotlight)
    override var canBecomeKey: Bool { true }
    // 4 Dec: the pet app has no Edit menu, so Cmd+C/V/X/A/Z had nowhere to go: send them to the web view ourselves
    override func performKeyEquivalent(with e: NSEvent) -> Bool {
        let f = e.modifierFlags.intersection(.deviceIndependentFlagsMask)
        guard f.contains(.command), let k = e.charactersIgnoringModifiers?.lowercased() else { return super.performKeyEquivalent(with: e) }
        let sel: Selector? = ["c": #selector(NSText.copy(_:)), "v": #selector(NSText.paste(_:)), "x": #selector(NSText.cut(_:)),
                              "a": #selector(NSResponder.selectAll(_:))][k] ?? (k == "z" ? (f.contains(.shift) ? Selector(("redo:")) : Selector(("undo:"))) : nil)
        if let sel = sel, NSApp.sendAction(sel, to: nil, from: self) { return true }
        if k == "w" { orderOut(nil); return true }        // Cmd+W hides the mini chat
        return super.performKeyEquivalent(with: e)
    }
}

final class Catcher: NSView {
    var onClick: (() -> Void)?
    var onMenu: ((NSEvent) -> Void)?
    var onMoved: (() -> Void)?
    var dragging = false
    private var start = NSPoint.zero, origin = NSPoint.zero, moved = false
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override func mouseDown(with e: NSEvent) { start = NSEvent.mouseLocation; origin = window?.frame.origin ?? .zero; moved = false; dragging = true }
    override func mouseDragged(with e: NSEvent) {
        let p = NSEvent.mouseLocation, dx = p.x - start.x, dy = p.y - start.y
        if abs(dx) + abs(dy) > 3 { moved = true }
        if moved { window?.setFrameOrigin(NSPoint(x: origin.x + dx, y: origin.y + dy)) }
    }
    override func mouseUp(with e: NSEvent) { dragging = false; if moved { onMoved?() } else { onClick?() } }
    override func rightMouseDown(with e: NSEvent) { onMenu?(e) }
}

// 4 Dec: Qwernel's own cursor. axhelper (MacControl) posts com.rivet.pet.cursor {x, y, phase} in AX coords (top-left origin);
// the cursor glides there, ripples on "click", and fades out when idle. Never takes clicks.
final class RivetCursor {
    let win: NSPanel, ring = CAShapeLayer(), arrow = CAShapeLayer()
    var hideTimer: Timer?
    let S: CGFloat = 56                                   // window size; the arrow tip sits at its centre
    init() {
        win = NSPanel(contentRect: NSRect(x: 0, y: 0, width: S, height: S), styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        win.isOpaque = false; win.backgroundColor = .clear; win.hasShadow = false; win.ignoresMouseEvents = true
        win.level = .screenSaver; win.collectionBehavior = [.canJoinAllSpaces, .stationary, .fullScreenAuxiliary, .ignoresCycle]
        let v = NSView(frame: NSRect(x: 0, y: 0, width: S, height: S)); v.wantsLayer = true
        ring.frame = v.bounds; ring.path = CGPath(ellipseIn: CGRect(x: S / 2 - 10, y: S / 2 - 10, width: 20, height: 20), transform: nil)
        ring.fillColor = NSColor(red: 1, green: 0.36, blue: 0.1, alpha: 0.25).cgColor; ring.strokeColor = NSColor(red: 1, green: 0.36, blue: 0.1, alpha: 0.9).cgColor
        ring.lineWidth = 2; ring.opacity = 0
        let p = CGMutablePath(), c = CGPoint(x: S / 2, y: S / 2)   // arrow with its tip at the centre (y up)
        p.move(to: c); p.addLine(to: CGPoint(x: c.x, y: c.y - 19)); p.addLine(to: CGPoint(x: c.x + 4.6, y: c.y - 14.6)); p.addLine(to: CGPoint(x: c.x + 8.2, y: c.y - 22))
        p.addLine(to: CGPoint(x: c.x + 11, y: c.y - 20.6)); p.addLine(to: CGPoint(x: c.x + 7.5, y: c.y - 13.4)); p.addLine(to: CGPoint(x: c.x + 13.6, y: c.y - 13.4)); p.closeSubpath()
        arrow.frame = v.bounds; arrow.path = p; arrow.fillColor = NSColor(red: 1, green: 0.36, blue: 0.1, alpha: 1).cgColor
        arrow.strokeColor = NSColor.white.cgColor; arrow.lineWidth = 1.6; arrow.lineJoin = .round
        arrow.shadowOpacity = 0.35; arrow.shadowRadius = 2.5; arrow.shadowOffset = CGSize(width: 0, height: -1)
        v.layer?.addSublayer(ring); v.layer?.addSublayer(arrow); win.contentView = v
        DistributedNotificationCenter.default().addObserver(forName: Notification.Name("com.rivet.pet.cursor"), object: nil, queue: .main) { [weak self] n in
            guard let i = n.userInfo, let x = i["x"] as? Double, let y = i["y"] as? Double else { return }
            self?.go(CGFloat(x), CGFloat(y), (i["phase"] as? String) ?? "move")
        }
    }
    func go(_ x: CGFloat, _ yTop: CGFloat, _ phase: String) {
        let h = NSScreen.screens.first?.frame.height ?? 0
        let target = NSPoint(x: x - S / 2, y: h - yTop - S / 2)
        if !win.isVisible || win.alphaValue < 0.05 {         // appear a little up-left of the target, then glide in
            win.setFrameOrigin(NSPoint(x: target.x - 70, y: target.y + 50)); win.alphaValue = 0; win.orderFrontRegardless()
        }
        NSAnimationContext.runAnimationGroup { c in
            c.duration = phase == "click" ? 0.08 : 0.22; c.timingFunction = CAMediaTimingFunction(controlPoints: 0.2, 0.8, 0.2, 1)
            win.animator().setFrame(NSRect(origin: target, size: NSSize(width: S, height: S)), display: true); win.animator().alphaValue = 1
        }
        if phase == "click" {
            let sc = CABasicAnimation(keyPath: "transform.scale"); sc.fromValue = 0.6; sc.toValue = 2.0
            let op = CABasicAnimation(keyPath: "opacity"); op.fromValue = 1; op.toValue = 0
            let g = CAAnimationGroup(); g.animations = [sc, op]; g.duration = 0.45; g.timingFunction = CAMediaTimingFunction(name: .easeOut)
            ring.add(g, forKey: "ripple")
            let tap = CABasicAnimation(keyPath: "transform.scale"); tap.fromValue = 0.85; tap.toValue = 1; tap.duration = 0.18
            arrow.add(tap, forKey: "tap")
        }
        hideTimer?.invalidate()
        hideTimer = Timer.scheduledTimer(withTimeInterval: 1.6, repeats: false) { [weak self] _ in
            NSAnimationContext.runAnimationGroup { c in c.duration = 0.35; self?.win.animator().alphaValue = 0 }
        }
    }
}

final class App: NSObject, NSApplicationDelegate {
    var panel: PetPanel!
    var web: WKWebView!
    var catcher: Catcher!
    var lastMouse = NSPoint(x: -1, y: -1), inside = false, busy = false, polling = false
    var hiddenUntil: Date?
    var mini: MiniPanel?
    var cursor: RivetCursor?
    var miniWeb: WKWebView?

    func applicationDidFinishLaunching(_ n: Notification) {
        panel = PetPanel(contentRect: NSRect(x: 0, y: 0, width: W, height: H), styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        panel.isOpaque = false; panel.backgroundColor = .clear; panel.hasShadow = false
        panel.level = .floating; panel.hidesOnDeactivate = false; panel.isMovable = false
        panel.collectionBehavior = [.canJoinAllSpaces, .stationary, .fullScreenAuxiliary, .ignoresCycle]
        panel.ignoresMouseEvents = true

        let cfg = WKWebViewConfiguration()
        web = WKWebView(frame: NSRect(x: 0, y: 0, width: W, height: H), configuration: cfg)
        web.setValue(false, forKey: "drawsBackground")
        web.loadFileURL(pageURL, allowingReadAccessTo: pageURL.deletingLastPathComponent())
        let root = NSView(frame: NSRect(x: 0, y: 0, width: W, height: H))
        root.addSubview(web)
        catcher = Catcher(frame: petRect)
        catcher.onClick = { [weak self] in self?.toggleMini() }
        catcher.onMenu = { [weak self] e in self?.showMenu(e) }
        catcher.onMoved = { [weak self] in self?.savePos() }
        root.addSubview(catcher)
        panel.contentView = root
        placePanel()
        panel.orderFrontRegardless()
        cursor = RivetCursor()

        Timer.scheduledTimer(withTimeInterval: 1.0 / 20, repeats: true) { [weak self] _ in self?.trackMouse() }
        Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] t in self?.tick() }
        NotificationCenter.default.addObserver(forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main) { [weak self] _ in self?.placePanel() }
    }

    // MARK: position
    func corner() -> NSPoint {
        let vf = (NSScreen.main ?? NSScreen.screens[0]).visibleFrame
        return NSPoint(x: vf.maxX - W - 6, y: vf.minY + 4)
    }
    func placePanel() {
        var o = corner()
        if let s = UserDefaults.standard.string(forKey: "pos") {
            let p = NSPointFromString(s)
            let r = NSRect(x: p.x + petRect.minX, y: p.y + petRect.minY, width: petRect.width, height: petRect.height)
            if NSScreen.screens.contains(where: { $0.visibleFrame.intersects(r) }) { o = p }
        }
        panel.setFrameOrigin(o)
    }
    func savePos() { UserDefaults.standard.set(NSStringFromPoint(panel.frame.origin), forKey: "pos") }

    // MARK: mouse: click-through except on the robot, eyes follow the cursor
    func trackMouse() {
        guard panel.isVisible else { return }
        let m = NSEvent.mouseLocation
        if m == lastMouse && !catcher.dragging { return }
        lastMouse = m
        let f = panel.frame
        let local = NSPoint(x: m.x - f.minX, y: m.y - f.minY)
        let over = petRect.contains(local) || catcher.dragging
        if over != inside {
            inside = over
            panel.ignoresMouseEvents = !over
            web.evaluateJavaScript("pet.hover(\(over))", completionHandler: nil)
        }
        let ex = f.minX + eyeAt.x, ey = f.minY + eyeAt.y
        let dx = m.x - ex, dy = m.y - ey, d = max(1, (dx * dx + dy * dy).squareRoot())
        let k = min(1, d / 260) / d
        web.evaluateJavaScript(String(format: "pet.look(%.3f,%.3f)", dx * k, -dy * k), completionHandler: nil)
    }

    // MARK: status from Qwernel
    var tickN = 0
    func tick() {
        tickN += 1
        if let h = hiddenUntil {
            if Date() < h { return }
            hiddenUntil = nil; panel.orderFrontRegardless()
        }
        if !busy && tickN % 2 == 1 { return }           // once a second when idle, twice while working
        if polling { return }
        polling = true
        var req = URLRequest(url: URL(string: "http://127.0.0.1:4480/pet")!, timeoutInterval: 2)
        req.setValue("1", forHTTPHeaderField: "X-Rivet")
        URLSession.shared.dataTask(with: req) { [weak self] data, resp, _ in
            var js = "{\"up\":false}"
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            if code == 200, let d = data, var o = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] {
                o["up"] = true
                if let j = try? JSONSerialization.data(withJSONObject: o), let s = String(data: j, encoding: .utf8) { js = s }
                self?.busy = (o["busy"] as? Bool) ?? false
            } else if code > 0 {
                js = "{\"up\":true,\"busy\":false}"           // an older Qwernel without /pet: just be idle
                self?.busy = false
            } else { self?.busy = false }
            DispatchQueue.main.async {
                self?.polling = false
                self?.web.evaluateJavaScript("window.pet&&pet.state(\(js))", completionHandler: nil)
            }
        }.resume()
    }

    // MARK: mini chat (4 Dec): the real Qwernel page in a small floating window above the pet
    func toggleMini() {
        if let m = mini, m.isVisible { m.orderOut(nil); return }
        if mini == nil {
            let saved = NSSize(width: 400, height: 620)                          // 4 Dec (the owner): fixed size, not resizable
            let m = MiniPanel(contentRect: NSRect(origin: .zero, size: saved),
                              styleMask: [.titled, .closable, .fullSizeContentView, .nonactivatingPanel, .utilityWindow], backing: .buffered, defer: false)
            m.title = "Qwernel"; m.titlebarAppearsTransparent = true; m.titleVisibility = .hidden
            m.isFloatingPanel = false; m.level = .normal; m.hidesOnDeactivate = false; m.becomesKeyOnlyIfNeeded = false   // 4 Dec: a normal window: other apps (and full-screen apps) go in front of it
            m.collectionBehavior = [.moveToActiveSpace]
            m.isReleasedWhenClosed = false
            let w = WKWebView(frame: NSRect(origin: .zero, size: saved), configuration: WKWebViewConfiguration())
            w.autoresizingMask = [.width, .height]
            w.load(URLRequest(url: URL(string: "http://127.0.0.1:4480/?mini=1")!))
            m.contentView = w
            mini = m; miniWeb = w
        }
        guard let m = mini else { return }
        // sit just above the robot, right edges lined up, kept on screen
        let pf = panel.frame, sz = m.frame.size
        var o = NSPoint(x: pf.minX + petRect.maxX - sz.width, y: pf.minY + petRect.maxY + 4)
        if let vf = (panel.screen ?? NSScreen.main)?.visibleFrame {
            o.x = min(max(o.x, vf.minX + 6), vf.maxX - sz.width - 6)
            if o.y + sz.height > vf.maxY - 6 { o.y = max(vf.minY + 6, pf.minY - sz.height - 4) }
        }
        m.setFrameOrigin(o)
        if let w = miniWeb, w.url == nil || w.isLoading == false && (w.title ?? "").isEmpty {
            w.load(URLRequest(url: URL(string: "http://127.0.0.1:4480/?mini=1")!))     // Qwernel was down last time: try again
        }
        m.makeKeyAndOrderFront(nil)
    }

    // MARK: actions
    @objc func openRivet() {
        let u = URL(fileURLWithPath: "/Applications/Rivet.app")
        NSWorkspace.shared.openApplication(at: u, configuration: NSWorkspace.OpenConfiguration(), completionHandler: nil)
    }
    @objc func hideHour() { hiddenUntil = Date().addingTimeInterval(3600); panel.orderOut(nil) }
    @objc func toCorner() { UserDefaults.standard.removeObject(forKey: "pos"); panel.setFrameOrigin(corner()) }
    @objc func quit() { NSApp.terminate(nil) }
    @objc func miniFromMenu() { if mini?.isVisible != true { toggleMini() } }
    func showMenu(_ e: NSEvent) {
        let m = NSMenu()
        for (t, s) in [("Mini chat", #selector(miniFromMenu)), ("Open full Qwernel", #selector(openRivet)), ("Hide for an hour", #selector(hideHour)), ("Back to the corner", #selector(toCorner))] as [(String, Selector)] {
            let i = NSMenuItem(title: t, action: s, keyEquivalent: ""); i.target = self; m.addItem(i)
        }
        m.addItem(.separator())
        let q = NSMenuItem(title: "Quit pet", action: #selector(quit), keyEquivalent: ""); q.target = self; m.addItem(q)
        NSMenu.popUpContextMenu(m, with: e, for: catcher)
    }
}

let app = NSApplication.shared
let delegate = App()
app.delegate = delegate
app.setActivationPolicy(.accessory)
app.run()
