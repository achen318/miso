import SwiftUI

/// Shared native colors only. Layout and typography stay in the existing views.
enum MISOTheme {
    static let background = Color("CanvasColor")
    static let photoPadding = Color("StageColor")
    static let text = Color("InkColor")
    static let secondaryText = Color("SecondaryInkColor")
    static let selection = Color("SelectionColor")
}

@main
struct MISOApp: App {
    var body: some Scene {
        WindowGroup {
            StudioView()
                .tint(.accentColor)
        }
    }
}
