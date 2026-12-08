import SwiftUI

struct ContentView: View {
    @StateObject private var state = AppState()
    /// The control panel can be folded away to see the whole picture; the button stays in the corner.
    @State private var panelOpen = true

    var body: some View {
        ZStack(alignment: .bottomTrailing) {
            ARMetalView(state: state)
                .ignoresSafeArea()

            if panelOpen {
                panel
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            } else {
                Button {
                    withAnimation(.easeInOut(duration: 0.2)) { panelOpen = true }
                } label: {
                    Image(systemName: "slider.horizontal.3")
                        .font(.title3)
                        .foregroundStyle(.white)
                        .padding(14)
                        .background(.black.opacity(0.55), in: Circle())
                }
                .accessibilityLabel("Show controls")
                .padding()
                .transition(.opacity)
            }
        }
        .overlay {
            if let message = state.fatalMessage {
                Text(message)
                    .multilineTextAlignment(.center)
                    .padding()
                    .background(.red.opacity(0.85), in: RoundedRectangle(cornerRadius: 12))
                    .foregroundStyle(.white)
                    .padding()
            }
        }
    }

    private var panel: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top) {
                Text(state.hud)
                    .font(.system(.caption, design: .monospaced))
                    .foregroundStyle(.white)
                Spacer(minLength: 0)
                Button {
                    withAnimation(.easeInOut(duration: 0.2)) { panelOpen = false }
                } label: {
                    Image(systemName: "chevron.down.circle.fill")
                        .font(.title2)
                        .foregroundStyle(.white.opacity(0.8))
                }
                .accessibilityLabel("Hide controls")
            }
            Picker("View", selection: $state.mode) {
                ForEach(ViewMode.allCases) { mode in
                    Text(mode.title).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            HStack(spacing: 4) {
                if state.styles.isEmpty {
                    Text("No style models: run ios/tools/export_coreml.py")
                        .font(.caption)
                        .foregroundStyle(.yellow)
                } else {
                    Picker("Style", selection: $state.style) {
                        ForEach(state.styles, id: \.self) { style in
                            Text(AppState.displayName(style)).tag(style)
                        }
                    }
                    .pickerStyle(.menu)
                    .fixedSize()            // keep the selected name on one line
                    Picker("Compute", selection: $state.compute) {
                        ForEach(ComputeChoice.allCases) { choice in
                            Text(choice.title).tag(choice)
                        }
                    }
                    .pickerStyle(.menu)
                    .fixedSize()
                }
                Spacer(minLength: 0)
            }
            .tint(.white)
            HStack(spacing: 8) {
                Toggle("Text fix", isOn: $state.textRepair)
                Toggle("Boxes", isOn: $state.showBoxes)
                Toggle("Smooth", isOn: $state.useSmoothedDepth)
                Picker("Temporal", selection: $state.temporal) {
                    ForEach(TemporalChoice.allCases) { choice in
                        Text(choice.title).tag(choice)
                    }
                }
                .pickerStyle(.menu)
                .fixedSize()
            }
            .toggleStyle(.button)
            .font(.caption)
            .tint(.white)
        }
        .padding(12)
        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 14))
        .padding()
    }
}
