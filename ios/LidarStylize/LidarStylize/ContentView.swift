import SwiftUI

struct ContentView: View {
    @StateObject private var state = AppState()

    var body: some View {
        ZStack(alignment: .bottom) {
            ARMetalView(state: state)
                .ignoresSafeArea()

            VStack(alignment: .leading, spacing: 10) {
                Text(state.hud)
                    .font(.system(.caption, design: .monospaced))
                    .foregroundStyle(.white)
                Picker("View", selection: $state.mode) {
                    ForEach(ViewMode.allCases) { mode in
                        Text(mode.title).tag(mode)
                    }
                }
                .pickerStyle(.segmented)
                HStack {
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
                        Picker("Compute", selection: $state.compute) {
                            ForEach(ComputeChoice.allCases) { choice in
                                Text(choice.title).tag(choice)
                            }
                        }
                        .pickerStyle(.menu)
                    }
                    Spacer()
                    Toggle("Smoothed depth", isOn: $state.useSmoothedDepth)
                        .labelsHidden()
                    Text("Smooth depth")
                        .font(.caption)
                        .foregroundStyle(.white)
                }
                .tint(.white)
            }
            .padding(12)
            .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 14))
            .padding()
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
}
