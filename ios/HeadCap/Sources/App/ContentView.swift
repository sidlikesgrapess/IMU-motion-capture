import SwiftUI

struct ContentView: View {
    @AppStorage("hostIP") private var hostIP = ""
    @StateObject private var model = HeadCapModel()
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        NavigationStack {
            Form {
                Section("Host PC") {
                    TextField("Host IP (e.g. 192.168.1.20)", text: $hostIP)
                        .keyboardType(.numbersAndPunctuation)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    Text("Sends to UDP \(String(HCAP.hostPort)); answers pings on UDP \(String(HCAP.pingPort)). "
                         + "If empty, the IP is filled from the first ping the PC sends.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }

                Section {
                    Button {
                        if model.isStreaming {
                            model.stop()
                        } else {
                            model.start(host: hostIP)
                        }
                    } label: {
                        Text(model.isStreaming ? "Stop" : "Start streaming")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(model.isStreaming ? Color.red : Color.accentColor)
                }

                if let message = model.message {
                    Section {
                        Text(message).foregroundStyle(.red)
                    }
                }
                if model.thermalState == .serious || model.thermalState == .critical {
                    Section {
                        Text("Device is hot (\(model.thermalState.displayName)). ARKit may throttle. Stop, cool the phone, and keep the preview off.")
                            .foregroundStyle(.orange)
                    }
                }

                Section("Status") {
                    LabeledContent("Tracking") {
                        Text(model.trackingText).foregroundStyle(model.trackingLevel.color)
                    }
                    LabeledContent("Face") {
                        HStack(spacing: 6) {
                            Circle()
                                .fill(model.faceTracked ? Color.green : Color.red)
                                .frame(width: 10, height: 10)
                            Text(model.faceTracked ? "tracked" : "not tracked")
                        }
                    }
                    LabeledContent("Send rate") {
                        Text(String(format: "%.1f pkt/s", model.sendRateHz))
                            .monospacedDigit()
                    }
                    LabeledContent("Dropped") { Text("\(model.droppedPackets)").monospacedDigit() }
                    LabeledContent("Thermal") {
                        Text(model.thermalState.displayName).foregroundStyle(model.thermalState.level.color)
                    }
                    LabeledContent("Pings answered") { Text("\(model.pingsAnswered)").monospacedDigit() }
                    LabeledContent("Uplink") { Text(model.networkStatus).multilineTextAlignment(.trailing) }
                    LabeledContent("Listener") { Text(model.listenerStatus).multilineTextAlignment(.trailing) }
                }
                .font(.callout)

                Section("Camera preview (rear camera)") {
                    Toggle("Show preview (uses more power / heat)", isOn: $model.previewEnabled)
                    if model.previewEnabled {
                        if let image = model.previewImage {
                            Image(uiImage: image)
                                .resizable()
                                .scaledToFit()
                                .frame(maxHeight: 220)
                                .frame(maxWidth: .infinity)
                        } else {
                            Text(model.isStreaming ? "Waiting for frames..." : "Start streaming to see the preview.")
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
            .navigationTitle("HeadCap")
        }
        .onAppear { model.activate(host: hostIP) }
        .onChange(of: hostIP) { _, newValue in model.updateHost(newValue) }
        .onChange(of: model.learnedHost) { _, learned in
            if let learned, hostIP.trimmingCharacters(in: .whitespaces).isEmpty {
                hostIP = learned
            }
        }
        .onChange(of: scenePhase) { _, phase in
            switch phase {
            case .active: model.activate(host: hostIP)
            case .background: model.deactivate()
            default: break
            }
        }
    }
}

private extension StatusLevel {
    var color: Color {
        switch self {
        case .neutral: return .secondary
        case .good: return .green
        case .warning: return .orange
        case .bad: return .red
        }
    }
}
