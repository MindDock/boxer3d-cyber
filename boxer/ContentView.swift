//
//  ContentView.swift
//  boxer
//
//  Created by Bharath Kumar Adinarayan on 09.04.26.
//

import SwiftUI

struct ContentView: View {
    @StateObject private var viewModel = ARViewModel()
    @State private var showInsightKeySheet = false
    @State private var openAIKeyDraft: String = UserDefaults.standard.string(forKey: "boxer3d_openai_api_key") ?? ""

    var body: some View {
        ZStack {
            ARViewContainer(viewModel: viewModel)

            VStack {
                HStack {
                    Button {
                        openAIKeyDraft = UserDefaults.standard.string(forKey: "boxer3d_openai_api_key") ?? ""
                        showInsightKeySheet = true
                    } label: {
                        Image(systemName: "key.fill")
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(.white.opacity(0.85))
                            .padding(10)
                            .background(.black.opacity(0.45))
                            .clipShape(Circle())
                    }
                    .padding(.leading, 14)
                    .padding(.top, 52)
                    Spacer()
                }
                Spacer()
            }

            // Detection cards at bottom left
            if !viewModel.detections.isEmpty {
                VStack {
                    Spacer()
                    HStack {
                        VStack(alignment: .leading, spacing: 6) {
                            ForEach(Array(viewModel.detections.enumerated()), id: \.element.id) { i, det in
                                DetectionCard(detection: det, color: boxColor(i))
                            }
                            Button(action: { viewModel.clearBoxes() }) {
                                HStack(spacing: 6) {
                                    Image(systemName: "trash")
                                        .font(.system(size: 12))
                                    Text("Clear all")
                                        .font(.system(size: 13, weight: .medium))
                                }
                                .foregroundColor(.white)
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(.red.opacity(0.7))
                                .cornerRadius(6)
                            }
                        }
                        .padding(.leading, 16)
                        Spacer()
                    }
                    .padding(.bottom, 80)
                }
            }

            // Confidence slider bottom right
            VStack {
                Spacer()
                HStack {
                    Spacer()
                    VStack(spacing: 2) {
                        Text(String(format: "conf: %.1f", viewModel.confidenceThreshold))
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(.white.opacity(0.7))
                        Slider(value: $viewModel.confidenceThreshold, in: 0.1...0.9, step: 0.1)
                            .frame(width: 120)
                            .tint(.white)
                    }
                }
                .padding(.trailing, 20)
                .padding(.bottom, 30)
            }

            // Capture button right centre + tip
            HStack {
                Spacer()
                Text(viewModel.status)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundColor(.white.opacity(0.8))
                    .padding(.trailing, 12)
                Button(action: { viewModel.detectNow() }) {
                    ZStack {
                        Circle()
                            .fill(.white)
                            .frame(width: 70, height: 70)
                        Circle()
                            .fill(viewModel.isProcessing ? .gray : .blue)
                            .frame(width: 60, height: 60)
                        if viewModel.isProcessing {
                            ProgressView()
                                .tint(.white)
                        } else {
                            Image(systemName: "cube.transparent.fill")
                                .font(.system(size: 24))
                                .foregroundColor(.white)
                        }
                    }
                }
                .disabled(viewModel.isProcessing)
                .padding(.trailing, 20)
            }
        }
        .sheet(isPresented: $showInsightKeySheet) {
            NavigationStack {
                Form {
                    Section {
                        Text("Optional: add an OpenAI API key for richer on-box blurbs. Without a key, Wikipedia summaries are used (English).")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                    Section("OpenAI API key") {
                        SecureField("sk-…", text: $openAIKeyDraft)
                            .textContentType(.password)
                            .autocorrectionDisabled()
                    }
                }
                .navigationTitle("Insight uplink")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) {
                        Button("Close") { showInsightKeySheet = false }
                    }
                    ToolbarItem(placement: .confirmationAction) {
                        Button("Save") {
                            let trimmed = openAIKeyDraft.trimmingCharacters(in: .whitespacesAndNewlines)
                            if trimmed.isEmpty {
                                UserDefaults.standard.removeObject(forKey: "boxer3d_openai_api_key")
                            } else {
                                UserDefaults.standard.set(trimmed, forKey: "boxer3d_openai_api_key")
                            }
                            showInsightKeySheet = false
                        }
                    }
                }
            }
            .presentationDetents([.medium])
        }
    }
}

struct DetectionCard: View {
    let detection: DetectionInfo
    let color: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Circle()
                    .fill(color)
                    .frame(width: 10, height: 10)
                Text(detection.label)
                    .font(.system(size: 13, weight: .bold))
                    .foregroundColor(.white)
                Text(String(format: "%.0f×%.0f×%.0f",
                            detection.size.x * 100,
                            detection.size.y * 100,
                            detection.size.z * 100))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundColor(.white.opacity(0.7))
                Text("cm")
                    .font(.system(size: 11))
                    .foregroundColor(.white.opacity(0.5))
                if detection.insightLoading {
                    ProgressView()
                        .scaleEffect(0.7)
                        .tint(.white)
                }
            }
            if let insight = detection.insight, !insight.isEmpty {
                Text(insight)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundColor(.white.opacity(0.82))
                    .lineLimit(5)
                if let src = detection.insightSource {
                    Text(src.uppercased())
                        .font(.system(size: 9, weight: .medium, design: .monospaced))
                        .foregroundColor(color.opacity(0.9))
                }
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(.black.opacity(0.6))
        .cornerRadius(6)
    }
}

/// Matches accent order in `ARViewModel.placeBoxes`.
func boxColor(_ index: Int) -> Color {
    let colors: [Color] = [.cyan, .pink, .yellow]
    return colors[index % colors.count]
}
