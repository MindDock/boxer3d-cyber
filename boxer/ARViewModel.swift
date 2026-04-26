import Foundation
import ARKit
import Combine
import SceneKit
import simd
import UIKit

struct DetectionInfo: Identifiable {
    let id: UUID
    let label: String
    let size: simd_float3
    let confidence: Float
    var insight: String?
    var insightSource: String?
    var insightLoading: Bool
}

@MainActor
final class ARViewModel: ObservableObject {
    @Published var status: String = "Initializing..."
    @Published var isProcessing: Bool = false
    @Published var detections: [DetectionInfo] = []
    @Published var confidenceThreshold: Float = 0.8
    @Published var isModelReady: Bool = false

    var sceneView: ARSCNView?
    private var boxerNet: BoxerNet?
    private var yoloDetector: YOLODetector?
    private var boxNodes: [SCNNode] = []
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    func setup(sceneView: ARSCNView) {
        self.sceneView = sceneView
        Task.detached { await self.loadModelsInBackground() }
    }

    nonisolated private func loadModelsInBackground() async {
        let yoloPath = Bundle.main.path(forResource: "yolo11n", ofType: "onnx")
        let boxerPath = Bundle.main.path(forResource: "BoxerNet", ofType: "onnx")

        await MainActor.run { self.status = "Loading YOLO..." }
        guard let yoloPath else {
            await MainActor.run { self.status = "yolo11n.onnx not found" }
            return
        }
        let yolo: YOLODetector
        do {
            yolo = try autoreleasepool { try YOLODetector(modelPath: yoloPath) }
        }
        catch {
            await MainActor.run { self.status = "YOLO failed: \(error.localizedDescription)" }
            return
        }

        await MainActor.run { self.status = "Loading BoxerNet..." }
        guard let boxerPath else {
            await MainActor.run { self.status = "BoxerNet.onnx not found" }
            return
        }
        let boxer: BoxerNet
        do {
            boxer = try autoreleasepool { try BoxerNet(modelPath: boxerPath) }
        }
        catch {
            await MainActor.run { self.status = "BoxerNet failed: \(error.localizedDescription)" }
            return
        }

        await MainActor.run {
            self.yoloDetector = yolo
            self.boxerNet = boxer
            self.isModelReady = true
            self.status = "Ready — tap Detect 3D"
        }
    }

    func detectNow() {
        guard let sceneView, let frame = sceneView.session.currentFrame,
              let boxerNet, let yoloDetector else {
            status = "Not ready"; return
        }
        guard frame.sceneDepth != nil else {
            status = "No LiDAR depth"; return
        }

        isProcessing = true
        status = "Detecting..."

        let ciContext = self.ciContext
        let capturedImage = frame.capturedImage
        let sceneDepth = frame.sceneDepth!.depthMap
        let cameraIntrinsics = frame.camera.intrinsics
        let imageResolution = frame.camera.imageResolution
        let cameraTransform = frame.camera.transform
        let confThreshold = self.confidenceThreshold

        Task.detached {
            do {
                let results = try await self.runPipeline(
                    capturedImage: capturedImage,
                    sceneDepth: sceneDepth,
                    cameraIntrinsics: cameraIntrinsics,
                    imageResolution: imageResolution,
                    cameraTransform: cameraTransform,
                    boxer: boxerNet,
                    yolo: yoloDetector,
                    ciContext: ciContext,
                    confThreshold: confThreshold
                )
                await MainActor.run {
                    self.placeBoxes(results, in: sceneView)
                    self.isProcessing = false
                }
            } catch {
                await MainActor.run {
                    self.status = "Error: \(error.localizedDescription)"
                    self.isProcessing = false
                }
            }
        }
    }

    nonisolated private func runPipeline(
        capturedImage: CVPixelBuffer,
        sceneDepth: CVPixelBuffer,
        cameraIntrinsics: simd_float3x3,
        imageResolution: CGSize,
        cameraTransform: simd_float4x4,
        boxer: BoxerNet,
        yolo: YOLODetector,
        ciContext: CIContext,
        confThreshold: Float
    ) async throws -> [Detection3D] {
        let (boxerImage, _, _) = autoreleasepool {
            pixelBufferToFloatArray(capturedImage, targetSize: BoxerNet.imageSize, ciContext: ciContext)
        }

        let (yoloImage, _, _) = downsampleCHW(boxerImage, from: BoxerNet.imageSize, to: 640)

        let yoloBoxes = try yolo.detect(image: yoloImage, imageWidth: 640, imageHeight: 640)
        guard !yoloBoxes.isEmpty else {
            await MainActor.run { self.status = "No objects detected" }
            return []
        }
        let topBoxes = Array(yoloBoxes.sorted { $0.score > $1.score }.prefix(3))

        let scale = Float(BoxerNet.imageSize) / 640.0
        let boxes2D = topBoxes.map { box in
            Box2D(xmin: box.xmin * scale, ymin: box.ymin * scale,
                  xmax: box.xmax * scale, ymax: box.ymax * scale,
                  label: box.label, score: box.score)
        }

        let depthMap = extractDepthMapFlat(sceneDepth)
        let depthW = CVPixelBufferGetWidth(sceneDepth)
        let depthH = CVPixelBufferGetHeight(sceneDepth)
        let intrinsics = scaleIntrinsicsWithCrop(
            cameraIntrinsics,
            from: imageResolution,
            toSize: BoxerNet.imageSize
        )

        let detections = try boxer.predict(
            image: boxerImage, depthMapFlat: depthMap, depthW: depthW, depthH: depthH,
            intrinsics: intrinsics,
            imageResolution: imageResolution,
            cameraTransform: cameraTransform, boxes2D: boxes2D,
            confidenceThreshold: confThreshold
        )

        await MainActor.run { self.status = "Ready" }
        return detections
    }

    private func placeBoxes(_ results: [Detection3D], in sceneView: ARSCNView) {
        clearBoxes()

        let accents: [UIColor] = [
            UIColor(red: 0.15, green: 0.98, blue: 1.0, alpha: 1),
            UIColor(red: 1.0, green: 0.2, blue: 0.82, alpha: 1),
            UIColor(red: 1.0, green: 0.88, blue: 0.15, alpha: 1),
        ]

        for (i, det) in results.enumerated() {
            let accent = accents[i % accents.count]
            let detId = UUID()
            let label = det.label ?? "object"
            let sizeStr = String(format: "%.0f×%.0f×%.0f cm",
                                 det.size.x * 100, det.size.y * 100, det.size.z * 100)

            let box = SCNBox(width: CGFloat(det.size.x), height: CGFloat(det.size.y),
                             length: CGFloat(det.size.z), chamferRadius: 0)
            let node = SCNNode(geometry: box)
            node.name = detId.uuidString
            node.simdWorldTransform = det.worldTransform

            CyberBoxVisuals.attach(to: node, size: det.size, accent: accent, yawPhase: det.yaw)

            addCyberHudLabel(
                title: label,
                sizeLine: sizeStr,
                subtitle: "◆ UPLINK / QUERYING NET ◆",
                to: node,
                offset: det.size.y / 2 + 0.04
            )

            sceneView.scene.rootNode.addChildNode(node)
            boxNodes.append(node)

            detections.append(DetectionInfo(
                id: detId,
                label: label,
                size: det.size,
                confidence: det.confidence,
                insight: nil,
                insightSource: nil,
                insightLoading: true
            ))

            Task.detached {
                let (text, source) = await ObjectInsightService.fetchInsight(forLabel: label)
                let clipped = Self.clipInsightText(text)
                await MainActor.run {
                    self.applyInsight(detId: detId, text: clipped, source: source, title: label, sizeLine: sizeStr)
                }
            }
        }
    }

    private func applyInsight(detId: UUID, text: String, source: String, title: String, sizeLine: String) {
        if let idx = detections.firstIndex(where: { $0.id == detId }) {
            var d = detections[idx]
            d.insight = text
            d.insightSource = source
            d.insightLoading = false
            detections[idx] = d
        }
        guard let node = boxNodes.first(where: { $0.name == detId.uuidString }) else { return }
        updateCyberHudLabel(on: node, title: title, sizeLine: sizeLine, body: text, source: source)
    }

    nonisolated private static func clipInsightText(_ s: String) -> String {
        let maxLen = 420
        guard s.count > maxLen else { return s }
        let idx = s.index(s.startIndex, offsetBy: maxLen)
        return String(s[..<idx]) + "…"
    }

    private func addCyberHudLabel(title: String, sizeLine: String, subtitle: String, to parent: SCNNode, offset: Float) {
        let scnText = SCNText(string: "\(title)\n\(sizeLine)\n\(subtitle)", extrusionDepth: 0.003)
        scnText.font = UIFont.monospacedSystemFont(ofSize: 0.02, weight: .semibold)
        scnText.firstMaterial?.diffuse.contents = UIColor.white
        scnText.firstMaterial?.emission.contents = UIColor.cyan.withAlphaComponent(0.45)
        scnText.flatness = 0.08
        let node = SCNNode(geometry: scnText)
        node.name = "hudLabel"
        node.position = SCNVector3(-0.08, offset, 0)
        node.constraints = [SCNBillboardConstraint()]
        parent.addChildNode(node)
    }

    private func updateCyberHudLabel(on boxNode: SCNNode, title: String, sizeLine: String, body: String, source: String) {
        guard let labelNode = boxNode.childNode(withName: "hudLabel", recursively: true),
              let g = labelNode.geometry as? SCNText else { return }
        let wrapped = Self.wrapInsight(body, lineLength: 42, maxLines: 9)
        g.string = "\(title)\n\(sizeLine)\n— \(source.uppercased()) —\n\(wrapped)"
    }

    private static func wrapInsight(_ text: String, lineLength: Int, maxLines: Int) -> String {
        var lines: [String] = []
        var line = ""
        for word in text.split(whereSeparator: { $0.isWhitespace || $0.isNewline }) {
            let w = String(word)
            if line.isEmpty { line = w }
            else if line.count + 1 + w.count <= lineLength { line += " " + w }
            else {
                lines.append(line)
                if lines.count >= maxLines { break }
                line = w
            }
        }
        if lines.count < maxLines, !line.isEmpty { lines.append(line) }
        return lines.joined(separator: "\n")
    }

    func clearBoxes() {
        boxNodes.forEach {
            $0.removeAllActions()
            $0.removeFromParentNode()
        }
        boxNodes.removeAll()
        detections.removeAll()
    }
}

func pixelBufferToFloatArray(
    _ pixelBuffer: CVPixelBuffer,
    targetSize: Int = BoxerNet.imageSize,
    ciContext: CIContext
) -> ([Float], Int, Int) {
    var ciImage = CIImage(cvPixelBuffer: pixelBuffer)

    let w = ciImage.extent.width, h = ciImage.extent.height
    let side = min(w, h)
    ciImage = ciImage.cropped(to: CGRect(x: (w - side) / 2, y: (h - side) / 2,
                                          width: side, height: side))

    let scale = CGFloat(targetSize) / side
    let resized = ciImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale))

    var rgba = [UInt8](repeating: 0, count: targetSize * targetSize * 4)
    ciContext.render(resized, toBitmap: &rgba, rowBytes: targetSize * 4,
                   bounds: CGRect(x: resized.extent.origin.x, y: resized.extent.origin.y,
                                  width: CGFloat(targetSize), height: CGFloat(targetSize)),
                   format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB())

    let n = targetSize * targetSize
    var result = [Float](repeating: 0, count: 3 * n)
    for i in 0..<n {
        result[i]         = Float(rgba[i * 4])     / 255.0
        result[n + i]     = Float(rgba[i * 4 + 1]) / 255.0
        result[2 * n + i] = Float(rgba[i * 4 + 2]) / 255.0
    }
    return (result, targetSize, targetSize)
}

func downsampleCHW(_ src: [Float], from srcSize: Int, to dstSize: Int) -> ([Float], Int, Int) {
    let ratio = Float(srcSize) / Float(dstSize)
    let srcN = srcSize * srcSize
    let dstN = dstSize * dstSize
    var result = [Float](repeating: 0, count: 3 * dstN)

    for dy in 0..<dstSize {
        let sy = Int((Float(dy) + 0.5) * ratio)
        for dx in 0..<dstSize {
            let sx = Int((Float(dx) + 0.5) * ratio)
            let si = sy * srcSize + sx
            let di = dy * dstSize + dx
            result[di]             = src[si]
            result[dstN + di]      = src[srcN + si]
            result[2 * dstN + di]  = src[2 * srcN + si]
        }
    }
    return (result, dstSize, dstSize)
}

func extractDepthMapFlat(_ depthBuffer: CVPixelBuffer) -> [Float] {
    CVPixelBufferLockBaseAddress(depthBuffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(depthBuffer, .readOnly) }

    let h = CVPixelBufferGetHeight(depthBuffer)
    let w = CVPixelBufferGetWidth(depthBuffer)
    let bytesPerRow = CVPixelBufferGetBytesPerRow(depthBuffer)
    let base = CVPixelBufferGetBaseAddress(depthBuffer)!

    var result = [Float](repeating: 0, count: h * w)
    for y in 0..<h {
        let row = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: Float32.self)
        for x in 0..<w {
            result[y * w + x] = row[x]
        }
    }
    return result
}

func scaleIntrinsicsWithCrop(
    _ intrinsics: simd_float3x3, from: CGSize, toSize: Int
) -> simd_float3x3 {
    let w = Float(from.width), h = Float(from.height)
    let side = min(w, h)
    let scale = Float(toSize) / side

    var s = intrinsics
    s[0][0] *= scale
    s[1][1] *= scale
    s[2][0] = (intrinsics[2][0] - (w - side) / 2) * scale
    s[2][1] = (intrinsics[2][1] - (h - side) / 2) * scale
    return s
}
