import Foundation
import CoreGraphics
import Accelerate
import simd
import OnnxRuntimeBindings

struct Detection3D {
    let center: simd_float3
    let size: simd_float3
    let yaw: Float
    let confidence: Float
    let worldTransform: simd_float4x4
    let label: String?
}

struct Box2D {
    let xmin: Float
    let ymin: Float
    let xmax: Float
    let ymax: Float
    var label: String? = nil
    var score: Float = 0
}

final class BoxerNet {
    private let session: ORTSession
    private let env: ORTEnv

    static let imageSize: Int = 960
    static let patchSize: Int = 16
    static let gridH: Int = imageSize / patchSize
    static let gridW: Int = imageSize / patchSize
    static let numPatches: Int = gridH * gridW

    init(modelPath: String) throws {
        env = try ORTEnv(loggingLevel: .warning)
        let opts = try ORTSessionOptions()
        try opts.setIntraOpNumThreads(2)
        session = try ORTSession(env: env, modelPath: modelPath, sessionOptions: opts)
    }

    func predict(
        image: [Float],
        depthMapFlat: [Float],
        depthW: Int,
        depthH: Int,
        intrinsics: simd_float3x3,
        imageResolution: CGSize,
        cameraTransform: simd_float4x4,
        boxes2D: [Box2D],
        confidenceThreshold: Float = 0.3
    ) throws -> [Detection3D] {
        guard !boxes2D.isEmpty else { return [] }

        let fx = intrinsics[0][0]
        let fy = intrinsics[1][1]
        let cx = intrinsics[2][0]
        let cy = intrinsics[2][1]

        let flipYZ = simd_float4x4(columns: (
            simd_float4( 1,  0,  0, 0),
            simd_float4( 0, -1,  0, 0),
            simd_float4( 0,  0, -1, 0),
            simd_float4( 0,  0,  0, 1)
        ))
        let T_wc = cameraTransform * flipYZ

        let T_wv = gravityAlign(T_worldCam: T_wc)
        let T_vc = T_wv.inverse * T_wc

        let sdpPatches = buildSDPPatches(
            depthMapFlat: depthMapFlat, depthW: depthW, depthH: depthH,
            imageResolution: imageResolution,
            fx: fx, fy: fy, cx: cx, cy: cy
        )

        let W = Float(Self.imageSize)
        let H = Float(Self.imageSize)
        var bb2dFlat: [Float] = []
        bb2dFlat.reserveCapacity(boxes2D.count * 4)
        for box in boxes2D {
            bb2dFlat.append((box.xmin + 0.5) / W)
            bb2dFlat.append((box.xmax + 0.5) / W)
            bb2dFlat.append((box.ymin + 0.5) / H)
            bb2dFlat.append((box.ymax + 0.5) / H)
        }

        let rayEncoding = buildRayEncoding(T_vc: T_vc, fx: fx, fy: fy, cx: cx, cy: cy)

        let M = boxes2D.count
        let (centers, sizes, yaws, confidences) = try runInference(
            image: image,
            sdpPatches: sdpPatches,
            bb2d: bb2dFlat,
            rayEncoding: rayEncoding,
            numBoxes: M
        )

        var detections: [Detection3D] = []
        for i in 0..<M {
            let conf = confidences[i]
            guard conf >= confidenceThreshold else { continue }

            let centerVoxel = simd_float3(centers[i * 3], centers[i * 3 + 1], centers[i * 3 + 2])
            let size = simd_float3(sizes[i * 3], sizes[i * 3 + 1], sizes[i * 3 + 2])
            let yaw = yaws[i]

            let centerWorld = (T_wv * simd_float4(centerVoxel, 1.0)).xyz

            let R_wv = upperLeft3x3(T_wv)
            let R_yaw = rotationZ(angle: yaw)
            let R_world = R_wv * R_yaw

            var transform = simd_float4x4(1.0)
            transform[0] = simd_float4(R_world[0], 0)
            transform[1] = simd_float4(R_world[1], 0)
            transform[2] = simd_float4(R_world[2], 0)
            transform[3] = simd_float4(centerWorld, 1)

            detections.append(Detection3D(
                center: centerWorld,
                size: size,
                yaw: yaw,
                confidence: conf,
                worldTransform: transform,
                label: boxes2D[i].label
            ))
        }

        return detections
    }

    private func runInference(
        image: [Float],
        sdpPatches: [Float],
        bb2d: [Float],
        rayEncoding: [Float],
        numBoxes: Int
    ) throws -> (centers: [Float], sizes: [Float], yaws: [Float], confidences: [Float]) {
        let S = Self.imageSize
        let gH = Self.gridH
        let gW = Self.gridW
        let N = Self.numPatches

        let imageTensor = try makeORTValue(data: image, shape: [1, 3, NSNumber(value: S), NSNumber(value: S)])
        let sdpTensor = try makeORTValue(data: sdpPatches, shape: [1, 1, NSNumber(value: gH), NSNumber(value: gW)])
        let bb2dTensor = try makeORTValue(data: bb2d, shape: [1, NSNumber(value: numBoxes), 4])
        let rayTensor = try makeORTValue(data: rayEncoding, shape: [1, NSNumber(value: N), 6])

        let outputs = try session.run(
            withInputs: [
                "image": imageTensor,
                "sdp_patches": sdpTensor,
                "bb2d": bb2dTensor,
                "ray_encoding": rayTensor,
            ],
            outputNames: ["center", "size", "yaw", "confidence"],
            runOptions: nil
        )

        let centersData = try outputs["center"]!.tensorData() as Data
        let sizesData = try outputs["size"]!.tensorData() as Data
        let yawsData = try outputs["yaw"]!.tensorData() as Data
        let confsData = try outputs["confidence"]!.tensorData() as Data

        let centers = centersData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let sizes = sizesData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let yaws = yawsData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let confidences = confsData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }

        return (centers, sizes, yaws, confidences)
    }

    private func makeORTValue(data: [Float], shape: [NSNumber]) throws -> ORTValue {
        let mutableData = NSMutableData(length: data.count * MemoryLayout<Float>.stride)!
        data.withUnsafeBufferPointer { src in
            mutableData.replaceBytes(in: NSRange(location: 0, length: mutableData.length),
                                     withBytes: src.baseAddress!)
        }
        return try ORTValue(tensorData: mutableData, elementType: .float, shape: shape)
    }

    private func buildSDPPatches(
        depthMapFlat: [Float],
        depthW: Int,
        depthH: Int,
        imageResolution: CGSize,
        fx: Float, fy: Float, cx: Float, cy: Float
    ) -> [Float] {
        let S = Self.imageSize
        let P = Self.patchSize
        let gH = Self.gridH
        let gW = Self.gridW

        var patchDepths = [[Float]](repeating: [], count: gH * gW)

        guard depthH > 0, depthW > 0 else {
            return [Float](repeating: -1.0, count: gH * gW)
        }

        // The depth map covers the full camera frame (camW × camH).
        // The 960×960 image is a center-square crop of that frame, then scaled.
        // We must account for the crop offset so depth pixels map to the correct image patches.
        let camW = Float(imageResolution.width)
        let camH = Float(imageResolution.height)
        let side = min(camW, camH)
        let cropX = (camW - side) / 2
        let cropY = (camH - side) / 2
        let imgScale = Float(S) / side

        let step = max(1, Int(sqrt(Float(depthH * depthW) / 20000.0)))
        for v in stride(from: 0, to: depthH, by: step) {
            for u in stride(from: 0, to: depthW, by: step) {
                let z = depthMapFlat[v * depthW + u]
                guard z > 0 else { continue }

                let camX = Float(u) * camW / Float(depthW)
                let camY = Float(v) * camH / Float(depthH)

                let px = (camX - cropX) * imgScale
                let py = (camY - cropY) * imgScale

                let pi = Int(py) / P
                let pj = Int(px) / P
                guard pi >= 0, pi < gH, pj >= 0, pj < gW else { continue }

                patchDepths[pi * gW + pj].append(z)
            }
        }

        var result = [Float](repeating: -1.0, count: gH * gW)
        for idx in 0..<(gH * gW) {
            var depths = patchDepths[idx]
            guard !depths.isEmpty else { continue }
            depths.sort()
            result[idx] = depths[depths.count / 2]
        }
        return result
    }

    private func buildRayEncoding(
        T_vc: simd_float4x4,
        fx: Float, fy: Float, cx: Float, cy: Float
    ) -> [Float] {
        let P = Float(Self.patchSize)
        let gH = Self.gridH
        let gW = Self.gridW

        let R_vc = upperLeft3x3(T_vc)
        let originCam = simd_float3(0, 0, 0)
        let originVoxel = (T_vc * simd_float4(originCam, 1.0)).xyz

        var result = [Float](repeating: 0, count: gH * gW * 6)

        for i in 0..<gH {
            for j in 0..<gW {
                let u = Float(j) * P + P / 2.0
                let v = Float(i) * P + P / 2.0

                var dirCam = simd_float3(
                    (u - cx) / fx,
                    (v - cy) / fy,
                    1.0
                )
                dirCam = simd_normalize(dirCam)

                var dirVoxel = R_vc * dirCam
                dirVoxel = simd_normalize(dirVoxel)

                let moment = simd_cross(originVoxel, dirVoxel)

                let idx = (i * gW + j) * 6
                result[idx + 0] = dirVoxel.x
                result[idx + 1] = dirVoxel.y
                result[idx + 2] = dirVoxel.z
                result[idx + 3] = moment.x
                result[idx + 4] = moment.y
                result[idx + 5] = moment.z
            }
        }
        return result
    }

    private func gravityAlign(
        T_worldCam: simd_float4x4,
        gravity_w: simd_float3 = simd_float3(0, -1, 0)
    ) -> simd_float4x4 {
        let R_wc = upperLeft3x3(T_worldCam)
        let t_wc = simd_float3(T_worldCam[3].x, T_worldCam[3].y, T_worldCam[3].z)

        let g_w = simd_normalize(gravity_w)

        let camZ_w = R_wc * simd_float3(0, 0, 1)
        var d3 = camZ_w - g_w * simd_dot(camZ_w, g_w)
        if simd_length(d3) < 1e-6 {
            d3 = d3 + simd_float3(0, 0.001, 0)
        }

        let d2 = simd_cross(d3, g_w)

        var R_wcg = simd_float3x3(columns: (g_w, d2, d3))
        R_wcg[0] = simd_normalize(R_wcg[0])
        R_wcg[1] = simd_normalize(R_wcg[1])
        R_wcg[2] = simd_normalize(R_wcg[2])

        let R_cg_cgz = simd_float3x3(columns: (
            simd_float3( 0,  0, -1),
            simd_float3(-1,  0,  0),
            simd_float3( 0,  1,  0)
        ))
        let R_world_cgz = R_wcg * R_cg_cgz.inverse

        var T_wv = simd_float4x4(1.0)
        T_wv[0] = simd_float4(R_world_cgz[0], 0)
        T_wv[1] = simd_float4(R_world_cgz[1], 0)
        T_wv[2] = simd_float4(R_world_cgz[2], 0)
        T_wv[3] = simd_float4(t_wc, 1)
        return T_wv
    }
}

private func upperLeft3x3(_ m: simd_float4x4) -> simd_float3x3 {
    return simd_float3x3(
        simd_float3(m[0].x, m[0].y, m[0].z),
        simd_float3(m[1].x, m[1].y, m[1].z),
        simd_float3(m[2].x, m[2].y, m[2].z)
    )
}

private func rotationZ(angle: Float) -> simd_float3x3 {
    let c = cos(angle)
    let s = sin(angle)
    return simd_float3x3(
        simd_float3(c, s, 0),
        simd_float3(-s, c, 0),
        simd_float3(0, 0, 1)
    )
}

private extension simd_float4 {
    var xyz: simd_float3 { simd_float3(x, y, z) }
}
