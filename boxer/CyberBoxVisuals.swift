import SceneKit
import simd
import UIKit

enum CyberBoxVisuals {

    /// Neon edge tubes + emissive hull + laser sweep + light glitch pulse.
    static func attach(
        to boxNode: SCNNode,
        size: simd_float3,
        accent: UIColor,
        yawPhase: Float
    ) {
        let hw = size.x / 2, hh = size.y / 2, hd = size.z / 2

        if let geo = boxNode.geometry as? SCNBox {
            let fill = SCNMaterial()
            fill.lightingModel = .physicallyBased
            fill.diffuse.contents = accent.withAlphaComponent(0.12)
            fill.emission.contents = accent.withAlphaComponent(0.18)
            fill.transparency = 0.55
            fill.isDoubleSided = true
            fill.metalness.contents = 0.35
            fill.roughness.contents = 0.25
            geo.materials = [fill]
        }

        addNeonWireframe(to: boxNode, size: size, accent: accent)
        addLaserSweep(to: boxNode, size: size, accent: accent, yawPhase: yawPhase)
        addGlitchPulse(to: boxNode, accent: accent)
    }

    // MARK: - Neon wireframe

    private static func addNeonWireframe(to parent: SCNNode, size: simd_float3, accent: UIColor) {
        let hw = size.x / 2, hh = size.y / 2, hd = size.z / 2
        let radius: CGFloat = 0.0028

        let edgeMat = SCNMaterial()
        edgeMat.lightingModel = .constant
        edgeMat.diffuse.contents = UIColor.black
        edgeMat.emission.contents = accent
        edgeMat.multiply.contents = accent.withAlphaComponent(1.0)

        let edges: [(simd_float3, simd_float3)] = [
            (simd_float3(-hw, -hh, -hd), simd_float3( hw, -hh, -hd)),
            (simd_float3( hw, -hh, -hd), simd_float3( hw, -hh,  hd)),
            (simd_float3( hw, -hh,  hd), simd_float3(-hw, -hh,  hd)),
            (simd_float3(-hw, -hh,  hd), simd_float3(-hw, -hh, -hd)),
            (simd_float3(-hw,  hh, -hd), simd_float3( hw,  hh, -hd)),
            (simd_float3( hw,  hh, -hd), simd_float3( hw,  hh,  hd)),
            (simd_float3( hw,  hh,  hd), simd_float3(-hw,  hh,  hd)),
            (simd_float3(-hw,  hh,  hd), simd_float3(-hw,  hh, -hd)),
            (simd_float3(-hw, -hh, -hd), simd_float3(-hw,  hh, -hd)),
            (simd_float3( hw, -hh, -hd), simd_float3( hw,  hh, -hd)),
            (simd_float3( hw, -hh,  hd), simd_float3( hw,  hh,  hd)),
            (simd_float3(-hw, -hh,  hd), simd_float3(-hw,  hh,  hd)),
        ]

        let wireRoot = SCNNode()
        wireRoot.name = "cyberWire"
        parent.addChildNode(wireRoot)

        for (a, b) in edges {
            let cyl = SCNCylinder(radius: radius, height: CGFloat(simd_distance(a, b)))
            cyl.materials = [edgeMat]
            let node = SCNNode(geometry: cyl)
            node.simdPosition = (a + b) / 2
            let dir = simd_normalize(b - a)
            let dot = simd_dot(simd_float3(0, 1, 0), dir)
            if abs(dot) < 0.999 {
                let axis = simd_normalize(simd_cross(simd_float3(0, 1, 0), dir))
                node.simdRotation = simd_float4(axis, acos(dot))
            }
            wireRoot.addChildNode(node)
        }

        // Soft outer duplicate for cheap bloom look (distinct name so glitch targets the primary wire).
        let ghost = wireRoot.clone()
        ghost.name = "cyberWireGhost"
        ghost.enumerateChildNodes { child, _ in child.name = "ghostEdge" }
        ghost.scale = SCNVector3(1.04, 1.04, 1.04)
        ghost.opacity = 0.35
        parent.addChildNode(ghost)
    }

    // MARK: - Laser sweep (phase from model yaw)

    private static func addLaserSweep(to parent: SCNNode, size: simd_float3, accent: UIColor, yawPhase: Float) {
        let diag = hypot(size.x, size.z) * 1.25
        let plane = SCNPlane(width: CGFloat(diag), height: CGFloat(size.y * 1.08))
        let mat = SCNMaterial()
        mat.lightingModel = .constant
        mat.isDoubleSided = true
        mat.transparencyMode = .dualLayer
        mat.blendMode = .add
        mat.writesToDepthBuffer = false
        mat.readsFromDepthBuffer = true
        mat.diffuse.contents = UIColor.clear
        mat.emission.contents = makeLaserGradientImage(accent: accent)
        mat.multiply.contents = accent.withAlphaComponent(0.9)
        plane.materials = [mat]

        let laser = SCNNode(geometry: plane)
        laser.name = "cyberLaser"
        laser.renderingOrder = 100
        laser.eulerAngles.y = Float(yawPhase)

        let spin = SCNAction.repeatForever(
            SCNAction.rotateBy(x: 0, y: CGFloat.pi * 2, z: 0, duration: 2.6)
        )
        laser.runAction(spin)

        parent.addChildNode(laser)
    }

    private static func makeLaserGradientImage(accent: UIColor, size: CGSize = CGSize(width: 64, height: 256)) -> UIImage {
        UIGraphicsBeginImageContextWithOptions(size, false, 0)
        guard let ctx = UIGraphicsGetCurrentContext() else { return UIImage() }
        let colors = [
            accent.withAlphaComponent(0.0).cgColor,
            accent.withAlphaComponent(0.95).cgColor,
            accent.withAlphaComponent(0.0).cgColor,
        ] as CFArray
        let locs: [CGFloat] = [0, 0.5, 1]
        let space = CGColorSpaceCreateDeviceRGB()
        if let grad = CGGradient(colorsSpace: space, colors: colors, locations: locs) {
            ctx.drawLinearGradient(
                grad,
                start: CGPoint(x: size.width / 2, y: 0),
                end: CGPoint(x: size.width / 2, y: size.height),
                options: []
            )
        }
        let img = UIGraphicsGetImageFromCurrentImageContext() ?? UIImage()
        UIGraphicsEndImageContext()
        return img
    }

    // MARK: - Glitch-style micro jitter + emission flicker

    private static func addGlitchPulse(to boxNode: SCNNode, accent: UIColor) {
        let base = boxNode.position
        var t: CGFloat = 0

        let pulse = SCNAction.repeatForever(
            SCNAction.customAction(duration: 0.12) { node, elapsed in
                t += elapsed
                let spike = sin(t * 47) * 0.5 + 0.5
                if spike > 0.92 {
                    let jx = CGFloat.random(in: -0.004...0.004)
                    let jy = CGFloat.random(in: -0.002...0.002)
                    let jz = CGFloat.random(in: -0.004...0.004)
                    node.position = SCNVector3(base.x + Float(jx), base.y + Float(jy), base.z + Float(jz))
                } else {
                    node.position = base
                }

                if let wire = node.childNode(withName: "cyberWire", recursively: false),
                   let m = wire.childNodes.first?.geometry?.firstMaterial {
                    let flick = 0.65 + 0.35 * Double(sin(t * 31 + spike * 6))
                    m.emission.contents = accent.withAlphaComponent(CGFloat(flick))
                }
            }
        )
        boxNode.runAction(pulse, forKey: "cyberGlitch")
    }
}
