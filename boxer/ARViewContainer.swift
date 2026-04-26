import SwiftUI
import ARKit
import SceneKit

struct ARViewContainer: UIViewRepresentable {
    @ObservedObject var viewModel: ARViewModel

    func makeUIView(context: Context) -> ARSCNView {
        let sceneView = ARSCNView()
        sceneView.autoenablesDefaultLighting = true
        sceneView.automaticallyUpdatesLighting = true
        viewModel.setup(sceneView: sceneView)
        return sceneView
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {
        if viewModel.isModelReady, uiView.session.currentFrame == nil {
            let config = ARWorldTrackingConfiguration()
            config.frameSemantics = [.sceneDepth]
            uiView.session.run(config)
        }
    }
}
