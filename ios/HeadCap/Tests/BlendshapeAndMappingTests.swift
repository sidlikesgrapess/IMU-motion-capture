import XCTest
import ARKit

final class BlendshapeAndMappingTests: XCTestCase {

    func testBlendshapeNameListShape() {
        let names = BlendshapeNames.all
        XCTAssertEqual(names.count, 52)
        XCTAssertEqual(Set(names).count, 52, "names must be unique")
        XCTAssertEqual(names.first, "browDownLeft")
        XCTAssertEqual(names.last, "tongueOut")
        // SPEC §5.4: ARKit names sorted (this is also how host ARKIT_BLENDSHAPES is built).
        XCTAssertEqual(names, names.sorted())
    }

    func testTypedARKitOrderMatchesNameList() {
        XCTAssertEqual(ARKitBlendshapes.order.count, 52)
        XCTAssertEqual(ARKitBlendshapes.order.map(\.rawValue), BlendshapeNames.all)
    }

    func testTrackingCodeTable() {
        XCTAssertEqual(TrackingStateCode.notAvailable.rawValue, 0)
        XCTAssertEqual(TrackingStateCode.limited.rawValue, 1)
        XCTAssertEqual(TrackingStateCode.normal.rawValue, 2)
        XCTAssertEqual(TrackingReasonCode.noReason.rawValue, 0)
        XCTAssertEqual(TrackingReasonCode.initializing.rawValue, 1)
        XCTAssertEqual(TrackingReasonCode.excessiveMotion.rawValue, 2)
        XCTAssertEqual(TrackingReasonCode.insufficientFeatures.rawValue, 3)
        XCTAssertEqual(TrackingReasonCode.relocalizing.rawValue, 4)
        XCTAssertEqual(TrackingReasonCode.unknown.rawValue, 255)
    }

    func testARKitTrackingStateMapping() {
        func codes(_ s: ARCamera.TrackingState) -> [UInt8] { let c = s.hcapCodes; return [c.state, c.reason] }
        XCTAssertEqual(codes(.notAvailable), [0, 0])
        XCTAssertEqual(codes(.normal), [2, 0])
        XCTAssertEqual(codes(.limited(.initializing)), [1, 1])
        XCTAssertEqual(codes(.limited(.excessiveMotion)), [1, 2])
        XCTAssertEqual(codes(.limited(.insufficientFeatures)), [1, 3])
        XCTAssertEqual(codes(.limited(.relocalizing)), [1, 4])
    }

    func testDisplayNames() {
        XCTAssertEqual(TrackingText.stateName(2), "Normal")
        XCTAssertEqual(TrackingText.reasonName(0), "")
        XCTAssertEqual(TrackingText.reasonName(2), "excessive motion")
    }
}
