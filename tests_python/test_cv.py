import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def test_cv_ecosystem():
    print("==================================================")
    print(" BDNA PYTHON API: Advanced CV Ecosystem           ")
    print("==================================================")
    
    # 1. Non-Maximum Suppression (NMS)
    print("\n--- Testing Non-Maximum Suppression ---")
    boxes = [
        bdna.BoundingBox(10, 10, 50, 50, conf=0.9, class_id=0), # High confidence
        bdna.BoundingBox(12, 12, 48, 48, conf=0.8, class_id=0), # Duplicate (high overlap)
        bdna.BoundingBox(100, 100, 30, 30, conf=0.95, class_id=1), # Different class
        bdna.BoundingBox(10, 10, 50, 50, conf=0.1, class_id=0)  # Low confidence
    ]
    print(f"Input boxes: {len(boxes)}")
    
    kept_boxes = bdna.BoundingBox.nms(boxes, iou_threshold=0.5, conf_threshold=0.3)
    print(f"Kept boxes after NMS: {len(kept_boxes)}")
    assert len(kept_boxes) == 2, "NMS failed to filter correctly!"
    
    # 2. ByteTrack-lite Association
    print("\n--- Testing ByteTrack-lite Tracking ---")
    tracker = bdna.Tracker(max_age=3, iou_threshold=0.3)
    
    # Frame 1
    f1_boxes = [
        bdna.BoundingBox(10, 10, 50, 50, class_id=0), # Object A
        bdna.BoundingBox(100, 100, 30, 30, class_id=1) # Object B
    ]
    f1_tracked = tracker.update(f1_boxes)
    print("Frame 1 Track IDs:", [b._struct.track_id for b in f1_tracked])
    assert f1_tracked[0]._struct.track_id == 1
    assert f1_tracked[1]._struct.track_id == 2
    
    # Frame 2 (Objects moved slightly)
    f2_boxes = [
        bdna.BoundingBox(15, 15, 50, 50, class_id=0), # Object A moved
        bdna.BoundingBox(105, 105, 30, 30, class_id=1) # Object B moved
    ]
    f2_tracked = tracker.update(f2_boxes)
    print("Frame 2 Track IDs:", [b._struct.track_id for b in f2_tracked])
    # The IDs should be identical!
    assert f2_tracked[0]._struct.track_id == 1
    assert f2_tracked[1]._struct.track_id == 2
    
    # Frame 3 (Object A disappeared, Object C appeared)
    f3_boxes = [
        bdna.BoundingBox(110, 110, 30, 30, class_id=1), # Object B moved again
        bdna.BoundingBox(200, 200, 40, 40, class_id=0)  # New Object C
    ]
    f3_tracked = tracker.update(f3_boxes)
    print("Frame 3 Track IDs:", [b._struct.track_id for b in f3_tracked])
    assert f3_tracked[0]._struct.track_id == 2 # Maintained ID for B
    assert f3_tracked[1]._struct.track_id == 3 # New ID for C
    
    print("\nSUCCESS! BDNA Computer Vision ecosystem (NMS + Tracking) is fully functional.")

if __name__ == '__main__':
    test_cv_ecosystem()
