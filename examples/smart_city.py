import sys
import os
import random
import time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def simulate_smart_city():
    print("==================================================")
    print(" BDNA SMART CITY TRAFFIC ANALYTICS (ByteTrack)   ")
    print("==================================================")
    print("Deploying multi-camera CV trackers natively in C...\n")
    
    # 3 Cameras processing 10 frames each
    num_cameras = 3
    num_frames = 10
    
    # Create an independent BDNA tracker for each camera
    # Trackers retain memory of cars across frames
    trackers = [bdna.Tracker(max_age=3, iou_threshold=0.25) for _ in range(num_cameras)]
    
    # Simulate a "Car" driving through a camera's view
    car_trajectories = [
        {"x": 10, "y": 50},  # Camera 0 start
        {"x": 100, "y": 200}, # Camera 1 start
        {"x": 300, "y": 300}  # Camera 2 start
    ]

    start_time = time.time()
    
    for frame in range(num_frames):
        print(f"--- FRAME {frame} ---")
        
        for cam_idx in range(num_cameras):
            # Move the simulated car
            car = car_trajectories[cam_idx]
            car["x"] += random.randint(5, 15)
            car["y"] += random.randint(0, 5)
            
            # Generate mock detections (adding noise)
            mock_yolo_detections = [
                bdna.BoundingBox(car["x"], car["y"], 50, 50, conf=0.9, class_id=0),
                bdna.BoundingBox(car["x"] + 2, car["y"] - 1, 48, 48, conf=0.85, class_id=0) # Ghost detection
            ]
            
            # NMS removes duplicates natively in C
            clean_boxes = bdna.BoundingBox.nms(mock_yolo_detections, iou_threshold=0.5, conf_threshold=0.5)
            
            # Tracker associates IDs natively in C
            tracked_boxes = trackers[cam_idx].update(clean_boxes)
            
            track_ids = [b._struct.track_id for b in tracked_boxes]
            print(f"Camera {cam_idx}: Detected {len(mock_yolo_detections)} -> NMS kept {len(clean_boxes)} -> Active Track IDs: {track_ids}")
            
        print("")
        
    end_time = time.time()
    print("==================================================")
    print(f"Simulation completed perfectly in {(end_time - start_time) * 1000:.2f} ms")
    print("BDNA Vision ecosystem successfully managed highly efficient parallel tracking.")

if __name__ == '__main__':
    simulate_smart_city()
