import cv2
from ultralytics import YOLO
import os
import glob
import numpy as np
import math

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
# UPDATE THIS PATH if necessary
dataset_root = r"C:\Users\veera\Documents\Fall Detection\Dataset" 
model = YOLO('yolov8n-pose.pt')

# ---------------------------------------------------------
# CLASS: ADAPTIVE KALMAN FILTER
# ---------------------------------------------------------
class KeypointKalmanFilter:
    def __init__(self, dt=1/30):
        # State: [x, y, vx, vy]
        self.state = np.zeros((17, 4)) 
        self.P = np.eye(4) * 1.0 
        self.F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
        self.Q = np.eye(4) * 0.1

    def predict(self):
        for i in range(17):
            self.state[i] = self.F @ self.state[i]
        return self.state[:, :2]

    def update(self, measurement, confidence):
        R_base = 0.1 
        for i in range(17):
            z = measurement[i]
            conf = confidence[i]
            
            # Adaptive Noise: Trust Physics if Confidence is low (<0.3)
            if conf < 0.3: 
                R_adaptive = R_base * 100 
            else: 
                R_adaptive = R_base / (conf + 1e-6)
            
            R = np.eye(2) * R_adaptive
            y = z - (self.H @ self.state[i]) 
            S = (self.H @ self.P @ self.H.T) + R
            K = self.P @ self.H.T @ np.linalg.inv(S) 
            self.state[i] = self.state[i] + (K @ y)
            
        return self.state[:, :2]

# ---------------------------------------------------------
# HELPER FUNCTIONS (VERSION 3 LOGIC)
# ---------------------------------------------------------
def check_fall_status(keypoints):
    """
    Version 3 Balanced Logic:
    1. Width > 1.1x Height
    2. Angle > 30 degrees
    """
    x_coords = keypoints[:, 0]
    y_coords = keypoints[:, 1]
    
    sigma_x = np.std(x_coords)
    sigma_y = np.std(y_coords)
    
    mid_shoulder_x = (keypoints[5][0] + keypoints[6][0]) / 2
    mid_shoulder_y = (keypoints[5][1] + keypoints[6][1]) / 2
    mid_hip_x = (keypoints[11][0] + keypoints[12][0]) / 2
    mid_hip_y = (keypoints[11][1] + keypoints[12][1]) / 2
    
    dx = mid_shoulder_x - mid_hip_x
    dy = mid_shoulder_y - mid_hip_y
    angle = abs(math.degrees(math.atan2(dx, dy))) 

    # Condition: 
    if (sigma_x > sigma_y * 1.1) and (angle > 30):
        return True, sigma_x, sigma_y 
    else:
        return False, sigma_x, sigma_y

def confirm_fall_sequence(history_list, window_size=20): 
    # Window 20 frames (approx 0.7s)
    if len(history_list) < window_size: return False
    recent_window = history_list[-window_size:]
    
    # Majority Vote (>0.5)
    if sum(recent_window) / len(recent_window) > 0.5:
        return True
    return False

# ---------------------------------------------------------
# MAIN PROCESS FUNCTION (RETURNS RESULT)
# ---------------------------------------------------------
def process_sequence(folder_path, category, visualize=True):
    """
    Returns TRUE if a fall is detected in this video, FALSE otherwise.
    """
    search_path = os.path.join(folder_path, "*.png")
    frames = sorted(glob.glob(search_path))
    
    # Handle nested folders if images are hidden deeper
    if not frames:
        folder_name = os.path.basename(folder_path)
        nested_path = os.path.join(folder_path, folder_name, "*.png")
        frames = sorted(glob.glob(nested_path))

    if not frames:
        return False 

    # State Variables
    kf_dict = {}
    id_memory = {}
    id_map = {}
    id_history = {}
    video_has_fall = False

    for frame_path in frames:
        # Tracking: BoT-SORT is robust against shape changes
        results = model.track(frame_path, persist=True, tracker="botsort.yaml", conf=0.1, iou=0.3, verbose=False)

        for result in results:
            if visualize:
                annotated_frame = result.plot(boxes=False, labels=False, conf=False)
            
            keypoints = result.keypoints.xy.cpu().numpy()
            confs = result.keypoints.conf.cpu().numpy()
            
            if result.boxes.id is not None:
                raw_ids = result.boxes.id.int().cpu().tolist()
            else:
                raw_ids = []

            current_frame_ids = []
            for i, raw_id in enumerate(raw_ids):
                person_kps = keypoints[i]
                if np.sum(person_kps) == 0: continue
                
                # Calculate Centroid for ID correction
                centroid = np.mean(person_kps[np.sum(person_kps, axis=1) > 0], axis=0)
                final_id = raw_id

                # Greedy ID Stitching (Fixes ID switching during fall)
                if raw_id in id_map:
                    final_id = id_map[raw_id]
                elif raw_id not in id_memory:
                    best_match = -1
                    min_dist = 10000
                    for old_id, old_pos in id_memory.items():
                        dist = np.linalg.norm(centroid - old_pos)
                        if dist < 150 and dist < min_dist:
                            min_dist = dist
                            best_match = old_id
                    if best_match != -1:
                        id_map[raw_id] = best_match
                        final_id = best_match
                
                current_frame_ids.append((final_id, centroid))

                # Kalman Filter Update
                if final_id not in kf_dict: kf_dict[final_id] = KeypointKalmanFilter()
                kf = kf_dict[final_id]
                kf.predict()
                filtered_xy = kf.update(keypoints[i], confs[i])
                
                # Fall Logic Check
                is_fall_now, _, _ = check_fall_status(filtered_xy)
                
                # Update History
                if final_id not in id_history: id_history[final_id] = []
                id_history[final_id].append(is_fall_now)
                
                if len(id_history[final_id]) > 100: id_history[final_id].pop(0)

                # Confirm Sequence
                is_confirmed_fall = confirm_fall_sequence(id_history[final_id])
                
                if is_confirmed_fall:
                    video_has_fall = True 

                # Visualization
                if visualize:
                    status_text = "FALL CONFIRMED" if is_confirmed_fall else "Normal"
                    color = (0, 0, 255) if is_confirmed_fall else (0, 255, 0)
                    head_x, head_y = int(filtered_xy[0][0]), int(filtered_xy[0][1])
                    cv2.putText(annotated_frame, f"ID:{final_id} {status_text}", (head_x, head_y-20), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Update Memory
            for fid, pos in current_frame_ids: id_memory[fid] = pos

            if visualize:
                cv2.imshow("Fall Detection System (Version 3)", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'): exit()
    
    return video_has_fall

# ---------------------------------------------------------
# AUTOMATED EVALUATION LOOP (FULL METRICS)
# ---------------------------------------------------------
if __name__ == "__main__":
    fall_dir = os.path.join(dataset_root, "Fall")
    adl_dir = os.path.join(dataset_root, "ADL")
    
    fall_folders = [f.path for f in os.scandir(fall_dir) if f.is_dir()]
    adl_folders = [f.path for f in os.scandir(adl_dir) if f.is_dir()]

    print(f"--- STARTING EVALUATION (Version 3) ---")
    print(f"Total Fall Videos: {len(fall_folders)}")
    print(f"Total ADL Videos: {len(adl_folders)}")
    print("Press 'q' at any time to abort.")

    # 1. Evaluate Falls (Positive Class)
    tp = 0 # True Positives
    fn = 0 # False Negatives
    
    print("\nTesting FALL Datasets...")
    for folder in fall_folders:
        # Note: Set visualize=False to run faster
        result = process_sequence(folder, "FALL", visualize=True)
        if result == True:
            tp += 1
            print(f"[PASS] Detected fall in {os.path.basename(folder)}")
        else:
            fn += 1
            print(f"[FAIL] Missed fall in {os.path.basename(folder)}")

    # 2. Evaluate ADLs (Negative Class)
    fp = 0 # False Positives
    tn = 0 # True Negatives
    
    print("\nTesting ADL Datasets...")
    for folder in adl_folders:
        result = process_sequence(folder, "ADL", visualize=True)
        if result == True:
            fp += 1
            print(f"[FAIL] False Alarm in {os.path.basename(folder)}")
        else:
            tn += 1
            print(f"[PASS] Correctly ignored {os.path.basename(folder)}")

    # 3. Calculate All Metrics
    total_samples = tp + tn + fp + fn
    
    # Sensitivity (Recall)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    recall = sensitivity 
    
    # Specificity
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # Precision
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    
    # Accuracy
    accuracy = (tp + tn) / total_samples if total_samples > 0 else 0
    
    # F1 Score
    if (precision + recall) > 0:
        f1_score = 2 * (precision * recall) / (precision + recall)
    else:
        f1_score = 0

    # 4. Final Report
    print("\n" + "="*40)
    print("FINAL EVALUATION REPORT V3")
    print("="*40)
    print(f"Total Samples: {total_samples}")
    print(f"True Positives (TP):  {tp}")
    print(f"True Negatives (TN):  {tn}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")
    print("-" * 30)
    print(f"SENSITIVITY (Recall): {sensitivity*100:.2f}%")
    print(f"SPECIFICITY:          {specificity*100:.2f}%")
    print(f"PRECISION:            {precision*100:.2f}%")
    print(f"ACCURACY:             {accuracy*100:.2f}%")
    print(f"F1-SCORE:             {f1_score:.4f}")
    print("="*40)