import cv2
import numpy as np
import mediapipe as mp
import torch
from flask import Flask, request, jsonify
import torch.nn.functional as F
import base64

app = Flask(__name__)

mp_pose = mp.solutions.pose
mp_holistic = mp.solutions.holistic
pose = mp_pose.Pose(model_complexity=2)
holistic = mp_holistic.Holistic()

KNOWN_OBJECT_WIDTH_CM = 21.0  # A4 paper width
FOCAL_LENGTH = 600

def load_depth_model():
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
    model.eval()
    return model

depth_model = load_depth_model()

def detect_reference_object(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Basic validation for A4 paper (aspect ratio)
        aspect_ratio = w / float(h)
        if 0.6 < aspect_ratio < 0.8 or 1.2 < aspect_ratio < 1.5: # A4 paper aspect ratio is ~0.7 or ~1.4
            scale_factor = KNOWN_OBJECT_WIDTH_CM / w
            return scale_factor, w
    return None, 0

def estimate_depth(image):
    input_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
    input_tensor = torch.tensor(input_image, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
    input_tensor = F.interpolate(input_tensor, size=(384, 384), mode="bilinear", align_corners=False)
    with torch.no_grad():
        depth_map = depth_model(input_tensor)
    return depth_map.squeeze().numpy()

def get_body_width_at_height(frame, height_px, center_x):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 50, 255, cv2.THRESH_BINARY)
    if height_px >= frame.shape[0]:
        height_px = frame.shape[0] - 1
    horizontal_line = thresh[height_px, :]
    center_x = int(center_x * frame.shape[1])
    left_edge, right_edge = center_x, center_x
    for i in range(center_x, 0, -1):
        if horizontal_line[i] == 0:
            left_edge = i
            break
    for i in range(center_x, len(horizontal_line)):
        if horizontal_line[i] == 0:
            right_edge = i
            break
    width_px = right_edge - left_edge
    min_width = 0.1 * frame.shape[1]
    if width_px < min_width:
        width_px = min_width
    return width_px

def calculate_measurements(results, scale_factor, image_width, image_height, depth_map, frame=None):
    landmarks = results.pose_landmarks.landmark

    def pixel_to_cm(value):
        return round(value * scale_factor, 2)

    def calculate_circumference(width_px, depth_ratio=1.0):
        width_cm = width_px * scale_factor
        estimated_depth_cm = width_cm * depth_ratio * 0.7
        half_width = width_cm / 2
        half_depth = estimated_depth_cm / 2
        return round(2 * np.pi * np.sqrt((half_width**2 + half_depth**2) / 2), 2)

    measurements = {}

    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    shoulder_width_px = abs(left_shoulder.x * image_width - right_shoulder.x * image_width)
    shoulder_correction = 1.1
    shoulder_width_px *= shoulder_correction
    measurements["shoulder_width"] = pixel_to_cm(shoulder_width_px)

    chest_y_ratio = 0.15
    chest_y = left_shoulder.y + (landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y - left_shoulder.y) * chest_y_ratio
    chest_correction = 1.15
    chest_width_px = abs((right_shoulder.x - left_shoulder.x) * image_width) * chest_correction
    if frame is not None:
        chest_y_px = int(chest_y * image_height)
        center_x = (left_shoulder.x + right_shoulder.x) / 2
        detected_width = get_body_width_at_height(frame, chest_y_px, center_x)
        if detected_width > 0:
            chest_width_px = max(chest_width_px, detected_width)
    
    chest_depth_ratio = 1.0
    if depth_map is not None:
        chest_x = int(((left_shoulder.x + right_shoulder.x) / 2) * image_width)
        chest_y_px = int(chest_y * image_height)
        scale_y = 384 / image_height
        scale_x = 384 / image_width
        chest_y_scaled = int(chest_y_px * scale_y)
        chest_x_scaled = int(chest_x * scale_x)
        if 0 <= chest_y_scaled < 384 and 0 <= chest_x_scaled < 384:
            chest_depth = depth_map[chest_y_scaled, chest_x_scaled]
            max_depth = np.max(depth_map)
            chest_depth_ratio = 1.0 + 0.5 * (1.0 - chest_depth / max_depth)
    
    measurements["chest_width"] = pixel_to_cm(chest_width_px)
    measurements["chest_circumference"] = calculate_circumference(chest_width_px, chest_depth_ratio)

    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
    waist_y_ratio = 0.35
    waist_y = left_shoulder.y + (left_hip.y - left_shoulder.y) * waist_y_ratio
    if frame is not None:
        waist_y_px = int(waist_y * image_height)
        center_x = (left_hip.x + right_hip.x) / 2
        detected_width = get_body_width_at_height(frame, waist_y_px, center_x)
        if detected_width > 0:
            waist_width_px = detected_width
        else:
            waist_width_px = abs(right_hip.x - left_hip.x) * image_width * 0.9
    else:
        waist_width_px = abs(right_hip.x - left_hip.x) * image_width * 0.9
    
    waist_correction = 1.16
    waist_width_px *= waist_correction
    waist_depth_ratio = 1.0
    if depth_map is not None:
        waist_x = int(((left_hip.x + right_hip.x) / 2) * image_width)
        waist_y_px = int(waist_y * image_height)
        scale_y = 384 / image_height
        scale_x = 384 / image_width
        waist_y_scaled = int(waist_y_px * scale_y)
        waist_x_scaled = int(waist_x * scale_x)
        if 0 <= waist_y_scaled < 384 and 0 <= waist_x_scaled < 384:
            waist_depth = depth_map[waist_y_scaled, waist_x_scaled]
            max_depth = np.max(depth_map)
            waist_depth_ratio = 1.0 + 0.5 * (1.0 - waist_depth / max_depth)

    measurements["waist_width"] = pixel_to_cm(waist_width_px)
    measurements["waist_circumference"] = calculate_circumference(waist_width_px, waist_depth_ratio)

    hip_correction = 1.35
    hip_width_px = abs(left_hip.x * image_width - right_hip.x * image_width) * hip_correction
    if frame is not None:
        hip_y_offset = 0.1
        hip_y = left_hip.y + (landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y - left_hip.y) * hip_y_offset
        hip_y_px = int(hip_y * image_height)
        center_x = (left_hip.x + right_hip.x) / 2
        detected_width = get_body_width_at_height(frame, hip_y_px, center_x)
        if detected_width > 0:
            hip_width_px = max(hip_width_px, detected_width)
    
    hip_depth_ratio = 1.0
    if depth_map is not None:
        hip_x = int(((left_hip.x + right_hip.x) / 2) * image_width)
        hip_y_px = int(left_hip.y * image_height)
        hip_y_scaled = int(hip_y_px * scale_y)
        hip_x_scaled = int(hip_x * scale_x)
        if 0 <= hip_y_scaled < 384 and 0 <= hip_x_scaled < 384:
            hip_depth = depth_map[hip_y_scaled, hip_x_scaled]
            max_depth = np.max(depth_map)
            hip_depth_ratio = 1.0 + 0.5 * (1.0 - hip_depth / max_depth)
    
    measurements["hip_width"] = pixel_to_cm(hip_width_px)
    measurements["hip_circumference"] = calculate_circumference(hip_width_px, hip_depth_ratio)

    measurements["height"] = estimate_height(landmarks, scale_factor, image_height)
    measurements["arm_length"] = measure_arm_length(landmarks, scale_factor, image_width, image_height)
    measurements["leg_length"] = measure_leg_length(landmarks, scale_factor, image_width, image_height)

    return measurements

def validate_front_image(image_np):
    try:
        rgb_frame = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        image_height, image_width = image_np.shape[:2]
        with mp_holistic.Holistic(static_image_mode=True, model_complexity=1, enable_segmentation=False, refine_face_landmarks=False) as holistic:
            results = holistic.process(rgb_frame)
        if not hasattr(results, 'pose_landmarks') or not results.pose_landmarks:
            return False, "No person detected. Please make sure you're clearly visible in the frame."
        MINIMUM_LANDMARKS = [
            mp_holistic.PoseLandmark.NOSE, mp_holistic.PoseLandmark.LEFT_SHOULDER,
            mp_holistic.PoseLandmark.RIGHT_SHOULDER, mp_holistic.PoseLandmark.LEFT_ELBOW,
            mp_holistic.PoseLandmark.RIGHT_ELBOW, mp_holistic.PoseLandmark.RIGHT_KNEE,
            mp_holistic.PoseLandmark.LEFT_KNEE
        ]
        missing_upper = []
        for landmark in MINIMUM_LANDMARKS:
            landmark_data = results.pose_landmarks.landmark[landmark]
            if (landmark_data.visibility < 0.5 or landmark_data.x < 0 or landmark_data.x > 1 or landmark_data.y < 0 or landmark_data.y > 1):
                missing_upper.append(landmark.name.replace('_', ' '))
        if missing_upper:
            return False, f"Couldn't detect full body. Please make sure your full body is visible."
        nose = results.pose_landmarks.landmark[mp_holistic.PoseLandmark.NOSE]
        left_shoulder = results.pose_landmarks.landmark[mp_holistic.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = results.pose_landmarks.landmark[mp_holistic.PoseLandmark.RIGHT_SHOULDER]
        shoulder_width = abs(left_shoulder.x - right_shoulder.x) * image_width
        head_to_shoulder = abs(left_shoulder.y - nose.y) * image_height
        if shoulder_width < head_to_shoulder * 1.2:
            return False, "Please step back to show more of your upper body, not just your face."
        return True, "Validation passed - proceeding with measurements"
    except Exception as e:
        print(f"Error validating body image: {e}")
        return False, "You arent providing images correctly. Please try again."

@app.route("/measurements", methods=["POST"])
def measurements():
    if "front_image" not in request.files:
        return jsonify({"error": "Missing front_image."}), 400
    
    front_image_file = request.files["front_image"]
    front_image_np = np.frombuffer(front_image_file.read(), np.uint8)
    frame = cv2.imdecode(front_image_np, cv2.IMREAD_COLOR)
    
    is_valid, error_msg = validate_front_image(frame)
    if not is_valid:
        return jsonify({"error": error_msg, "code": "INVALID_POSE"}), 400
    
    scale_factor, ref_obj_width_px = detect_reference_object(frame)
    if not scale_factor:
        return jsonify({"error": "Could not find a reference object (e.g., A4 paper) in the image."}), 400

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = holistic.process(rgb_frame)
    image_height, image_width, _ = frame.shape
    
    depth_map = estimate_depth(frame)
    
    if results.pose_landmarks:
        calculated_measurements = calculate_measurements(results, scale_factor, image_width, image_height, depth_map, frame)
        
        # Placeholder for new features
        confidence = calculate_confidence_score(results)
        annotated_frame = annotate_image(frame.copy(), results, calculated_measurements)
        _, buffer = cv2.imencode('.jpg', annotated_frame)
        annotated_image_b64 = base64.b64encode(buffer).decode('utf-8')

        debug_info = {
            "scale_factor": float(scale_factor) if scale_factor else None,
            "reference_object_width_px": float(ref_obj_width_px)
        }
        
        return jsonify({ 
            "measurements": calculated_measurements,
            "confidence_score": confidence,
            "annotated_image": annotated_image_b64,
            "debug_info": debug_info
        })
    else:
        return jsonify({"error": "Could not detect pose landmarks."}), 400

def calculate_confidence_score(results):
    """Calculates a confidence score based on the visibility of key landmarks."""
    if not results.pose_landmarks:
        return 0.0

    key_landmarks = [
        mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.RIGHT_SHOULDER,
        mp_pose.PoseLandmark.LEFT_HIP, mp_pose.PoseLandmark.RIGHT_HIP,
        mp_pose.PoseLandmark.LEFT_KNEE, mp_pose.PoseLandmark.RIGHT_KNEE,
        mp_pose.PoseLandmark.LEFT_ANKLE, mp_pose.PoseLandmark.RIGHT_ANKLE,
    ]
    
    visible_landmarks = 0
    total_visibility = 0
    
    for landmark_idx in key_landmarks:
        landmark = results.pose_landmarks.landmark[landmark_idx]
        if landmark.visibility > 0.75:  # Consider landmarks with high visibility
            visible_landmarks += 1
            total_visibility += landmark.visibility
            
    if visible_landmarks == 0:
        return 0.0
        
    # Normalize score based on number of visible landmarks and their average visibility
    avg_visibility = total_visibility / visible_landmarks
    confidence = (avg_visibility * 100) * (visible_landmarks / len(key_landmarks))
    
    return round(confidence, 2)

def annotate_image(image, results, measurements):
    """Draws measurements and landmarks on the image."""
    if not results.pose_landmarks:
        return image

    landmarks = results.pose_landmarks.landmark
    image_height, image_width, _ = image.shape

    # Draw landmarks
    mp.solutions.drawing_utils.draw_landmarks(
        image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    # Helper to draw text
    def draw_text(text, org, color=(255, 0, 0)):
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Draw measurement lines and text
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    shoulder_mid_x = int(((left_shoulder.x + right_shoulder.x) / 2) * image_width)
    shoulder_y = int(((left_shoulder.y + right_shoulder.y) / 2) * image_height)
    draw_text(f"Shoulder: {measurements.get('shoulder_width', 'N/A')} cm", (shoulder_mid_x - 100, shoulder_y - 20))

    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
    hip_mid_x = int(((left_hip.x + right_hip.x) / 2) * image_width)
    hip_y = int(((left_hip.y + right_hip.y) / 2) * image_height)
    draw_text(f"Hips: {measurements.get('hip_circumference', 'N/A')} cm", (hip_mid_x - 100, hip_y))

    waist_y = int(shoulder_y + (hip_y - shoulder_y) * 0.35)
    draw_text(f"Waist: {measurements.get('waist_circumference', 'N/A')} cm", (hip_mid_x - 100, waist_y))

    return image

def euclidean_distance(point1, point2):
    return np.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2)

def midpoint(point1, point2):
    return type('Point', (), {'x': (point1.x + point2.x) / 2, 'y': (point1.y + point2.y) / 2})()

def estimate_height(landmarks, reference_scale, image_height):
    try:
        nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
        left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
        right_ankle = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value]
        ankle_center = midpoint(left_ankle, right_ankle)
        height_pixels = abs((nose.y - ankle_center.y) * image_height)
        height_cm = (height_pixels * reference_scale) + 12
        return round(height_cm, 2)
    except Exception:
        return None

def measure_arm_length(landmarks, reference_scale, image_width, image_height):
    try:
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        left_elbow = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value]
        left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
        def to_pixels(point):
            return type('Point', (), {'x': point.x * image_width, 'y': point.y * image_height})()
        left_shoulder_px = to_pixels(left_shoulder)
        left_elbow_px = to_pixels(left_elbow)
        left_wrist_px = to_pixels(left_wrist)
        left_upper_arm_px = euclidean_distance(left_shoulder_px, left_elbow_px)
        left_forearm_px = euclidean_distance(left_elbow_px, left_wrist_px)
        left_total_px = left_upper_arm_px + left_forearm_px
        return round(left_total_px * reference_scale, 2)
    except Exception:
        return None

def measure_leg_length(landmarks, reference_scale, image_width, image_height):
    try:
        left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
        left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
        left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
        def to_pixels(point):
            return type('Point', (), {'x': point.x * image_width, 'y': point.y * image_height})()
        left_hip_px = to_pixels(left_hip)
        left_knee_px = to_pixels(left_knee)
        left_ankle_px = to_pixels(left_ankle)
        left_thigh_px = euclidean_distance(left_hip_px, left_knee_px)
        left_calf_px = euclidean_distance(left_knee_px, left_ankle_px)
        left_total_px = left_thigh_px + left_calf_px
        return round(left_total_px * reference_scale, 2)
    except Exception:
        return None

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8001)
