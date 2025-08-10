import os
import cv2
import numpy as np
import json
import mediapipe as mp
from pytubefix import YouTube
from math import degrees, atan2

# Created output directories
os.makedirs('output/frames', exist_ok=True)
os.makedirs('output/annotated', exist_ok=True)

# MediaPipe setup
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

VIDEO_URL = "https://www.youtube.com/shorts/vSX3IRxGnNY"
FRAME_INTERVAL = 5  # Extract every 5th frame

LANDMARKS = {
    'left_shoulder': mp_pose.PoseLandmark.LEFT_SHOULDER.value,
    'right_shoulder': mp_pose.PoseLandmark.RIGHT_SHOULDER.value,
    'left_elbow': mp_pose.PoseLandmark.LEFT_ELBOW.value,
    'right_elbow': mp_pose.PoseLandmark.RIGHT_ELBOW.value,
    'left_wrist': mp_pose.PoseLandmark.LEFT_WRIST.value,
    'right_wrist': mp_pose.PoseLandmark.RIGHT_WRIST.value,
    'left_hip': mp_pose.PoseLandmark.LEFT_HIP.value,
    'right_hip': mp_pose.PoseLandmark.RIGHT_HIP.value,
    'left_knee': mp_pose.PoseLandmark.LEFT_KNEE.value,
    'right_knee': mp_pose.PoseLandmark.RIGHT_KNEE.value,
    'left_ankle': mp_pose.PoseLandmark.LEFT_ANKLE.value,
    'right_ankle': mp_pose.PoseLandmark.RIGHT_ANKLE.value,
    'nose': mp_pose.PoseLandmark.NOSE.value
}

def download_youtube_video(url, output_path='video.mp4'):
    """Download YouTube video using pytube"""
    print(f"Downloading video from {url}...")
    try:
        yt = YouTube(url)
        stream = yt.streams.filter(progressive=True, file_extension='mp4').order_by('resolution').desc().first()
        stream.download(filename=output_path)
        print(f"Video downloaded to {output_path}")
        return output_path
    except Exception as e:
        print(f"Error downloading video: {e}")
        return None

def extract_frames(video_path, output_dir='output/frames', interval=FRAME_INTERVAL):
    """Extract frames from video at specified intervals"""
    print(f"Extracting frames from {video_path}...")
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_count = 0
    frames = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % interval == 0:
            frame_path = os.path.join(output_dir, f"frame_{saved_count:03d}.jpg")
            cv2.imwrite(frame_path, frame)
            frames.append({
                'path': frame_path,
                'frame_number': frame_count,
                'index': saved_count
            })
            saved_count += 1
            
        frame_count += 1
        
    cap.release()
    print(f"Extracted {saved_count} frames to {output_dir}")
    return frames

def calculate_angle(a, b, c):
    """Calculate angle between three points"""
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    
    ba = a - b
    bc = c - b
    
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    
    return np.degrees(angle)

def calculate_vertical_angle(a, b):
    """Calculate angle between a line and vertical axis"""
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    
    vector = b - a
    
    vertical = np.array([0, -1])
    
    dot_product = np.dot(vector, vertical)
    norm_product = np.linalg.norm(vector) * np.linalg.norm(vertical)
    
    cosine_angle = dot_product / norm_product
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    
    return np.degrees(angle)

def calculate_horizontal_distance(a, b):
    """Calculate horizontal distance between two points"""
    return abs(a.x - b.x)

def analyze_pose(frame_data, min_detection_confidence=0.5):
    """Analyze pose in each frame and calculate biomechanical metrics"""
    print("Analyzing pose in frames...")
    results = []
    
    with mp_pose.Pose(static_image_mode=True, model_complexity=2, min_detection_confidence=min_detection_confidence) as pose:
        for frame in frame_data:
            image = cv2.imread(frame['path'])
            image_height, image_width, _ = image.shape
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pose_results = pose.process(image_rgb)
            
            # Skip if no pose detected
            if not pose_results.pose_landmarks:
                continue
                
            landmarks = pose_results.pose_landmarks.landmark
            
            # Calculate metrics
            metrics = {}
            
            # Front Elbow Angle (assuming right arm is front for a right-handed batsman)
            try:
                metrics['front_elbow_angle'] = calculate_angle(
                    landmarks[LANDMARKS['right_shoulder']],
                    landmarks[LANDMARKS['right_elbow']],
                    landmarks[LANDMARKS['right_wrist']]
                )
            except:
                metrics['front_elbow_angle'] = None
                
            # Spine Lean (angle between hips and shoulders)
            try:
                # Calculate midpoints
                hip_mid_x = (landmarks[LANDMARKS['left_hip']].x + landmarks[LANDMARKS['right_hip']].x) / 2
                hip_mid_y = (landmarks[LANDMARKS['left_hip']].y + landmarks[LANDMARKS['right_hip']].y) / 2
                hip_mid = type('obj', (object,), {'x': hip_mid_x, 'y': hip_mid_y})
                
                shoulder_mid_x = (landmarks[LANDMARKS['left_shoulder']].x + landmarks[LANDMARKS['right_shoulder']].x) / 2
                shoulder_mid_y = (landmarks[LANDMARKS['left_shoulder']].y + landmarks[LANDMARKS['right_shoulder']].y) / 2
                shoulder_mid = type('obj', (object,), {'x': shoulder_mid_x, 'y': shoulder_mid_y})
                
                metrics['spine_lean'] = calculate_vertical_angle(hip_mid, shoulder_mid)
            except:
                metrics['spine_lean'] = None
                
            # Foot Placement Angle (simplified - using ankle positions)
            try:
                # For simplicity, we'll measure the angle between ankles relative to horizontal
                left_ankle = landmarks[LANDMARKS['left_ankle']]
                right_ankle = landmarks[LANDMARKS['right_ankle']]
                
                # Calculate angle between ankles and horizontal
                dx = right_ankle.x - left_ankle.x
                dy = right_ankle.y - left_ankle.y
                metrics['foot_placement_angle'] = degrees(atan2(dy, dx))
            except:
                metrics['foot_placement_angle'] = None
                
            # Head-Knee Alignment (horizontal distance between head and front knee)
            try:
                # Assuming right knee is front knee for right-handed batsman
                metrics['head_knee_alignment'] = calculate_horizontal_distance(
                    landmarks[LANDMARKS['nose']],
                    landmarks[LANDMARKS['right_knee']]
                )
            except:
                metrics['head_knee_alignment'] = None
            
            # Create annotated image
            annotated_image = image.copy()
            mp_drawing.draw_landmarks(
                annotated_image, 
                pose_results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS
            )
            
            # Add metrics text to image
            y_pos = 30
            for metric, value in metrics.items():
                if value is not None:
                    text = f"{metric}: {value:.2f}"
                    cv2.putText(annotated_image, text, (10, y_pos), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                    y_pos += 30
            
            # Save annotated image
            annotated_path = os.path.join('output/annotated', f"annotated_{frame['index']:03d}.jpg")
            cv2.imwrite(annotated_path, annotated_image)
            
            # Add results
            results.append({
                'frame_number': frame['frame_number'],
                'frame_path': frame['path'],
                'annotated_path': annotated_path,
                'metrics': metrics
            })
    
    print(f"Analyzed {len(results)} frames")
    return results

def score_technique(analysis_results):
    """Score the cricket cover drive technique based on biomechanical metrics"""
    print("Scoring technique...")
    
    # Define ideal ranges for each metric
    ideal_ranges = {
        'front_elbow_angle': (140, 180),  # Relatively straight arm
        'spine_lean': (70, 90),          # Upright spine
        'foot_placement_angle': (-30, 30),  # Foot pointing towards target
        'head_knee_alignment': (0, 0.1)   # Head over knee (normalized)
    }
    
    # Initialize scores
    scores = {
        'footwork': 0,
        'balance': 0,
        'bat_swing': 0,
        'head_position': 0,
        'follow_through': 0
    }
    
    # Count valid frames for each category
    valid_counts = {category: 0 for category in scores.keys()}
    
    # Analyze each frame
    for result in analysis_results:
        metrics = result['metrics']
        
        # Footwork score (based on foot placement angle)
        if metrics['foot_placement_angle'] is not None:
            angle = metrics['foot_placement_angle']
            ideal_min, ideal_max = ideal_ranges['foot_placement_angle']
            
            if ideal_min <= angle <= ideal_max:
                scores['footwork'] += 10
            else:
                # Deduct points based on how far from ideal range
                deviation = min(abs(angle - ideal_min), abs(angle - ideal_max))
                scores['footwork'] += max(0, 10 - (deviation / 10))
                
            valid_counts['footwork'] += 1
        
        # Balance score (based on spine lean)
        if metrics['spine_lean'] is not None:
            lean = metrics['spine_lean']
            ideal_min, ideal_max = ideal_ranges['spine_lean']
            
            if ideal_min <= lean <= ideal_max:
                scores['balance'] += 10
            else:
                # Deduct points based on how far from ideal range
                deviation = min(abs(lean - ideal_min), abs(lean - ideal_max))
                scores['balance'] += max(0, 10 - (deviation / 5))
                
            valid_counts['balance'] += 1
        
        # Bat swing score (based on front elbow angle)
        if metrics['front_elbow_angle'] is not None:
            angle = metrics['front_elbow_angle']
            ideal_min, ideal_max = ideal_ranges['front_elbow_angle']
            
            if ideal_min <= angle <= ideal_max:
                scores['bat_swing'] += 10
            else:
                # Deduct points based on how far from ideal range
                deviation = min(abs(angle - ideal_min), abs(angle - ideal_max))
                scores['bat_swing'] += max(0, 10 - (deviation / 5))
                
            valid_counts['bat_swing'] += 1
        
        # Head position score (based on head-knee alignment)
        if metrics['head_knee_alignment'] is not None:
            alignment = metrics['head_knee_alignment']
            # Normalize by image width (assuming alignment is in range [0,1])
            ideal_min, ideal_max = ideal_ranges['head_knee_alignment']
            
            if ideal_min <= alignment <= ideal_max:
                scores['head_position'] += 10
            else:
                # Deduct points based on how far from ideal range
                deviation = min(abs(alignment - ideal_min), abs(alignment - ideal_max))
                scores['head_position'] += max(0, 10 - (deviation * 50))  # Scale factor for normalized values
                
            valid_counts['head_position'] += 1
    
    # Follow-through score (based on final frames)
    # For simplicity, we'll use the average of other scores for follow-through
    # In a real implementation, you would analyze the continuity of movement
    other_scores = [scores[category] / max(1, valid_counts[category]) for category in ['footwork', 'balance', 'bat_swing']]
    scores['follow_through'] = sum(other_scores) / len(other_scores)
    valid_counts['follow_through'] = 1
    
    # Calculate average scores
    final_scores = {}
    for category in scores:
        if valid_counts[category] > 0:
            final_scores[category] = round(scores[category] / valid_counts[category], 1)
        else:
            final_scores[category] = 0.0
    
    # Calculate overall score
    final_scores['overall'] = round(sum(final_scores.values()) / len(final_scores), 1)
    
    return final_scores

def generate_feedback(scores):
    """Generate textual feedback based on scores"""
    feedback = {
        'scores': scores,
        'comments': {}
    }
    
    # Generate comments based on scores
    if scores['footwork'] < 5:
        feedback['comments']['footwork'] = "Poor foot placement. Work on positioning your front foot towards the target."
    elif scores['footwork'] < 8:
        feedback['comments']['footwork'] = "Decent footwork, but could improve front foot positioning."
    else:
        feedback['comments']['footwork'] = "Excellent footwork with proper foot placement."
    
    if scores['balance'] < 5:
        feedback['comments']['balance'] = "Poor balance. Focus on maintaining an upright spine."
    elif scores['balance'] < 8:
        feedback['comments']['balance'] = "Reasonable balance, but work on maintaining spine position."
    else:
        feedback['comments']['balance'] = "Great balance throughout the shot."
    
    if scores['bat_swing'] < 5:
        feedback['comments']['bat_swing'] = "Poor bat swing. Work on maintaining a straighter front elbow."
    elif scores['bat_swing'] < 8:
        feedback['comments']['bat_swing'] = "Decent bat swing, but front elbow could be straighter."
    else:
        feedback['comments']['bat_swing'] = "Excellent bat swing technique with proper elbow position."
    
    if scores['head_position'] < 5:
        feedback['comments']['head_position'] = "Poor head position. Keep your head over the front knee."
    elif scores['head_position'] < 8:
        feedback['comments']['head_position'] = "Head position could be improved to align better with front knee."
    else:
        feedback['comments']['head_position'] = "Excellent head position, well aligned with front knee."
    
    if scores['follow_through'] < 5:
        feedback['comments']['follow_through'] = "Poor follow-through. Complete your shot with full extension."
    elif scores['follow_through'] < 8:
        feedback['comments']['follow_through'] = "Decent follow-through, but could extend more fully."
    else:
        feedback['comments']['follow_through'] = "Excellent follow-through with complete extension."
    
    if scores['overall'] < 5:
        feedback['comments']['overall'] = "Your cover drive needs significant improvement. Focus on the basics."
    elif scores['overall'] < 8:
        feedback['comments']['overall'] = "Decent cover drive with room for improvement in specific areas."
    else:
        feedback['comments']['overall'] = "Excellent cover drive technique overall!"
    
    return feedback

def save_results(analysis_results, scores, feedback, output_file='output/feedback.json'):
    """Save analysis results and feedback to JSON file"""
    output = {
        'analysis': [{
            'frame_number': result['frame_number'],
            'frame_path': result['frame_path'],
            'annotated_path': result['annotated_path'],
            'metrics': result['metrics']
        } for result in analysis_results],
        'scores': scores,
        'feedback': feedback
    }
    
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=4)
    
    print(f"Results saved to {output_file}")

def main():
    # Download video
    video_path = download_youtube_video(VIDEO_URL)
    if not video_path:
        print("Failed to download video. Exiting.")
        return
    
    # Extract frames
    frames = extract_frames(video_path)
    
    # Analyze pose
    analysis_results = analyze_pose(frames)
    
    # Score technique
    scores = score_technique(analysis_results)
    
    # Generate feedback
    feedback = generate_feedback(scores)
    
    # Save results
    save_results(analysis_results, scores, feedback)
    
    print("\nAnalysis complete!")
    print("\nScores:")
    for category, score in scores.items():
        print(f"{category}: {score}/10")
    
    print("\nSee output/feedback.json for detailed results")
    print("See output/annotated/ for annotated frames")

if __name__ == "__main__":
    main()