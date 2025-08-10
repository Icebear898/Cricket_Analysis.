# Cricket Cover Drive Analysis

This project analyzes a cricket cover drive shot using pose estimation to provide biomechanical feedback and scoring. It extracts frames from a YouTube video, applies MediaPipe pose detection, calculates key biomechanical metrics, and generates a comprehensive analysis with scores and feedback.

## Features

- Downloads a specific cricket cover drive video from YouTube
- Extracts key frames from the video
- Applies pose estimation to detect body keypoints
- Calculates biomechanical metrics:
  - Front Elbow Angle
  - Spine Lean
  - Foot Placement Angle
  - Head-Knee Alignment
- Scores the cover drive on five aspects:
  - Footwork
  - Balance
  - Bat Swing
  - Head Position
  - Follow-through
- Generates annotated images with pose overlay
- Provides detailed feedback in JSON format

## Requirements

```
pytube>=12.1.0
opencv-python>=4.7.0
mediapipe>=0.10.0
numpy>=1.24.0
```

## Installation

1. Clone this repository
2. Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

### Command Line Interface

Run the main script:

```bash
python main.py
```

The script will:
1. Download the cricket cover drive video
2. Extract frames at regular intervals
3. Analyze the pose in each frame
4. Calculate biomechanical metrics
5. Score the technique
6. Generate feedback
7. Save results to `output/feedback.json`
8. Save annotated frames to `output/annotated/`

### Web Interface (Bonus)

For a more interactive experience, run the Streamlit web app:

```bash
streamlit run app.py
```

The web interface provides:
- Options to upload a video or use a YouTube link
- Interactive controls for analysis parameters
- Visual display of results with radar charts
- Annotated frame viewer
- Downloadable analysis results

## How the Scoring System Works

The scoring system evaluates five key aspects of the cover drive, each scored out of 10:

1. **Footwork**: Evaluates the placement and angle of the front foot. Ideal foot placement should be towards the target with a proper angle.

2. **Balance**: Measures the spine lean angle. An upright spine (70-90 degrees) indicates good balance.

3. **Bat Swing**: Analyzes the front elbow angle. A straighter front elbow (140-180 degrees) indicates proper bat swing technique.

4. **Head Position**: Evaluates the alignment of the head with the front knee. Proper alignment indicates good head position.

5. **Follow-through**: Assesses the completion of the shot based on the continuity of movement across frames.

Each metric is compared against ideal ranges derived from professional cricket techniques. Points are deducted based on deviation from these ideal ranges.

## Output

- **Annotated Images**: Frames with pose skeleton overlay and metrics displayed
- **Feedback JSON**: Contains detailed analysis including:
  - Frame-by-frame metrics
  - Scores for each aspect
  - Overall score
  - Textual feedback and recommendations

## Project Structure

```
├── main.py              # Main script for command line analysis
├── app.py               # Streamlit web application
├── requirements.txt     # Dependencies
├── README.md           # Documentation
├── output/             # Output directory
│   ├── frames/         # Extracted video frames
│   ├── annotated/      # Annotated frames with pose
│   └── feedback.json   # Analysis results and feedback
└── video.mp4           # Downloaded video
```

## Future Improvements

- Implement bat tracking for more accurate swing path analysis
- Add comparison with professional player techniques
- Create a web UI using Streamlit for interactive analysis
- Support analysis of multiple shots and players
- Implement real-time analysis from webcam feed