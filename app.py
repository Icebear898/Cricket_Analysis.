import streamlit as st
import os
import cv2
import json
import numpy as np
import matplotlib.pyplot as plt
from main import download_youtube_video, extract_frames, analyze_pose, score_technique, generate_feedback, save_results

st.set_page_config(page_title="Cricket Cover Drive Analyzer", layout="wide")

st.title("Cricket Cover Drive Analyzer")
st.markdown("""
This app analyzes cricket cover drive technique using pose estimation. 
Upload a video or use a YouTube link to get biomechanical analysis and feedback.
""")

tab1, tab2, tab3 = st.tabs(["Analysis", "Results", "About"])

with tab1:
    st.header("Video Analysis")
    
    input_option = st.radio(
        "Select input method:",
        ("YouTube URL", "Upload Video")
    )
    
    video_path = None
    
    if input_option == "YouTube URL":
        youtube_url = st.text_input("Enter YouTube URL", "https://www.youtube.com/shorts/vSX3IRxGnNY")
        if st.button("Download and Analyze"):
            with st.spinner("Downloading video..."):
                video_path = download_youtube_video(youtube_url)
                if video_path:
                    st.success(f"Video downloaded successfully!")
                    st.session_state.video_path = video_path  # Store in session state
                    st.video(video_path)
                else:
                    st.error("Failed to download video. Please check the URL.")
    else:
        uploaded_file = st.file_uploader("Upload a cricket video", type=["mp4", "mov", "avi"])
        if uploaded_file is not None:
            # Save uploaded file
            video_path = "uploaded_video.mp4"
            with open(video_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.success("Video uploaded successfully!")
            st.session_state.video_path = video_path  # Store in session state
            st.video(video_path)
    
    # Analysis options
    if 'video_path' in st.session_state:
        video_path = st.session_state.video_path
        st.subheader("Analysis Options")
        col1, col2 = st.columns(2)
        
        with col1:
            frame_interval = st.slider("Frame Interval", 1, 30, 5, 
                                      help="Extract every Nth frame. Lower values give more detailed analysis but take longer.")
        
        with col2:
            detection_confidence = st.slider("Detection Confidence", 0.1, 1.0, 0.5, 0.1,
                                           help="Minimum confidence for pose detection. Higher values are more strict.")
        
        if st.button("Run Analysis"):
            try:
                with st.spinner("Extracting frames..."):
                    frames = extract_frames(video_path, interval=frame_interval)
                    st.session_state.frames = frames
                    st.success(f"Extracted {len(frames)} frames")
                
                with st.spinner("Analyzing pose..."):
                    analysis_results = analyze_pose(frames, min_detection_confidence=detection_confidence)
                    st.session_state.analysis_results = analysis_results
                    st.success(f"Analyzed {len(analysis_results)} frames")
                
                with st.spinner("Scoring technique..."):
                    scores = score_technique(analysis_results)
                    feedback = generate_feedback(scores)
                    save_results(analysis_results, scores, feedback)
                    
                    st.session_state.scores = scores
                    st.session_state.feedback = feedback
                    
                    st.success("Analysis complete! Go to Results tab to see the findings.")
            except Exception as e:
                st.error(f"An error occurred during analysis: {str(e)}")
                st.info("Please try again with different parameters or a different video.")
                import traceback
                st.code(traceback.format_exc())

# Results tab
with tab2:
    st.header("Analysis Results")
    
    if 'scores' in st.session_state and 'feedback' in st.session_state:
        scores = st.session_state.scores
        feedback = st.session_state.feedback
        
        # Display scores
        st.subheader("Technique Scores (out of 10)")
        
        # Create radar chart for scores
        categories = list(scores.keys())
        if 'overall' in categories:
            categories.remove('overall')  # Remove overall from radar chart
            
        values = [scores[cat] for cat in categories]
        
        # Create a figure for the radar chart
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, polar=True)
        
        # Number of categories
        N = len(categories)
        
        # Compute angle for each category
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # Close the loop
        
        # Add values (and close the loop)
        values += values[:1]
        
        # Draw the chart
        ax.plot(angles, values, linewidth=2, linestyle='solid')
        ax.fill(angles, values, alpha=0.4)
        
        # Add category labels
        plt.xticks(angles[:-1], categories)
        
        # Add radial labels
        ax.set_rlabel_position(0)
        plt.yticks([2, 4, 6, 8, 10], ["2", "4", "6", "8", "10"], color="grey", size=8)
        plt.ylim(0, 10)
        
        # Add title
        plt.title("Technique Scores", size=14, y=1.1)
        
        # Display the chart
        st.pyplot(fig)
        
        # Display overall score
        st.metric("Overall Score", f"{scores['overall']}/10")
        
        # Display feedback
        st.subheader("Feedback")
        for category, comment in feedback['comments'].items():
            st.markdown(f"**{category.title()}**: {comment}")
        
        # Display annotated frames
        st.subheader("Annotated Frames")
        if 'analysis_results' in st.session_state:
            analysis_results = st.session_state.analysis_results
            
            # Create columns for images
            cols = st.columns(3)
            
            # Display a subset of frames (to avoid too many images)
            display_frames = analysis_results[:9]  # Show up to 9 frames
            
            for i, result in enumerate(display_frames):
                col_idx = i % 3
                with cols[col_idx]:
                    st.image(result['annotated_path'], caption=f"Frame {result['frame_number']}")
        
        # Option to download results
        with open('output/feedback.json', 'r') as f:
            json_data = f.read()
            
        st.download_button(
            label="Download Analysis Results (JSON)",
            data=json_data,
            file_name="cricket_analysis_results.json",
            mime="application/json"
        )
    else:
        st.info("No analysis results yet. Go to the Analysis tab to analyze a video.")

# About tab
with tab3:
    st.header("About Cricket Cover Drive Analyzer")
    
    st.markdown("""
    ## How It Works
    
    This application uses computer vision and pose estimation to analyze cricket cover drive technique:
    
    1. **Video Processing**: Extracts frames from the uploaded or YouTube video
    2. **Pose Estimation**: Uses MediaPipe to detect body keypoints in each frame
    3. **Biomechanical Analysis**: Calculates key metrics like elbow angle, spine lean, etc.
    4. **Scoring**: Evaluates technique based on comparison with ideal ranges
    5. **Feedback**: Generates personalized feedback based on the analysis
    
    ## Metrics Analyzed
    
    - **Front Elbow Angle**: Angle between upper arm and forearm of front hand (should be 160-180 degrees)
    - **Back Elbow Angle**: Angle between upper arm and forearm of back hand (should be 160-180 degrees)
    - **Spine Lean**: Angle between vertical and line from hips to shoulders (should be 70-90 degrees)
    - **Foot Placement Angle**: Angle between front foot and pitch direction (should be (-30)-35 degrees)
    - **Head-Knee Alignment**: Vertical alignment of head and front knee (0-0.1)
    
    ## Scoring System
    
    Each aspect of the cover drive is scored out of 10 based on how closely it matches ideal technique:
    
    - **Footwork**: Evaluates foot placement and stability
    - **Balance**: Measures body alignment and stability
    - **Bat Swing**: Analyzes bat path and elbow position
    - **Head Position**: Evaluates head stability and alignment
    - **Follow-through**: Assesses completion of the shot
    
    ## Technologies Used
    
    - **Streamlit**: Web application framework
    - **MediaPipe**: Pose estimation
    - **OpenCV**: Image processing
    - **NumPy**: Numerical calculations
    - **Matplotlib**: Data visualization
    """)

# Add footer
st.markdown("---")
st.markdown("Cricket Cover Drive Analyzer | Created for AthleteRise Assignment")