from typing import Union
from fastapi import APIRouter
from pydantic import BaseModel
from youtube_transcript_api import YouTubeTranscriptApi , TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough , RunnableLambda
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from models.models import RetrieverRequest , TranscriptRequest
from fastapi.responses import JSONResponse
from langchain_core.messages import HumanMessage
import cv2
import yt_dlp
import os
from PIL import Image
import tempfile
import base64

# Load environment variables
load_dotenv()

def encode_image(image_path):
    """Encode image to base64"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def summarize_frames(frame_path: str):
    """
    Summarize a single frame using Google Gemini Vision
    """
    try:
        # Initialize the Gemini Vision model
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))
        
        # Encode image to base64
        base64_image = encode_image(frame_path)
        
        # Create message with text and image
        message = HumanMessage(
            content=[
                {"type": "text", "text": "Describe what is in the video frame. Extract any technical information, hand gestures, programming code, etc."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
            ]
        )

        # Generate the summary
        response = llm.invoke([message])
        return response.content

    except Exception as e:
        return str(e)

def extract_frames_from_video(video_id: str, interval_seconds: int):
    """
    Extract frames from YouTube video at specified intervals
    
    Args:
        video_id: YouTube video ID
        interval_seconds: Extract frame every N seconds
    
    Returns:
        List of frame file paths
    """
    try:
        # YouTube URL
        url = f"https://www.youtube.com/watch?v={video_id}"
            
        # Create temp directory for video
        with tempfile.TemporaryDirectory() as temp_dir:
            # Download video
            ydl_opts = {
                'format': 'best[height<=720]',  # Lower quality for faster processing
                'outtmpl': f'{temp_dir}/%(id)s.%(ext)s',
            }
            
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
            
            # Find downloaded video file
            video_files = [f for f in os.listdir(temp_dir) if f.endswith(('.mp4', '.webm', '.mkv'))]
            if not video_files:
                raise Exception("No video file found")
            
            video_path = os.path.join(temp_dir, video_files[0])
            
            # Extract frames
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_interval = int(fps * interval_seconds)
            
            frames = []
            frame_count = 0
            
            # Create frames directory
            frames_dir = f"./frames/{video_id}"
            os.makedirs(frames_dir, exist_ok=True)
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % frame_interval == 0:
                    timestamp = frame_count / fps
                    frame_filename = f"{frames_dir}/frame_{int(timestamp)}s.jpg"
                    cv2.imwrite(frame_filename, frame)
                    frames.append({
                        "path": frame_filename,
                        "timestamp": timestamp
                    })
                
                frame_count += 1
            
            cap.release()
            return frames
            
    except Exception as e:
        print(f"Error: {e}")
        return []

def extract_video_metadata(video_id):
    """Extract YouTube video metadata"""
    ydl_opts = {'quiet': True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
        
    return {
        "title": info.get('title'),
        "description": info.get('description'),
        "tags": info.get('tags', []),
        "categories": info.get('categories', []),
        "duration": info.get('duration'),
        "upload_date": info.get('upload_date'),
        "view_count": info.get('view_count'),
        "like_count": info.get('like_count'),
        "channel": info.get('uploader'),
        "thumbnail": info.get('thumbnail')
    }




if __name__ == "__main__":
    # First extract frames
    # frames = extract_frames_from_video("7sLfLeXDy1g", 30)
    res = extract_video_metadata("7sLfLeXDy1g")
    
    print(res)
