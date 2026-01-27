from .base_processor import BaseProcessor
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
import cv2
import yt_dlp
import os
from PIL import Image
import tempfile
import base64
from dotenv import load_dotenv
from logger.logger import get_logger
from app.MetadataService import create_chunk_metadata, create_prefix_content

logger = get_logger(__name__)
load_dotenv()

class FrameProcessor(BaseProcessor):
    def __init__(self, video_id: str, interval_seconds: int = 30):
        super().__init__(video_id)
        self.interval_seconds = interval_seconds
        logger.info("FrameProcessor initialized")

    def extract_data(self):
        """Extract frames from YouTube video"""
        try:
            logger.info('Extracting frames from youtube video.')
            url = f"https://www.youtube.com/watch?v={self.video_id}"
            
            with tempfile.TemporaryDirectory() as temp_dir:
                ydl_opts = {
                    'format': 'bestvideo[ext=mp4][height<=720]/bestvideo[height<=720]',
                    'outtmpl': f'{temp_dir}/%(id)s.%(ext)s',
                    'quiet': True,
                    'no_warnings': True,
                    'ignoreerrors': True,
                }
                
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([url])
                
                video_files = [f for f in os.listdir(temp_dir) if f.endswith(('.mp4', '.webm', '.mkv'))]
                if not video_files:
                    raise Exception("No video file found")
                
                video_path = os.path.join(temp_dir, video_files[0])
                
                cap = cv2.VideoCapture(video_path)
                fps = cap.get(cv2.CAP_PROP_FPS)
                frame_interval = int(fps * self.interval_seconds)
                
                frames = []
                frame_count = 0
                frames_dir = f"./frames/{self.video_id}"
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
                logger.info("Completed extracting frames")
                return frames
                
        except Exception as e:
            logger.error(f"Error extracting frames: {e}")
            raise

    def process_to_documents(self, frames):
        """Process frames to documents with summaries"""
        if not frames:
            logger.warning("No frames to process.")
            return []
        try:
            documents = []
            
            for frame in frames:
                summary = self._summarize_frame(frame["path"])
                if summary:
                    metadata = create_chunk_metadata(
                        self.video_id, 
                        "frame", 
                        timestamp=frame["timestamp"],
                        frame_path=frame["path"]
                    )
                    content = create_prefix_content(self.video_id, summary)
                    documents.append(Document(page_content=content, metadata=metadata))
            
            return documents
        except Exception as e:
            logger.error(f"Error processing frames to documents: {e}")
            raise Exception(f"Error processing frames to documents: {e}")

    def _summarize_frame(self, frame_path: str):
        """Summarize frame using Gemini Vision"""
        try:
            if not os.path.exists(frame_path) or os.path.getsize(frame_path) == 0:
                logger.warning(f"Frame not found or empty: {frame_path}")
                return None
            try:
                Image.open(frame_path).verify()
            except Exception as e:
                logger.warning(f"Corrupted frame skipped: {frame_path}, error: {e}")
                return None
            llm = ChatGoogleGenerativeAI(
                model="gemini-1.5-flash", 
                google_api_key=os.getenv("GOOGLE_API_KEY")
            )
            
            with open(frame_path, "rb") as image_file:
                base64_image = base64.b64encode(image_file.read()).decode('utf-8')
            
            prompt = HumanMessage(content=[
                {"type": "text", "text": "Describe what is in the video frame. Extract any technical information, hand gestures, programming code, etc."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
            ])

            response = llm.invoke([prompt])
            return response.content

        except Exception as e:
            logger.error(f"Error summarizing frame: {e}")
            return None

    def process(self):
        """Main processing method"""
        try:
            logger.info("Starting frame processing")
            if self.check_existing_data("frame"):
                logger.info(f"Data already exists for the frame of videoid:{self.video_id}. Skipping processing.")
                return False
            frames = self.extract_data()
            if not frames:
                logger.info("No frames extracted from the video. Skipping processing.")
                return False

            documents = self.process_to_documents(frames)
            print('\n\n\n\n\n\n')
            print( documents)
            count = self.store_documents(documents)
            logger.info(f"Processed {count} frame documents")
            return True

        except Exception as e:
            logger.error(f"Frame processing failed: {e}")
            raise Exception(f"Frame processing failed: {e}")
