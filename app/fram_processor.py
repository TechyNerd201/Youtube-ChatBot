from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
import cv2
import yt_dlp
import os
from PIL import Image
import tempfile
import base64
from dotenv import load_dotenv
from logger.logger import get_logger
from app.MetadataService import create_chunk_metadata ,create_prefix_content

logger = get_logger(__name__)

load_dotenv()


# Enhancements :- parallel llm calling , retry logic , asycn processing



class FrameProcessor:
    def __init__(self, video_id: str, interval_seconds: int):
        logger.info("FrameProcessor initialized")
        self.video_id = video_id
        self.interval_seconds = interval_seconds

    def extract_frames_from_video(self):
        """
        Extract frames from YouTube video at specified intervals
        
        Args:
            video_id: YouTube video ID
            interval_seconds: Extract frame every N seconds
        
        Returns:
            List of frame file paths
        """
        try:
            logger.info('Extracting frames from youtube video.')
            video_id = self.video_id
            interval_seconds = self.interval_seconds
        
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
                logger.info("Completed fetching the frames from the video")
                return frames
                
        except Exception as e:
            logger.error(f"Error extracting frames: {e}")
            raise Exception(f"Error extracting frames: {e}")

    def encode_image(self, image_path):
        try:
            logger.info("Encoding the image")
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            print(f"Error encoding image: {e}")
            raise Exception(f"Error encoding image: {e}")

    def summarize_frames(self, frame_path: str):
        """
        Summarize a single frame using Google Gemini Pro Vision

        Args:
            frame: Frame object containing path and timestamp

        Returns:
            Summary of the frame
        """
        try:
            logger.info('Summarizing the frame ')
            # Load the image from the JPEG file
            image = Image.open(frame_path)
            logger.info('Image loaded successfully')
            # Initialize the Gemini Pro Vision model
            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))
            base_64_image = self.encode_image(frame_path)
            # Define the image message
            image_prompt = HumanMessage(
            content=[
                {"type": "text", "text": "Describe  what is in the  video frame. Extract any technical information , hand gestures , programming code ,etc."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base_64_image}"}},
            ])

            response = llm.invoke([image_prompt])
            logger.info('Completed summarizing the frame')
            return response.content

        except Exception as e:
            logger.error(f"Error while summarizing the frames: {e}")
            raise Exception(f"Error while summarizing the frames: {e}")

    def store_frame_summaries_in_chroma(self, frame_documents):
        """Store frame summaries in ChromaDB"""
        try:
            # Initialize embedder
            logger.info('Storing the frame summaries in ChromaDB')
            embedder = GoogleGenerativeAIEmbeddings(
                model="text-embedding-004", 
                google_api_key=os.getenv("GOOGLE_API_KEY")
            )
            logger.info('Embedder initialized')
            # Load existing vector store
            vector_store = Chroma(
                embedding_function=embedder, 
                persist_directory="./chroma_db"
            )

            # Add frame documents to vector store
            if frame_documents:
                vector_store.add_documents(frame_documents)
                print(f"Added {len(frame_documents)} frame summaries to ChromaDB")
            logger.info('Completed storing the frame summaries in ChromaDB')
            logger.info(f"Added {len(frame_documents)} frame summaries to ChromaDB")
            return True
            
        except Exception as e:
            print(f"Error storing frame summaries: {e}")
            return 0

    def frame_process(self):
        try:
            logger.info("Processing the frames!!!!!")
            frame_documents = [] 
            frames = self.extract_frames_from_video()

            for frame in frames:
                summary = self.summarize_frames(frame["path"])
                if summary and isinstance(summary, str):
                    metadata = create_chunk_metadata(self.video_id, "frame" , timestamp = frame["timestamp"], frame_path = frame["path"])

                    summary_content = create_prefix_content(self.video_id, summary)

                    doc = Document(page_content=summary_content, metadata=metadata)
                    frame_documents.append(doc)
            
            res = self.store_frame_summaries_in_chroma(frame_documents)
            return res
        except Exception as e:
            logger.error(f"Error processing frames: {e}")
            raise Exception(f"Error processing frames: {e}")

        finally:
            logger.info("Completed processing the frames!!!!!")
    


