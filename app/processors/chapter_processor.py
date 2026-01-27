from .base_processor import BaseProcessor
from langchain_core.documents import Document
import yt_dlp
from logger.logger import get_logger
from app.MetadataService import create_chunk_metadata, create_prefix_content

logger = get_logger(__name__)

class ChapterProcessor(BaseProcessor):
    def __init__(self, video_id: str):
        super().__init__(video_id)
        logger.info("ChapterProcessor initialized")

    def extract_data(self):
        """Extract chapters from YouTube video"""
        try:
            logger.info(f"Extracting chapters for video {self.video_id}")
            url = f"https://www.youtube.com/watch?v={self.video_id}"
            ydl_opts = {'quiet': True}
            
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                chapters = info.get('chapters') or []
                
            logger.info(f"Found {len(chapters)} chapters")
            return chapters
        except Exception as e:
            logger.error(f"Error extracting chapters: {e}")
            raise

    def process_to_documents(self, chapters):
        """Process chapters to documents"""
        if not chapters:
            logger.warning("No chapters found")
            return []
        
        documents = []
        for i, chapter in enumerate(chapters):
            start_time = chapter.get('start_time', 0)
            end_time = chapter.get('end_time', 0)
            duration = end_time - start_time if end_time > start_time else 0
            
            content = f"Chapter {i+1}: {chapter.get('title', 'Untitled')}. Duration: {duration}s. Topics covered in this section."
            
            metadata = create_chunk_metadata(
                self.video_id,
                "chapter",
                timestamp=start_time,
                duration=duration,
                chapter_title=chapter.get('title'),
                chapter_index=i
            )
            
            full_content = create_prefix_content(self.video_id, content)
            documents.append(Document(page_content=full_content, metadata=metadata))
        
        return documents

    def process(self):
        """Main processing method"""
        try:
            if self.check_existing_data("chapter"):
                logger.info("Chapter data already exists. Skipping processing.")
                return 0
                
            chapters = self.extract_data()
            documents = self.process_to_documents(chapters)
            if not documents:
                return 0
            count = self.store_documents(documents)
            
            logger.info(f"Processed {count} chapter documents")
            return count
            
        except Exception as e:
            logger.error(f"Chapter processing failed: {e}")
            raise Exception(f"Chapter processing failed: {e}")
