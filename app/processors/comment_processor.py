# app/processors/comment_processor.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from app.processors.base_processor import BaseProcessor
from langchain_core.documents import Document
from app.MetadataService import create_chunk_metadata, create_prefix_content
from logger.logger import get_logger
import yt_dlp

logger = get_logger(__name__)

class CommentProcessor(BaseProcessor):
    def __init__(self, video_id: str, max_comments: int = 50):
        super().__init__(video_id)
        self.max_comments = max_comments
        logger.info("CommentProcessor initialized")

    def extract_data(self):
        """Extract comments from YouTube video"""
        try:
            logger.info(f"Extracting comments for video {self.video_id}")
            url = f"https://www.youtube.com/watch?v={self.video_id}"
            
            ydl_opts = {
                'quiet': True,
                'no_warnings': True,
                'getcomments': True,
                'max_comments': self.max_comments
            }
            
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                comments = info.get('comments', [])
                
                # Filter quality comments
                filtered_comments = [
                    {
                        'text': comment.get('text', ''),
                        'like_count': comment.get('like_count', 0),
                        'author': comment.get('author', 'Unknown')
                    }
                    for comment in comments
                    if (comment.get('text', '') and 
                        len(comment.get('text', '')) > 10 and
                        comment.get('like_count', 0) >= 2)
                ]
                
                logger.info(f"Extracted {len(filtered_comments)} quality comments")
                return filtered_comments
                
        except Exception as e:
            logger.warning(f"Could not extract comments: {e}")
            return []

    def process_to_documents(self, comments):
        """Process comments to documents"""
        try:
            logger.info(f"Processing {len(comments)} comments to documents")
            documents = []
            
            for i, comment in enumerate(comments):
                content = f"[COMMENT]: {comment['text']}"
                metadata = create_chunk_metadata(
                    self.video_id,
                    "comment",
                    like_count=comment['like_count'],
                    author=comment['author'],
                    comment_index=i
                )
                
                final_content = create_prefix_content(self.video_id, content)
                documents.append(Document(page_content=final_content, metadata=metadata))
            
            return documents
        except Exception as e:
            logger.error(f"Error processing comments to documents: {e}")
            raise Exception(f"Error processing comments to documents: {e}")

    def process(self):
        """Main processing method"""
        try:
            # logger.info("Starting frame processing")
            # if self.check_existing_data("comment"):
            #     logger.info("Data already exists for the frame of videoid:{self.video_id}. Skipping processing.")
            #     return False
            comments = self.extract_data()
            print('\n\n\n\n\n\n')
            print(comments)
            if not comments:
                return False
                logger.warning("No comments extracted. Skipping processing.")
            documents = self.process_to_documents(comments)
            count = self.store_documents(documents)

            logger.info(f"Processed {count} comment documents")
            return True if count > 0 else False
        except Exception as e:
            logger.error(f"Comment processing failed: {e}")
            raise Exception(f"Comment processing failed: {e}")


