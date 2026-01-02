# app/metadata_service.py
import yt_dlp
from typing import Dict, Optional
from logger.logger import get_logger

logger = get_logger(__name__)

class VideoMetadataService:
    _cache: Dict[str, Dict] = {}
    
    @classmethod
    def get_metadata(cls, video_id: str) -> Dict:
        """Get video metadata, using cache if available"""
        try:
            if not video_id or not video_id.strip():
                logger.error("Invalid video_id provided")
                raise ValueError("Video ID cannot be empty")
            
            if video_id in cls._cache:
                logger.info(f"Using cached metadata for video {video_id}")
                return cls._cache[video_id]
            
            logger.info(f"Fetching metadata for video {video_id}")
            metadata = cls._fetch_metadata(video_id)
            cls._cache[video_id] = metadata
            logger.info(f"Successfully cached metadata for video {video_id}")
            return metadata
        except Exception as e:
            logger.error(f"Error getting metadata for video {video_id}: {e}")
            raise
    
    @classmethod
    def _fetch_metadata(cls, video_id: str) -> Dict:
        """Fetch metadata from YouTube"""
        try:
            url = f"https://www.youtube.com/watch?v={video_id}"
            logger.info(f"Extracting metadata from URL: {url}")
            
            ydl_opts = {
                'quiet': True,
                'no_warnings': True,
            }
            
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                
                if not info:
                    logger.error(f"No video information found for {video_id}")
                    raise ValueError(f"Could not extract video information for {video_id}")
                
                metadata = {
                    'title': info.get('title', ''),
                    'description': info.get('description', ''),
                    'channel': info.get('uploader', ''),
                    'duration': info.get('duration', 0),
                    'view_count': info.get('view_count', 0),
                    'upload_date': info.get('upload_date', ''),
                    'tags': info.get('tags', []),
                    'categories': info.get('categories', []),
                    'thumbnail': info.get('thumbnail', ''),
                    'like_count': info.get('like_count', 0)
                }
                
                logger.info(f"Successfully extracted metadata for video: {metadata.get('title', 'Unknown')}")
                return metadata
                
        except Exception as e:
            logger.error(f"Failed to fetch metadata for video {video_id}: {e}")
            raise

def create_chunk_metadata(video_id: str, chunk_type: str, **kwargs) -> Dict:
    """Create standardized metadata for chunks"""
    try:
        logger.info(f"Creating chunk metadata for video {video_id}, type: {chunk_type}")
        base_metadata = VideoMetadataService.get_metadata(video_id)
        
        metadata = {
            'video_id': video_id,
            'type': chunk_type,
            'title': base_metadata['title'],
            'channel': base_metadata['channel'],
            'duration': base_metadata['duration'],
            'tags': ', '.join(base_metadata['tags'][:5]) if base_metadata['tags'] else '',
            **kwargs
        }
        
        logger.info(f"Successfully created chunk metadata for {chunk_type}")
        return metadata
        
    except Exception as e:
        logger.error(f"Error creating chunk metadata for video {video_id}: {e}")
        raise

def create_prefix_content(video_id: str, content: str) -> str:
    """Create prefixed content with video metadata"""
    try:
        logger.info(f"Creating prefixed content for video {video_id}")
        
        if not content or not content.strip():
            logger.warning(f"Empty content provided for video {video_id}")
            return ""
        
        base_metadata = VideoMetadataService.get_metadata(video_id)
        
        final_content = ""
        final_content += f"[VIDEO TITLE]: {base_metadata.get('title', 'Unknown')}\n"
        final_content += f"[CHANNEL]: {base_metadata.get('channel', 'Unknown')}\n"
        final_content += f"[DATE]: {base_metadata.get('upload_date', 'Unknown')}\n"
        final_content += f"[TRANSCRIPT/VISUAL]: {content.strip()}\n"
        
        logger.info(f"Successfully created prefixed content for video {video_id}")
        return final_content
        
    except Exception as e:
        logger.error(f"Error creating prefixed content for video {video_id}: {e}")
        raise



