# app/processors/transcript_processor.py
import sys
import os
import logging
import uuid
import chromadb
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from app.storage import global_docstore # IMPORT THE SAME STORE
from .base_processor import BaseProcessor
from langchain_chroma import Chroma
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.stores import InMemoryStore
from langsmith import traceable

from app.MetadataService import create_chunk_metadata, create_prefix_content


logger = logging.getLogger(__name__)


class TranscriptProcessor(BaseProcessor):
    def __init__(self, video_id: str):
        super().__init__(video_id)
        logger.info("TranscriptProcessor initialized")
        self.docstore = global_docstore  # Store parent documents


    @traceable(name="extract_transcript_data")
    def extract_data(self):
        """Extract transcript from YouTube video"""
        try:
            logger.info(f"Fetching transcript for video {self.video_id}")
            yt_obj = YouTubeTranscriptApi()
            transcript = yt_obj.fetch(self.video_id)
            raw_data = transcript.to_raw_data()
            logger.info(f"Successfully extracted {len(raw_data)} transcript segments")
            return raw_data

        except Exception as e:
            logger.error(f"Error extracting transcript: {e}")
            raise Exception(f"Error extracting transcript: {e}")

    @traceable(name="create_parent_child_chunks")
    def process_transcript_to_parent_child(self, raw_data, parent_chunk_seconds=30):
        """Create parent-child document structure based on time-based chunking with sentence boundaries."""
        parents = []
        children = []

        # Group transcript entries by time intervals
        current_parent_segments = []
        parent_start_time = 0
        
        for entry in raw_data:
            text = entry['text'].strip()
            if not text:
                continue
                
            # Start new parent if this is the first segment
            if not current_parent_segments:
                parent_start_time = entry['start']
            
            current_parent_segments.append(entry)
            
            # Check if we should create a parent chunk (after 30 seconds, find sentence end)
            if entry['start'] - parent_start_time >= parent_chunk_seconds:
                # Look for sentence ending in current segments (search backwards)
                sentence_end_found = False
                for i in range(len(current_parent_segments)-1, -1, -1):
                    if current_parent_segments[i]['text'].strip().endswith(('.', '?', '!')):
                        # Found sentence end, split here
                        parent_segments = current_parent_segments[:i+1]
                        remaining_segments = current_parent_segments[i+1:]
                        sentence_end_found = True
                        break
                
                # If no sentence end found, use all current segments
                if not sentence_end_found:
                    parent_segments = current_parent_segments
                    remaining_segments = []
                
                # Create unique parent ID for this chunk
                parent_id = str(uuid.uuid4())
                
                # Create parent document
                parent_text = " ".join([seg['text'] for seg in parent_segments])
                parent_end_time = parent_segments[-1]['start'] + parent_segments[-1].get('duration', 0)
                
                parent_metadata = create_chunk_metadata(
                    self.video_id, "transcript_parent", 
                    timestamp=parent_start_time,
                    parent_id=parent_id,
                    duration=parent_end_time - parent_start_time
                )
                parent_content = create_prefix_content(self.video_id, parent_text)
                parents.append(Document(page_content=parent_content, metadata=parent_metadata))
                
                # Create children from segments in this parent
                for segment in parent_segments:
                    child_metadata = create_chunk_metadata(
                        self.video_id, "transcript_child",
                        timestamp=segment['start'],
                        parent_id=parent_id,
                        duration=segment.get('duration', 0)
                    )
                    child_content = create_prefix_content(self.video_id, segment['text'])
                    children.append(Document(page_content=child_content, metadata=child_metadata))
                
                # Reset for next parent with remaining segments
                current_parent_segments = remaining_segments
        
        # Handle remaining segments
        if current_parent_segments:
            parent_id = str(uuid.uuid4())  # New unique ID for final parent
            parent_text = " ".join([seg['text'] for seg in current_parent_segments])
            parent_end_time = current_parent_segments[-1]['start'] + current_parent_segments[-1].get('duration', 0)
            
            parent_metadata = create_chunk_metadata(
                self.video_id, "transcript_parent", 
                timestamp=parent_start_time,
                parent_id=parent_id,
                duration=parent_end_time - parent_start_time
            )
            parent_content = create_prefix_content(self.video_id, parent_text)
            parents.append(Document(page_content=parent_content, metadata=parent_metadata))
            
            # Create children from remaining segments
            for segment in current_parent_segments:
                child_metadata = create_chunk_metadata(
                    self.video_id, "transcript_child",
                    timestamp=segment['start'],
                    parent_id=parent_id,
                    duration=segment.get('duration', 0)
                )
                child_content = create_prefix_content(self.video_id, segment['text'])
                children.append(Document(page_content=child_content, metadata=child_metadata))

        return parents, children

    @traceable(name="store_parent_child_documents")
    def store_parent_child_documents(self, parents, children):
        try:
            client = chromadb.PersistentClient(path="./chroma_db")
            
            # 1. Store parents WITHOUT embeddings (just metadata storage)
            parent_collection = client.get_or_create_collection(
                name="youtube_parents_noembeds",
                metadata={"hnsw:space": "cosine"}
            )
            
            # Store parents as raw documents with IDs
            parent_ids = [p.metadata['parent_id'] for p in parents]
            parent_documents = [p.page_content for p in parents]
            parent_metadatas = [p.metadata for p in parents]
            
            parent_collection.add(
                ids=parent_ids,
                documents=parent_documents,
                metadatas=parent_metadatas
            )
            
            # 2. Store children WITH embeddings (for search)
            vector_store = Chroma(
                client=client,
                collection_name="youtube_chatbot",
                embedding_function=self.embedder,
            )
            vector_store.add_documents(children)
            
            return len(parents), len(children)
        except Exception as e:
            logger.error(f"Storage failed: {e}")
            raise

    def process_to_documents(self, raw_data):
        """Process transcript using parent-child structure"""
        try:
            parents, children = self.process_transcript_to_parent_child(raw_data)
            print('\n\n\n\n')
            print('parent')
            print(parents)
            print('\n\n\n\n')
            print(children)
            parent_count, child_count = self.store_parent_child_documents(parents, children)
            
            logger.info(f"Created {parent_count} parents and {child_count} children")
            return children
            
        except Exception as e:
            raise Exception(f"Error processing transcript to documents: {e}")


    def process(self):
        """Main processing method"""
        try:
            # Check for existing child documents
            if self.check_existing_data("transcript_child"):
                logger.info("Transcript data already exists. Skipping processing.")
                return 0
                
            raw_data = self.extract_data()
            documents = self.process_to_documents(raw_data)
            
            logger.info(f"Successfully processed {len(documents)} transcript documents")
            return len(documents)
            
        except Exception as e:
            raise Exception(f"Transcript processing failed: {e}")