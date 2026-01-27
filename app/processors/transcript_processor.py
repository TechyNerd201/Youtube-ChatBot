# app/processors/transcript_processor.py
import sys
import os
import logging
import uuid
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from app.storage import global_docstore # IMPORT THE SAME STORE
from .base_processor import BaseProcessor
from langchain_chroma import Chroma
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.stores import InMemoryStore

from app.MetadataService import create_chunk_metadata, create_prefix_content


logger = logging.getLogger(__name__)


class TranscriptProcessor(BaseProcessor):
    def __init__(self, video_id: str):
        super().__init__(video_id)
        logger.info("TranscriptProcessor initialized")
        self.docstore = global_docstore  # Store parent documents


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

    def process_transcript_to_parent_child(self, raw_data, parent_chunk_size_sentences=5):
        """Create parent-child document structure based on semantic chunking (groups of sentences)."""
        parents = []
        children = []

        # 1. Group raw transcript entries into sentences
        sentences = []
        current_sentence = ""
        sentence_start_time = 0
        current_segments = []

        for entry in raw_data:
            text = entry['text'].strip()
            if not text:
                continue

            if not current_segments:
                sentence_start_time = entry['start']
            
            current_sentence += " " + text
            current_segments.append(entry)

            if text.endswith(('.', '?', '!')):
                sentence_end_time = entry['start'] + entry.get('duration', 0)
                sentences.append({
                    "text": current_sentence.strip(),
                    "start": sentence_start_time,
                    "end": sentence_end_time,
                    "segments": current_segments
                })
                current_sentence = ""
                current_segments = []
        
        # Add any remaining text as the last sentence
        if current_segments:
            sentence_end_time = current_segments[-1]['start'] + current_segments[-1].get('duration', 0)
            sentences.append({
                "text": current_sentence.strip(),
                "start": sentence_start_time,
                "end": sentence_end_time,
                "segments": current_segments
            })

        # 2. Group sentences into parent chunks
        sentence_groups = [
            sentences[i:i + parent_chunk_size_sentences] 
            for i in range(0, len(sentences), parent_chunk_size_sentences)
        ]

        for group in sentence_groups:
            if not group:
                continue

            parent_id = str(uuid.uuid4())
            parent_text = " ".join([s['text'] for s in group])
            parent_start = group[0]['start']
            parent_end = group[-1]['end']
            
            parent_metadata = create_chunk_metadata(
                self.video_id, "transcript_parent", 
                timestamp=parent_start,
                parent_id=parent_id,
                duration=parent_end - parent_start
            )
            parent_content = create_prefix_content(self.video_id, parent_text)
            parents.append(Document(page_content=parent_content, metadata=parent_metadata))

            # 3. Create children from the original segments within the parent group
            for sentence in group:
                for segment in sentence['segments']:
                    child_metadata = create_chunk_metadata(
                        self.video_id, "transcript_child",
                        timestamp=segment['start'],
                        parent_id=parent_id,
                        duration=segment.get('duration', 0)
                    )
                    child_content = create_prefix_content(self.video_id, segment['text'])
                    children.append(Document(page_content=child_content, metadata=child_metadata))

        return parents, children

    def store_parent_child_documents(self, parents, children):
        try:
            # 1. Store the full 'Parent' text in RAM
            # metadata must have 'parent_id' matching what is in child chunks
            kv_pairs = [(p.metadata['parent_id'], p) for p in parents]
            self.docstore.mset(kv_pairs)

            # 2. Store 'Child' chunks in ChromaDB
            vector_store = Chroma(
                embedding_function=self.embedder,
                persist_directory="./chroma_db"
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