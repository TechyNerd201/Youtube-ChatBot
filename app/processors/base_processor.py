# app/processors/base_processor.py
from abc import ABC, abstractmethod
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os
import logging

# Create logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BaseProcessor(ABC):
    def __init__(self, video_id: str):
        self.video_id = video_id
        self.embedder = GoogleGenerativeAIEmbeddings(
            model="text-embedding-004", 
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )
    
    @abstractmethod
    def extract_data(self):
        pass
    
    @abstractmethod
    def process_to_documents(self, data):
        pass
    
    def store_documents(self, documents):
        try:
            vector_store = Chroma(
                embedding_function=self.embedder,
                persist_directory="./chroma_db"
            )
            vector_store.add_documents(documents)
            return len(documents)
        except Exception as e:
            logger.error(f"Error storing documents: {e}")
            raise
    
    def check_existing_data(self, content_type):
        """Check if data already exists for this video and content type"""
        try:
            logger.info(f"Checking for existing {content_type} data for video {self.video_id}")
            
            vector_store = Chroma(
                embedding_function=self.embedder,
                persist_directory="./chroma_db"
            )
            
            collection = vector_store._collection
            
            # Debug: Check all documents first
            all_docs = collection.get()
            logger.info(f"Total documents in collection: {len(all_docs['ids'])}")
            
            # Use proper ChromaDB filter syntax with $and and $eq operators
            results = collection.get(
                where={
                    "$and": [
                        {"video_id": {"$eq": self.video_id}},
                        {"type": {"$eq": content_type}}
                    ]
                }
            )
            
            logger.info(f"Found {len(results['ids'])} documents with video_id={self.video_id} and type={content_type}")
            
            return len(results['ids']) > 0
            
        except Exception as e:
            logger.error(f"Error checking existing data: {e}")
            return False
