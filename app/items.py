import os, cv2, yt_dlp, tempfile, base64, asyncio
from typing import Union
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

# YouTube & LangChain Core
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.stores import InMemoryStore
from langchain.storage import LocalFileStore, EncoderBackedStore
from langchain.load import dumps, loads

# LangChain Retrievers & Transformers
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain.retrievers import ParentDocumentRetriever
from langchain_community.document_transformers import LongContextReorder

# Local Imports
from logger.logger import get_logger
from models.models import RetrieverRequest, TranscriptRequest
from app.MetadataService import create_chunk_metadata, create_prefix_content
from app.processors.comment_processor import CommentProcessor
from app.processors.fram_processor import FrameProcessor
from app.processors.transcript_processor import TranscriptProcessor
from app.processors.chapter_processor import ChapterProcessor


# Background task storage
background_tasks = {}
executor = ThreadPoolExecutor(max_workers=4)

logger = get_logger(__name__)
logger.info("Starting the app")
load_dotenv()

router = APIRouter()


class VideoRequest(BaseModel):
    video_id: str
    interval_seconds: int = 30


async def run_processor_async(processor_class, video_id, *args):
    """Run processor in background thread"""
    loop = asyncio.get_event_loop()
    processor = processor_class(video_id, *args)
    return await loop.run_in_executor(executor, processor.process)

async def background_frame_processing(video_id: str):
    """Background frame processing task"""
    try:
        logger.info(f"Starting background frame processing for {video_id}")
        result = await run_processor_async(FrameProcessor, video_id)
        logger.info(f"Background frame processing completed for {video_id}")
        return result
    except Exception as e:
        logger.error(f"Background frame processing failed for {video_id}: {e}")
        return None

@router.post('/ingestion/transcript')
async def ingestion(request: TranscriptRequest):
    try:
        logger.info(f"Processing transcript for URL: {request.url}")
        
        # Validate URL
        url = request.url.strip()
        if not url.startswith("https://www.youtube.com/watch?v="):
            raise ValueError("Invalid YouTube URL")
        
        video_id = url.split("v=")[1].split("&")[0]
        
        # Process fast components first (parallel)
        fast_tasks = [
            run_processor_async(TranscriptProcessor, video_id),
            run_processor_async(CommentProcessor, video_id),
            run_processor_async(ChapterProcessor, video_id)
        ]
        
        # Wait for fast processors to complete
        transcript_result, comment_result, chapter_result = await asyncio.gather(*fast_tasks)
        
        # Start frame processing in background (don't wait)
        frame_task = asyncio.create_task(background_frame_processing(video_id))
        background_tasks[video_id] = frame_task
        
        logger.info("Fast processing completed, frame processing started in background")
        
        return JSONResponse({
            'message': 'Ingestion Pipeline completed successfully',
            'transcript_status': 'processed',
            'documents_count': transcript_result,
            'chapters_count': chapter_result,
            'frame_processing': 'in_progress'
        }, status_code=200)
    
    except Exception as e:
        logger.error(f"Ingestion Pipeline failed: {e}")
        return JSONResponse({'error': str(e)}, status_code=500)

@router.get('/frame-status/{video_id}')
async def check_frame_status(video_id: str):
    """Check if frame processing is complete"""
    if video_id in background_tasks:
        task = background_tasks[video_id]
        if task.done():
            result = await task
            del background_tasks[video_id]  # Clean up
            return {"status": "completed", "result": result}
        else:
            return {"status": "processing"}
    else:
        return {"status": "not_found"}

async def formatter(documents):
    return "\n\n".join(doc.page_content for doc in documents)


# Create a custom parent-child retriever function
async def get_parent_child_retriever(video_id: str, top_k: int = 10):
    
    # Initialize components
    embeddings = GoogleGenerativeAIEmbeddings(model="text-embedding-004", google_api_key=os.getenv("GOOGLE_API_KEY"))
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"), temperature=0.0)
    
    # Vector store for children
    vector_store = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    
    # Document store for parents (you'll need to implement this in TranscriptProcessor)
    docstore = InMemoryStore()
    # Use the same persistent store as the processor
    fs = LocalFileStore("./docstore_cache")
    docstore = EncoderBackedStore(
        store=fs,
        key_encoder_key_func=lambda x: x,
        value_serializer=dumps,
        value_deserializer=loads
    )
    
    # Parent-child retriever
    parent_retriever = ParentDocumentRetriever(
        vectorstore=vector_store,
        docstore=docstore,
        child_splitter=None,  # Already split
        search_kwargs={"k": top_k * 2, "filter": {"video_id": video_id, "type": "transcript_child"}}
    )
    
    # Multi-query for better recall
    mq_retriever = MultiQueryRetriever.from_llm(
        retriever=parent_retriever,
        llm=llm
    )
    
    # Re-ranking with contextual compression
    compressor = LLMChainExtractor.from_llm(llm)
    reranked_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=mq_retriever
    )
    
    return reranked_retriever
    return reranked_retriever, llm

# Update the retriever endpoint
@router.get('/retreiver')
async def retreiver(request: RetrieverRequest):
    logger.info("Fetching the result for the retriever")
    query = request.query.strip()
    video_id = request.video_id
    top_k = request.top_k

    # Get parent-child retriever with re-ranking
    retriever = await get_parent_child_retriever(video_id, top_k)
    retriever, llm = await get_parent_child_retriever(video_id, top_k)
    
    # Enhanced prompt for multi-modal content
    prompt = PromptTemplate.from_template(
        """You are a helpful assistant that answers questions about videos. 
        Use the following pieces of context from the video transcript, comments, chapters, and visual content.
        
        Context:
        {context}
        
        Question: {question}
        
        Provide a comprehensive answer using all available information. If you reference specific timestamps or chapters, mention them.
        
        Helpful Answer:"""
    )
    reorder = LongContextReorder()

    # Create chain with re-ranking
    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(lambda docs: reorder.transform_documents(docs)) | RunnableLambda(formatter),
        "question": RunnablePassthrough()
    })

    # Add document reordering for better context
    chain = (
        parallel_chain 
        | prompt 
        | llm 
        | StrOutputParser()
    )

    result = await chain.ainvoke(query)
    return result


if __name__ == "__main__":
    res =summarize_frames("./frames/7sLfLeXDy1g/frame_30s.jpg")
    print(res)

