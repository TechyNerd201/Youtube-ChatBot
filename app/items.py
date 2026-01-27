import os, asyncio
from typing import Union, List, Dict
from concurrent.futures import ThreadPoolExecutor
from fastapi import APIRouter, BackgroundTasks
from fastapi.responses import JSONResponse
import chromadb
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.prompts import PromptTemplate
from langchain_core.stores import InMemoryStore
from langchain_core.retrievers import BaseRetriever
from langchain_community.document_transformers import LongContextReorder

from logger.logger import get_logger
from models.models import RetrieverRequest, TranscriptRequest
from app.storage import global_docstore # Ensure this is initialized as InMemoryStore()
from app.processors.comment_processor import CommentProcessor
from app.processors.fram_processor import FrameProcessor
from app.processors.chapter_processor import ChapterProcessor
from app.processors.transcript_processor import TranscriptProcessor

logger = get_logger(__name__)
router = APIRouter()

executor = ThreadPoolExecutor()
background_tasks = {}

# 1. Helper Formatter
async def formatter(documents):
    return "\n\n".join(doc.page_content for doc in documents)

# 2. Manual Parent-Child Retriever Class 
# (Defined before the getter function)
class ManualParentChildRetriever(BaseRetriever):
    vectorstore: Chroma
    docstore: InMemoryStore
    video_id: str
    top_k: int

    def _get_relevant_documents(self, query: str) -> List[Document]:
        # A. Search for small "child" transcript chunks
        child_docs = self.vectorstore.similarity_search(
            query, 
            k=self.top_k,
            filter={"$and": [{"video_id": self.video_id}, {"type": "transcript_child"}]}
        )

        # B. Extract unique Parent IDs from child metadata
        parent_ids = list(set(doc.metadata.get("parent_id") for doc in child_docs if "parent_id" in doc.metadata))

        # C. Fetch full context from Memory Store
        parent_docs = self.docstore.mget(parent_ids)
        return [doc for doc in parent_docs if doc is not None]

# 3. Manual Ensemble Retriever (RRF Algorithm)
class ManualEnsembleRetriever(BaseRetriever):
    retrievers: List[BaseRetriever]
    weights: List[float]
    c: int = 60  

    def _get_relevant_documents(self, query: str) -> List[Document]:
        all_results = [r.invoke(query) for r in self.retrievers]
        
        rrf_score: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        for i, docs in enumerate(all_results):
            weight = self.weights[i]
            for rank, doc in enumerate(docs):
                doc_id = doc.page_content 
                doc_map[doc_id] = doc
                
                if doc_id not in rrf_score:
                    rrf_score[doc_id] = 0
                rrf_score[doc_id] += weight * (1.0 / (rank + self.c))

        sorted_docs = sorted(rrf_score.items(), key=lambda x: x[1], reverse=True)
        return [doc_map[doc_id] for doc_id, score in sorted_docs]

# 4. Unified Retriever Getter
async def get_unified_retriever(video_id: str, top_k: int):
    embeddings = GoogleGenerativeAIEmbeddings(model="text-embedding-004")
    client = chromadb.PersistentClient(path="./chroma_db")
    vector_store = Chroma(
        client=client,
        collection_name="youtube_chatbot",
        embedding_function=embeddings
    )

    # Stream A: Transcripts (Parent-Child)
    transcript_retriever = ManualParentChildRetriever(
        vectorstore=vector_store,
        docstore=global_docstore,
        video_id=video_id,
        top_k=top_k
    )

    # Stream B: Others (Frames, Comments, Chapters)
    other_retriever = vector_store.as_retriever(
        search_kwargs={
            "k": top_k // 2,
            "filter": {"$and": [
                {"video_id": {"$eq": video_id}},
                {"type": {"$in": ["frame", "comment", "chapter"]}}
            ]}
        }
    )

    # Combine using the Manual Ensemble
    return ManualEnsembleRetriever(
        retrievers=[transcript_retriever, other_retriever],
        weights=[0.7, 0.3]
    )

# 5. Ingestion Endpoint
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

@router.post('/ingestion')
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

@router.get('/retriever')
async def retriever_endpoint(request: RetrieverRequest):
    unified_retriever = await get_unified_retriever(request.video_id, request.top_k)
    
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.0)

    prompt = PromptTemplate.from_template(
        """You are a professional YouTube analyst. Answer based ONLY on the context.
        If the answer comes from a visual frame, describe it. If it's a comment, mention the community's view.

        Context:
        {context}

        Question: {question}
        Answer:"""
    )

    reorder = LongContextReorder()
    chain = (
        RunnableParallel({
            "context": unified_retriever | RunnableLambda(reorder.transform_documents) | RunnableLambda(formatter),
            "question": RunnablePassthrough()
        })
        | prompt
        | llm
        | StrOutputParser()
    )

    return await chain.ainvoke(request.query)
    