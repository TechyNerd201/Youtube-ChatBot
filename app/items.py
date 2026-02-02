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
from langsmith import traceable

# Load environment variables first
load_dotenv()

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_PROJECT"] = "tracing-youtube"
print("LangSmith tracing enabled")


from logger.logger import get_logger
from models.models import RetrieverRequest, TranscriptRequest
from app.storage import global_docstore # Ensure this is initialized as InMemoryStore()
from app.processors.comment_processor import CommentProcessor
from app.processors.fram_processor import FrameProcessor
from app.processors.chapter_processor import ChapterProcessor
from app.processors.transcript_processor import TranscriptProcessor
from langchain_groq import ChatGroq

logger = get_logger(__name__)
router = APIRouter()

executor = ThreadPoolExecutor()
background_tasks = {}

# 1. Helper Formatter
@traceable(name="format_documents")
async def formatter(documents):
    formatted = "\n\n".join(doc.page_content for doc in documents)
    return formatted

# 2. Manual Parent-Child Retriever Class 
# (Defined before the getter function)
class ManualParentChildRetriever(BaseRetriever):
    vectorstore: Chroma
    video_id: str
    top_k: int

    @traceable(name="search_child_chunks")
    def _search_child_chunks(self, query: str) -> List[Document]:
        """Search for child transcript chunks - this will show in tracing"""
        child_docs = self.vectorstore.similarity_search(
            query, 
            k=self.top_k,
            filter={"$and": [{"video_id": self.video_id}, {"type": "transcript_child"}]}
        )
        return child_docs
    
    @traceable(name="retrieve_parent_chunks")
    def _retrieve_parent_chunks(self, parent_ids: List[str]) -> List[Document]:
        """Retrieve parent chunks from no-embedding collection - this will show in tracing"""
        if not parent_ids:
            return []
        
        # Query ChromaDB collection without embeddings
        client = chromadb.PersistentClient(path="./chroma_db")
        parent_collection = client.get_collection("youtube_parents_noembeds")
        
        try:
            results = parent_collection.get(
                ids=parent_ids,
                where={"video_id": self.video_id}
            )
            
            # Convert back to Document objects
            parent_docs = []
            for i, doc_id in enumerate(results['ids']):
                parent_docs.append(Document(
                    page_content=results['documents'][i],
                    metadata=results['metadatas'][i]
                ))
            
            return parent_docs
        except Exception as e:
            print(f"Parent retrieval error: {e}")
            return []

    @traceable(name="parent_child_retrieval")
    def _get_relevant_documents(self, query: str) -> List[Document]:
        # Debug: Check what's actually in ChromaDB
        all_docs = self.vectorstore.similarity_search(
            query, k=50  # Get more docs to see what's there
        )
        print(f"Total docs in ChromaDB: {len(all_docs)}")
        if all_docs:
            doc_types = [doc.metadata.get('type', 'NO_TYPE') for doc in all_docs[:5]]
            video_ids = [doc.metadata.get('video_id', 'NO_VIDEO_ID') for doc in all_docs[:5]]
            print(f"Sample doc types: {doc_types}")
            print(f"Sample video IDs: {video_ids}")
            print(f"Target video_id: {self.video_id}")
        
        # A. Search for small "child" transcript chunks (with tracing)
        child_docs = self._search_child_chunks(query)

        # B. Extract unique Parent IDs from child metadata
        parent_ids = list(set(doc.metadata.get("parent_id") for doc in child_docs if "parent_id" in doc.metadata))
        
        # Debug: Check retrieval process
        print(f"Found {len(child_docs)} children for query: {query}")
        print(f"Looking for parent IDs: {parent_ids}")
        # Test if parent collection has any data
        try:
            client = chromadb.PersistentClient(path="./chroma_db")
            parent_collection = client.get_collection("youtube_parents_noembeds")
            test_result = parent_collection.get(limit=1, where={"video_id": self.video_id})
            print(f"Parent collection test result: {'SUCCESS' if test_result['ids'] else 'EMPTY/FAILED'}")
        except Exception as e:
            print(f"Parent collection access error: {e}")

        # C. Fetch full context from Memory Store (with tracing)
        parent_docs = self._retrieve_parent_chunks(parent_ids)
        
        print(f"Retrieved {len(parent_docs)} valid parents out of {len(parent_ids)} requested")
        if parent_docs:
            print(f"Sample parent content: {parent_docs[0].page_content[:100]}")
        else:
            print("NO PARENTS RETRIEVED - checking docstore directly...")
            # Direct debug of parent collection state
            if parent_ids:
                client = chromadb.PersistentClient(path="./chroma_db")
                parent_collection = client.get_collection("youtube_parents_noembeds")
                direct_test = parent_collection.get(ids=[parent_ids[0]])
                print(f"Direct parent collection test: {direct_test['documents'][0][:50] if direct_test['documents'] else 'STILL EMPTY'}")
        
        return parent_docs

# 3. Manual Ensemble Retriever (RRF Algorithm)
class ManualEnsembleRetriever(BaseRetriever):
    retrievers: List[BaseRetriever]
    weights: List[float]
    c: int = 60  

    @traceable(name="ensemble_retrieval_rrf")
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
@traceable(name="create_unified_retriever")
async def get_unified_retriever(video_id: str, top_k: int):
    embeddings = GoogleGenerativeAIEmbeddings(model="text-embedding-004")
    client = chromadb.PersistentClient(path="./chroma_db")
    
    # Child collection (existing)
    vector_store = Chroma(
        client=client,
        collection_name="youtube_chatbot",
        embedding_function=embeddings
    )

    # Stream A: Transcripts (Parent-Child)
    transcript_retriever = ManualParentChildRetriever(
        vectorstore=vector_store,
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
@traceable(name="ingestion_pipeline")
async def ingestion(request: TranscriptRequest):
    try:
        logger.info(f"Processing transcript for URL: {request.url}")
        
        # Validate URL
        url = request.url.strip()
        if not url.startswith("https://www.youtube.com/watch?v="):
            raise ValueError("Invalid YouTube URL")
        
        video_id = url.split("v=")[1].split("&")[0]
        
        # Process components sequentially to avoid ChromaDB conflicts
        transcript_result = await run_processor_async(TranscriptProcessor, video_id)
        comment_result = await run_processor_async(CommentProcessor, video_id)
        chapter_result = await run_processor_async(ChapterProcessor, video_id)
        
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
@traceable(name="retrieval_pipeline")
async def retriever_endpoint(request: RetrieverRequest):
    unified_retriever = await get_unified_retriever(request.video_id, request.top_k)
    print(unified_retriever)
    # llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.0)
    llm = ChatGroq(model ='llama-3.1-8b-instant')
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
    