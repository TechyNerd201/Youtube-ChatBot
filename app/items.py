from typing import Union
from fastapi import APIRouter
from pydantic import BaseModel
from youtube_transcript_api import YouTubeTranscriptApi , TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough , RunnableLambda
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from logger.logger import get_logger
from models.models import RetrieverRequest , TranscriptRequest
from fastapi.responses import JSONResponse
from langchain_core.messages import HumanMessage
import cv2
import yt_dlp
import os
from PIL import Image
import tempfile
import base64
from app.MetadataService import create_chunk_metadata ,create_prefix_content


# Curently i am not using final_retirever bez of free tier quota issues 

logger = get_logger(__name__)
logger.info("Starting the app")
load_dotenv()


router = APIRouter()


class VideoRequest(BaseModel):
    video_id: str
    interval_seconds: int = 30


@router.post('/ingestion/transcript')
async def ingestion(request: TranscriptRequest):
    url = request.url
    # fetch the transcript from the video
    try:
        logger.info(f"Fetching the url: {url}")
        # check if it is valid youtube url
        url = url.strip()
        if not url.startswith("https://www.youtube.com/watch?v="):
            logger.error(f"The Given url is not valid: {url}")
            raise ValueError("The Given url is not valid")
        
        logger.info(f"Fetching the transcript for the url: {url}")
        video_id = url.split("v=")[1].split("&")[0]

        yt_obj = YouTubeTranscriptApi()
        fethced_tanscript = yt_obj.fetch(video_id)
        raw_data = fethced_tanscript.to_raw_data()

        logger.info("Chunking the transcript for better embedding")
        # Aggregate transcript segments to preserve context
        initial_docs = []
        current_text = ""
        current_timestamp = 0.0

        for item in raw_data:
            if not current_text:
                current_timestamp = item['start']
            current_text += item['text'] + " "

            if len(current_text) >= 1000:
                metadata = create_chunk_metadata(video_id, "transcript", timestamp = current_timestamp)
                final_content = create_prefix_content(video_id, current_text.strip())
                initial_docs.append(Document(page_content=final_content, metadata=metadata))
                current_text = ""
        
        if current_text:
            metadata = create_chunk_metadata(video_id, "transcript", timestamp = current_timestamp)
            final_content = create_prefix_content(video_id, current_text.strip())
            initial_docs.append(Document(page_content=final_content, metadata=metadata))

        # Spitting the documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=250 , separators=[". ", "! ", "? ", "\n\n", "\n", " ", ""])

        final_chunks = text_splitter.split_documents(initial_docs)
        logger.info(f"Total chunks: {len(final_chunks)}")

        logger.info("Embedding the chunks")
        # embedding the chunks
        embedder = GoogleGenerativeAIEmbeddings(model="text-embedding-004", google_api_key=os.getenv("GOOGLE_API_KEY"))

        logger.info("Storing the Embedding in the vector store")
        vector_store = Chroma.from_documents(final_chunks, embedder, persist_directory="./chroma_db")
        logger.info(" Transcript Embeddings stored successfully")
        collection = vector_store._collection
        all_ids = collection.get()['ids']

        return JSONResponse(content={'message': 'Transcript Embeddings stored successfully', 'ids': all_ids}, status_code=200)
    
    except TranscriptsDisabled:
        logger.warning("Transcripts are disabled for this video.")
        return JSONResponse(content={'error': 'Transcripts are disabled for this video.'}, status_code=400)

    except Exception as e :
        logger.error(f"UNexpected error occured while fetching the transcript: {e}")
        return JSONResponse(content={'error': 'UNexpected error occured while fetching the transcript'}, status_code=500)

async def formatter(documents):
    return "\n\n".join(doc.page_content for doc in documents)






@router.get('/retreiver')
async def retreiver(request : RetrieverRequest):
    logger.info("Fetching the result for the retriever")
    query = request.query.strip()
    video_id = request.video_id
    top_k = request.top_k

    # Initialize llm
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"), temperature=0.0)
    vector_store = Chroma(persist_directory="./chroma_db", embedding_function=GoogleGenerativeAIEmbeddings(model="text-embedding-004", google_api_key=os.getenv("GOOGLE_API_KEY")))
    base_retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": top_k, "filter": {"video_id": video_id}})

    mq_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever, 
    llm=llm
    )

    # 4. Setup Contextual Compression (Cleans up the results from that video)
    compressor = LLMChainExtractor.from_llm(llm)

    # 5. Final Combined Retriever
    final_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, 
        base_retriever=mq_retriever,
        top_k=6
    )

    # generating the prompt
    prompt = PromptTemplate.from_template(
        """You are a helpful assistant that answers questions about videos. 
        Use the following pieces of context to answer the question at the end.
        The context has been extracted from the transcript of the video.
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        {context}
        Question: {question}
        Helpful Answer:"""
    )
    logger.info("Prompt generated successfully")

    parser = StrOutputParser()
    # creating a chain
    parallel_chain = RunnableParallel({
        "context": base_retriever | RunnableLambda(formatter),
        "question": RunnablePassthrough()
    })
    chain = parallel_chain | prompt | llm | parser

    result =await  chain.ainvoke(query)

    return result


if __name__ == "__main__":
    res =summarize_frames("./frames/7sLfLeXDy1g/frame_30s.jpg")
    print(res)

