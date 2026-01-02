from pydantic import BaseModel

class TranscriptRequest(BaseModel):
    url: str

class RetrieverRequest(BaseModel):
    query: str
    video_id :str
    top_k :int