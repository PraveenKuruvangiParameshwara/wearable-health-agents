from pydantic import BaseModel


class ReadinessResponse(BaseModel):
    user_id: str
    readiness_score: float
    components: dict


class ForecastRequest(BaseModel):
    user_id: str
    metric: str
    horizon: int = 7


class ForecastResponse(BaseModel):
    user_id: str
    metric: str
    best_method: str
    forecast: list[float]
    metrics: dict


class ChatRequest(BaseModel):
    user_id: str
    message: str


class ChatResponse(BaseModel):
    agent: str
    result: dict


class RAGQueryRequest(BaseModel):
    user_id: str
    query: str
    top_k: int = 3


class RAGQueryResponse(BaseModel):
    answer: str
    retrieved: list[dict]
    backend: str
