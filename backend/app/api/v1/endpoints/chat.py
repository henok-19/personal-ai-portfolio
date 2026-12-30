
from fastapi import APIRouter

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.ollama_service import ollama_service


router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:

    answer = await ollama_service.chat(request.message)

    return ChatResponse(
        answer=answer,
        model=ollama_service.model
    )
