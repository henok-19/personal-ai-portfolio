from fastapi import FastAPI
from app.core.config import settings
from app.api.v1.endpoints.chat import router as chat_router
from app.core.exception_handlers import register_exception_handlers


app = FastAPI(
    title=settings.app_name,
    description="Backend API for a RAG-powered portfolio assistant",
    version=settings.app_version
)

register_exception_handlers(app)

app.include_router(
    chat_router,
    prefix="/api/v1",
    tags=["Chat"]
)


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "healthy"}
