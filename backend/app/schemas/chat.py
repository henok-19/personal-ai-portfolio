
from pydantic import BaseModel, Field, ConfigDict


class ChatRequest(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    message: str = Field(
        min_length=1,
        max_length=2000,
        description="The user's question"
    )


class ChatResponse(BaseModel):

    answer: str
    model: str
