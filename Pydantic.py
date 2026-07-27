from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from typing import Literal, List

llm = ChatOllama(model="llama3.2:latest",temperature=0)

class ReviewAnalysis(BaseModel):
    rating: int = Field(description="Star rating out of 5", ge=1, le=5)
    sentiment: Literal['positive','negative','neutral'] = Field(description="Overall sentiment")
    key_points: List[str] = Field(description="Short key points, 1-3 words each")
    
structured_llm = llm.with_structured_output(ReviewAnalysis)

review = "Great product, 5 stars , but pricey. Fast shipping though."

result = structured_llm.invoke(f"Analyze this review: {review}")

print(type(result))
print(result.rating)
print(result.sentiment)
print(result.key_points)
print(result.model_dump_json(indent=2))

