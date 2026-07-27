from langchain_ollama import ChatOllama
from dataclasses import dataclass
from typing import Literal, List
from pydantic import TypeAdapter
 
llm = ChatOllama(model="llama3.2:latest", temperature=0)

@dataclass
class ReviewAnalysis:
    """Analysis of a product review."""
    rating: int              
    sentiment: Literal["positive", "negative", "neutral"]
    key_points: List[str]    

review_schema = TypeAdapter(ReviewAnalysis).json_schema()
 
structured_llm = llm.with_structured_output(review_schema)
 
review = "Great product, 5 stars, but pricey. Fast shipping though."
 
result = structured_llm.invoke(f"Analyze this review: {review}")

print(type(result))          
print(result["rating"])
print(result["sentiment"])
print(result["key_points"])


