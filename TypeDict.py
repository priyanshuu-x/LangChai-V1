from langchain_ollama import ChatOllama
from typing_extensions import TypedDict, Annotated
from typing import Literal, List
 
llm = ChatOllama(model="llama3.2:latest", temperature=0)

class ReviewAnalysis(TypedDict):
    rating: Annotated[int, "Star rating out of 5"]
    sentiment: Annotated[Literal["positive", "negative", "neutral"], "Overall sentiment"]
    key_points: Annotated[List[str], "Short key points, 1-3 words each"]

structured_llm = llm.with_structured_output(ReviewAnalysis)
 
review = "Great product, 5 stars, but pricey. Fast shipping though."
 
result = structured_llm.invoke(f"Analyze this review: {review}")

print(type(result))          
print(result["rating"])      
print(result["sentiment"])
print(result["key_points"])