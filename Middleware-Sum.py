from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.tools import tool
 
llm = ChatOllama(model="llama3.2:latest", temperature=0.3)

@tool
def get_order_status(order_id: str) -> str:
    """Look up the status of an order by ID."""
    return f"Order {order_id} is currently 'shipped' expected in 3 days."

summarization = SummarizationMiddleware(
    model=llm,
    tokens=500,
    messages=4
) 

agent = create_agent(
    model=llm,
    tools=[get_order_status],
    middleware=[summarization]
)

def chat():
    print("Agent with Summarization Middleware")
    messagges = []

    while True:
        user_input = input("You : ")
        if user_input.lower() == "exit":
            break

        messagges.append({"role": "user", "content": user_input})

        result = agent.invoke({"messages": messagges})

        final_message = result["messages"][-1]
        print(f"Bot : {final_message.content}\n")
        messagges = result["messages"]

chat()