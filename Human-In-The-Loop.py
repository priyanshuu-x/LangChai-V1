from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver   
from langgraph.types import Command                      
from langchain_core.tools import tool

llm = ChatOllama(model="llama3.1", temperature=0)

@tool
def delete_file(filename: str) -> str:
    """Delete a file by name (mock - doesn't actually delete anything, for demo purposes)."""
    return f"File '{filename}' has been deleted."

hitl = HumanInTheLoopMiddleware(
    interrupt_on={"delete_file": True}
)

checkpointer = InMemorySaver()

agent = create_agent(
    model=llm,
    tools=[delete_file],
    middleware=[hitl],
    checkpointer=checkpointer
)

config = {"configurable": {"thread_id": "demo-1"}}

def run():
    print("Agent with Human-in-the-Loop Middleware (type 'exit' to quit)\n")
    print("Try: 'Delete the file old_report.txt'\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        result = agent.invoke({"messages": [{"role": "user", "content": user_input}]}, config)

        if "__interrupt__" in result:
            interrupt_data = result["__interrupt__"][0].value
            print("\n--- Approval needed ---")
            print(interrupt_data)  # shows the pending tool call(s) the agent wants to run

            decision = input("Approve this action? (yes/no): ").strip().lower()

            if decision == "yes":
                resume_value = {"decisions": [{"type": "approve"}]}
            else:
                resume_value = {"decisions": [{"type": "reject", "message": "Not approved by user."}]}

            result = agent.invoke(Command(resume=resume_value), config)

        final_message = result["messages"][-1]
        print(f"Bot: {final_message.content}\n")

run()