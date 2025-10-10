from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.types import interrupt, StreamEvent

# --- Load environment variables ---
load_dotenv()
llm = ChatOpenAI(model="gpt-4o")

# --- Step 1: Define the state schema ---
class StateSchema(TypedDict):
    context: str
    approved_context: str
    summary: str

# --- Step 2: Build the graph ---
graph = StateGraph(StateSchema)

def retriever(state):
    return {"context": "LangChain is a framework for building LLM-powered apps."}

def human_review(state):
    print("\n🤖 Agent output (from retriever):")
    print(state["context"])
    # Pause graph for human input
    return interrupt(
        {"type": "human_review", "context": state["context"]}
    )

def summarizer(state):
    ctx = state.get("approved_context") or state.get("context", "")
    return {"summary": f"Summary: {ctx[:50]}..."}

graph.add_node("retriever", retriever)
graph.add_node("human_review", human_review)
graph.add_node("summarizer", summarizer)

graph.set_entry_point("retriever")
graph.add_edge("retriever", "human_review")
graph.add_edge("human_review", "summarizer")
graph.add_edge("summarizer", END)

app = graph.compile()

# --- Step 3: Run the graph stream ---
stream = app.stream({})

final_state = {}

for event in stream:
    print(".....", event)

    # Check if this is an interrupt event
    if isinstance(event, StreamEvent) and event.name == "__interrupt__":
        print("\n⚠️ Human review required!")
        context = event.value["context"]
        print("Context:", context)

        user_input = input("👤 Approve (y/n)? Or type correction: ").strip()
        approved_context = context if user_input.lower() == "y" else user_input

        # Send approved or corrected context back into the stream
        stream.send({"approved_context": approved_context})

    # Capture state updates
    if isinstance(event, dict):
        final_state.update(event)

# --- Step 4: Display final result ---
print("\n✅ Final State:")
print(final_state)