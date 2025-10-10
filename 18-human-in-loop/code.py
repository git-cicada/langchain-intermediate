from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict

load_dotenv()  # load AWS / OPENAI creds if needed

# If you want to use an LLM, initialize it (optional here)
llm = ChatOpenAI(model="gpt-4o")  # not used in this toy example



class StateSchema(TypedDict):
    context: str = ""
    approved_context: str = ""
    summary: str = ""

graph = StateGraph(StateSchema)

# # Create the graph (no schema for simplicity)
# graph = StateGraph()

# Node: retriever (must accept `state`)
def retriever(state):
    # return a dict of new state fields
    return {"context": "LangChain is a framework for building LLM-powered apps."}

# Node: human review (accepts state and returns approved_context)
def human_review(state):
    print("🤖 Agent output (from retriever):")
    print(state.get("context", "<no context>"))
    user_input = input("👤 Approve (y/n)? Or edit/correct: ").strip()
    if user_input.lower() == "y":
        return {"approved_context": state["context"]}
    else:
        # human provided correction text
        return {"approved_context": user_input}

# Node: summarizer (uses approved_context if present)
def summarizer(state):
    ctx = state.get("approved_context") or state.get("context", "")
    return {"summary": f"Summary: {ctx[:50]}..."}

# Register nodes with names (strings)
graph.add_node("retriever", retriever)
graph.add_node("human_review", human_review)
graph.add_node("summarizer", summarizer)

# Set entry point by node name (string!)
graph.set_entry_point("retriever")

# Wire edges using node names and END sentinel
graph.add_edge("retriever", "human_review")
graph.add_edge("human_review", "summarizer")
graph.add_edge("summarizer", END)

app = graph.compile()
final_state = app.invoke({})   # invoke() replaces run()

print("\n✅ Final state:")
print(final_state)

"""
NOTE: Here we are using terminal input but in production we should not use this
"""