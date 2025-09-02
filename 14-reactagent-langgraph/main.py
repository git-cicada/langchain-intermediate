import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, StateGraph
from nodes import run_agent_reasining, tool_node
load_dotenv()

AGENT_REASON = "agent_reason"
ACT = "act"
LAST = -1 # Last message between Agent and HUman

def should_continue(state: MessagesState) -> str:
    """Decide if we should continue or end the flow
    """
    if not state["messages"][LAST].tool_calls:
        return "end"
    return ACT


flow = StateGraph(MessagesState)
flow.add_node(AGENT_REASON, run_agent_reasining)
flow.set_entry_point(AGENT_REASON)
flow.add_node(ACT, tool_node)
flow.add_conditional_edges(AGENT_REASON, should_continue, {
    "end":"__end__", # reserved finish state
    ACT:ACT})
flow.add_edge(ACT, AGENT_REASON)
# Mark finish (n LangGraph, if you want to stop the flow, you don’t create an end node manually — instead, you use the built-in flow.set_finish_point(...) to mark an existing node as the last step.)
flow.set_finish_point(AGENT_REASON)

app = flow.compile()
app.get_graph().draw_mermaid_png(output_file_path="flow.png")

if __name__ == "__main__":
    res = app.invoke({
        "messages": [HumanMessage(content="What is the triple of the height of the Eiffel Tower in meters?. List it and trtipple it")]
    })
    print(res["messages"][LAST].content)




