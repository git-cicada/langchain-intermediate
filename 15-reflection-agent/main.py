"""
Building a simple reflection agent using LangGraph
"""

from typing import List, Sequence

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph,MessagesState
from chains import generate_chain, reflect_chain


REFLECT = "reflect"
GENERATE = "generate"


# def generation_node(state: Sequence[BaseMessage]):
#     return generate_chain.invoke({"messages": state})


# def reflection_node(messages: Sequence[BaseMessage]) -> List[BaseMessage]:
#     res = reflect_chain.invoke({"messages": messages})
#     return [HumanMessage(content=res.content)] #wrapping AI respose in HumanMessage to feed back to generation node


# def generation_node(state: MessagesState):
#     return generate_chain.invoke({"messages": state["messages"]})


# def reflection_node(state: MessagesState) -> List[BaseMessage]:
#     res = reflect_chain.invoke({"messages": state["messages"]})
#     return [HumanMessage(content=res.content)] #wrapping AI respose in HumanMessage to feed back to generation node

def generation_node(state: MessagesState) -> MessagesState:
    res = generate_chain.invoke({"messages": state["messages"]})
    return {"messages": [res]}

def reflection_node(state: MessagesState) -> MessagesState:
    res = reflect_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=res.content)]}


builder = StateGraph(MessagesState)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(GENERATE)


def should_continue(state: List[BaseMessage]):
    if len(state) > 6:
        return END
    return REFLECT


builder.add_conditional_edges(GENERATE, should_continue,  {END:END, REFLECT:REFLECT} )
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
# print(graph.get_graph().draw_mermaid())
# graph.get_graph().print_ascii()
graph.get_graph().draw_mermaid_png(output_file_path="reflection_agent_graph.png")

if __name__ == "__main__":
    print("Hello LangGraph")
    inputs = {"messages": [HumanMessage(content="""Make this tweet better:
        @LangChainAI — newly Tool Calling feature is seriously underrated.

        After a long wait, it's here — making the implementation of agents across different models with function calling super easy.

        Made a video covering their newest blog post
    """)]}

# langgraph.errors.GraphRecursionError: Recursion limit of 25 reached without hitting a stop condition. You can increase the limit by setting the `recursion_limit` config key.
# For troubleshooting, visit: https://python.langchain.com/docs/troubleshooting/errors/GRAPH_RECURSION_LIMIT
    response = graph.invoke(inputs,{"recursion_limit": 100})
