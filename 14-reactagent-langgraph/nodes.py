from dotenv import load_dotenv
from langgraph.graph import MessagesState
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import ToolNode
from react import llm, tools
load_dotenv()

"""
MessagesState : keeps track of Human and AI messagses
ToolNode : Execute the Tool based on the last AI and Human messages
"""

SYSTEM_MESSAGE = """You are a very helpful assistant that can use tools to answer questions."""

# def run_agent_reasining(state: MessagesState) -> MessagesState:
#     """Run the Agent Reasoning node
#     """
#     # *state["messages"] : Sends back human message to LLM to decide for tool use
#     response = llm.invoke([{
#         "role": "system", "content": SYSYTEM_MESSAGE
#     }], *state["messages"])

#     return {"messages": [response]}


def run_agent_reasining(state: MessagesState) -> MessagesState:
    """Run the Agent Reasoning node"""
    
    # Combine system + conversation history
    messages = [SystemMessage(content=SYSTEM_MESSAGE)] + state["messages"]

    # Pass to LLM
    response = llm.invoke(messages)

    return {"messages": [response]}

tool_node = ToolNode(tools) # All heavy lifting is done here








