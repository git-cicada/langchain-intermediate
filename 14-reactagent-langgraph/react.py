"""
Hold the Reasoning Engine
"""
from dotenv import load_dotenv
import os
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
load_dotenv()

@tool
def triple(num: float) -> float:
    """Triple a number."""
    return num * 3

tools = [triple, TavilySearch(max_results=1)]

# Instaed of using ReactPrompt we will use the Function/Tool calling (modern way) where the heavy lifting is done by the LLM
# We dont have to do parsing.That is less code for us.

llm = ChatOpenAI(model="gpt-4-turbo", 
                 temperature=0, 
                 openai_api_key=os.getenv("OPENAI_API_KEY")).bind_tools(tools)



