from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool
from langchain_ollama import ChatOllama
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub
from dotenv import load_dotenv
# from ai_tools.tools import get_profile_url_tavily
from langchain_community.tools.tavily_search import TavilySearchResults
load_dotenv()



def get_profile_url_tavily(name: str):
    """Searches for Linkedin or twitter Profile Page."""
    search = TavilySearchResults()
    res = search.run(f"{name}")
    return res

def lookup(name: str) -> str:
    llm = ChatOllama(model="llama3.2")
    template = """given the full name {name_of_person} I want you to get it me a link to their Linkedin profile page.
                          Your answer should contain only a URL"""

    prompt_template = PromptTemplate(
        template=template, input_variables=["name_of_person"]
    )
    tools_for_agent = [
        Tool(
            name="Crawl Google 4 linkedin profile page",
            func=get_profile_url_tavily,
            description="useful for when you need get the Linkedin Page URL",
        )
    ]

    react_prompt = hub.pull("hwchase17/react") # Pulls the react prompt from LangChain Hub
    agent = create_react_agent(llm=llm, tools=tools_for_agent, prompt=react_prompt) # Defining the Agent
    agent_executor = AgentExecutor(agent=agent, tools=tools_for_agent, verbose=True, handle_parsing_errors=True)
    result = agent_executor.invoke(input={"input": prompt_template.format_prompt(name_of_person=name)})
    linked_profile_url = result["output"]
    return linked_profile_url


if __name__ == "__main__":
    name = "Chinmay Nayak Cognizant Senior Software Engineer Seasoned Python Developer KIIT University 2012 Batch Linkdn"
    profile_url = lookup(name)
    print(f"Linkedin Profile URL for {name}: {profile_url}")
    # Example output: Linkedin Profile URL for Elon Musk: https://www.linkedin.com/in/elon-musk/
    # This can be integrated with the Linkdin profile agent to get the information from the profile and then generate a summary of the person.