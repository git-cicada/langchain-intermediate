from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool
from langchain_ollama import ChatOllama
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub
from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
load_dotenv()



def get_profile_url_tavily(name: str):
    """Searches for Linkedin or twitter Profile Page."""
    search = TavilySearchResults()
    res = search.run(f"{name}")
    return res

def lookup(name: str) -> str:
    llm = ChatOllama(model="llama3.2")
    template = """given the full name {name_of_person} I want you to get it me the tweeter (now known as 'X') username.
                          Your answer should contain only a username."""

    prompt_template = PromptTemplate(
        template=template, input_variables=["name_of_person"]
    )
    tools_for_agent = [
        Tool(
            name="Crawl tavily 4 Tweeter user name",
            func=get_profile_url_tavily,
            description="useful for when you need the Tweeter username of a person",
        )
    ]

    react_prompt = hub.pull("hwchase17/react") # Pulls the react prompt from LangChain Hub
    agent = create_react_agent(llm=llm, tools=tools_for_agent, prompt=react_prompt) # Defining the Agent
    agent_executor = AgentExecutor(agent=agent, tools=tools_for_agent, verbose=True, handle_parsing_errors=True)
    result = agent_executor.invoke(input={"input": prompt_template.format_prompt(name_of_person=name)})
    tweet_user_name = result["output"]
    return tweet_user_name


if __name__ == "__main__":
    name = "Chinmay Nayak, with When in doubt be kind"
    username = lookup(name)
    print(f"Tweeter User Name for {name}: {username}")
    # Example output: Linkedin Profile URL for Elon Musk: https://www.linkedin.com/in/elon-musk/
    # This can be integrated with the Linkdin profile agent to get the information from the profile and then generate a summary of the person.