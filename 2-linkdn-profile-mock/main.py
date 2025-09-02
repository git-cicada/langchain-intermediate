import os
import requests
import json
from langchain.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser

"""This script scrapes a LinkedIn profile and generates a summary of the person based on the scraped information.
For testing purpose we are using mock file.
Make sure Ollama p and running for model to work."""

def scrape_linkedin_profile(linkedin_profile_url: str, mock: bool = False):
    """scrape information from LinkedIn profiles,
    Manually scrape the information from the LinkedIn profile"""

    if mock:
        with open("mock_profile.json", "r") as f:
            response = json.load(f)
        # For testing purposes, we can use a local mock file
    else:
        # We can using any licensed 3rd party scrapping tool 
        api_endpoint = "https://api.scrapin.io/enrichment/profile"
        params = {
            "apikey": os.environ["SCRAPIN_API_KEY"],
            "linkedInUrl": linkedin_profile_url,
        }
        response = requests.get(
            api_endpoint,
            params=params,
            timeout=10,
        )
    # print(responsec)c
    if not isinstance(response, dict):
        data = response.json().get("person")
    else:
        data = response.get("person", {})
        
    data = {
        k: v
        for k, v in data.items()
        if v not in ([], "", "", None) and k not in ["certifications"]
    }

    return data




def main(information: str):
    summary_template = """
    Based on the information provided here {information}, you have to tell two things
    1- Who is the person the information about
    2- Two interesting facts about the person."""
    sumamry_propmt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template,
    )

    llm = ChatOllama(model="llama3.2")
    chain = sumamry_propmt_template | llm 
    chain = sumamry_propmt_template | llm | StrOutputParser()
    response = chain.invoke(input={"information":information})
    print(response)

if __name__ == "__main__":
    information = scrape_linkedin_profile(linkedin_profile_url="https://www.linkedin.com/in/eden-marco/", mock=True)
    main(information=information)
