import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import os
import requests
import json
from langchain.prompts import PromptTemplate
from langchain_ollama import ChatOllama
# from agents.tweeter_agent import username_lookup
# from agents.linkdn_agent import profile_url_lookup
from .agents.tweeter_agent import username_lookup  
from .agents.linkdn_agent import profile_url_lookup
from output_parser import Summary
from langchain_core.output_parsers import PydanticOutputParser
from dotenv import load_dotenv
import tweepy


load_dotenv()


twitter_client = tweepy.Client(
    # bearer_token=os.environ["TWITTER_BEARER_TOKEN"],
    # consumer_key=os.environ["TWITTER_API_KEY"],
    # consumer_secret=os.environ["TWITTER_API_KEY_SECRET"],
    # access_token=os.environ["TWITTER_ACCESS_TOKEN"],
    # access_token_secret=os.environ["TWITTER_ACCESS_TOKEN_SECRET"],
)


def scrape_user_tweets(username, num_tweets=5):
    """
    Scrapes a Twitter user's original tweets (i.e., not retweets or replies) and returns them as a list of dictionaries.
    Each dictionary has three fields: "time_posted" (relative to now), "text", and "url".
    """
    user_id = twitter_client.get_user(username=username).data.id
    tweets = twitter_client.get_users_tweets(
        id=user_id, max_results=num_tweets, exclude=["retweets", "replies"]
    )

    tweet_list = []
    for tweet in tweets.data:
        tweet_dict = {}
        tweet_dict["text"] = tweet["text"]
        tweet_dict["url"] = f"https://twitter.com/{username}/status/{tweet.id}"
        tweet_list.append(tweet_dict)

    return tweet_list


def scrape_user_tweets_mock(username="EdenEmarco177", num_tweets=5):
    """
    Scrapes pre made Edens's Github Gist file of tweets and returns them as a list of dictionaries.
    Each dictionary has three fields: "time_posted" (relative to now), "text", and "url".
    https://twitter.com/EdenEmarco177
    """
    # EDEN_TWITTER_GIST = "https://gist.githubusercontent.com/emarco177/827323bb599553d0f0e662da07b9ff68/raw/57bf38cf8acce0c87e060f9bb51f6ab72098fbd6/eden-marco-twitter.json"
    # tweets = requests.get(EDEN_TWITTER_GIST, timeout=5).json()
    # mock_file_path = os.path.join(os.getcwd(), "../mock-datas/mock_profile_tweeter.json")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    mock_file_path = os.path.join(script_dir, "mock-datas", "mock_profile_tweeter.json")
    with open(mock_file_path, "r") as f:
        tweets = json.load(f)
    tweet_list = []
    for tweet in tweets:

        tweet_dict = {}
        tweet_dict["text"] = tweet["text"]
        tweet_dict["url"] = f"https://twitter.com/{username}/status/{tweet['id']}"
        tweet_list.append(tweet_dict)

    return tweet_list



def scrape_linkedin_profile(linkedin_profile_url: str, mock: bool = False):
    """scrape information from LinkedIn profiles,
    Manually scrape the information from the LinkedIn profile"""

    if mock:
        # mock_file_path = os.path.join(os.getcwd(), "../mock-datas/mock_profile_linkdn.json")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        mock_file_path = os.path.join(script_dir, "mock-datas", "mock_profile_linkdn.json")

        with open(mock_file_path, "r") as f:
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




def get_person_info(name: str)-> tuple[Summary, str]: 

    profile_url = profile_url_lookup(name)
    print(f"Linkedin Profile URL for {name}: {profile_url}")

    # Search Twitter Username (uses tavely search)
    username = username_lookup(name)
    print(f"Twitter Username for {name}: {username}")

    # Scrape LinkedIn Profile
    information = scrape_linkedin_profile(linkedin_profile_url=profile_url, mock=True)
    # Scrape Twitter Profile
    tweeter_data = scrape_user_tweets_mock(username=username)
    
    summary_parser = PydanticOutputParser(pydantic_object=Summary)

    summary_template = """
    Based on the LinkedIn information provided here: {information} 
    and Twitter post data here: {tweeter_data}, you need to analyze and extract information.

    Please provide your response in the exact JSON format specified below:

    {format_instructions}

    Tasks to complete:
    1. Who is the person the information is about
    2. A brief summary of the person's professional background  
    3. Two interesting facts about the person

    Important: Respond ONLY with valid JSON. Do not include any introductory text or explanations.
    """

    sumamry_propmt_template = PromptTemplate(
        input_variables=["information", "tweeter_data"],
        template=summary_template,
        partial_variables={
            "format_instructions": summary_parser.get_format_instructions()
        },
    )

    #NOTE: partial_variables :-> Prepolulated format_instructions variables with a statuc value. So even propmt 
    #r=template invoked 1000 times the format_instructions will not change.
    
    llm = ChatOllama(model="llama3.2")
    # chain = sumamry_propmt_template | llm 
    # chain = sumamry_propmt_template | llm | StrOutputParser()
    chain = sumamry_propmt_template | llm | summary_parser
    
    try:
        response = chain.invoke(input={"information": information, "tweeter_data": tweeter_data})
        print("Parsed Response:")
        print(f"Person: {response.person_name}")
        print(f"Summary: {response.summary}")
        print(f"Facts: {response.facts}")
        return response, information.get("profile_pic_url")
    except Exception as e:
        print(f"Error occurred: {e}")
        print("The model might not be returning valid JSON format.")
        return None



if __name__ == "__main__":
    get_person_info(name="Eden Emarco")


