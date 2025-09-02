from langchain_core.callbacks import BaseCallbackHandler
from langchain.schema import LLMResult
from typing import Any, Union

class AgentCallbackHandler(BaseCallbackHandler):
    def on_llm_start(self, serialized: dict[str,Any], prompts: list[str], **kwargs: Any) -> Any :
        print(f"**** Prompt to LLM was:***\n{prompts[0]}")
        print("*****")

    def on_llm_end(self, response: LLMResult, **kwargs: Any)-> Any:
        print(f"**** LLM Response:***\n{response.generations[0][0].text}")
        print("*****")