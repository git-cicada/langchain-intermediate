from dotenv import load_dotenv
from langchain.agents import tool
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import render_text_description
from langchain_ollama import ChatOllama
from langchain.agents.output_parsers.react_single_input import ReActSingleInputOutputParser
# from langchain.output_parsers import ReActOutputParser
from typing import Union
from langchain.schema import AgentAction, AgentFinish
from callback import AgentCallbackHandler #with call back we can trck Agent events while its running
load_dotenv()

@tool
def get_string_length(text: str) -> int:
    """Returns the length of the input string."""
    text = text.strip("'/n").strip('"')
    return len(text)

# print(get_string_length.name)
# print(get_string_length.description)
# print(get_string_length("Hello, World!"))

# NOTE: As get_string_length() become a tool not regular function we should not use it making regular function call.

# print(get_string_length.invoke(input={"text": "Hello, World!"}))


def find_tool_by_name(tools: list[tool], tool_name: str)-> tool:
    """
    Find a tool by its name in the list of tools.
    
    Args:
        tools (list[tool]): List of tool objects.
        tool_name (str): The name of the tool to find.
        
    Returns:
        tool: The tool object if found, otherwise None.
    """
    for tool in tools:
        if tool.name == tool_name:
            return tool
    raise ValueError(f"Tool with name '{tool_name}' not found in the provided tools list.")


if __name__ == "__main__":
    # This is just to test the tool
    print(get_string_length("Hello, World!"))
    print(get_string_length.invoke(input={"text": "Hello, World!"}))
    print(get_string_length.name)
    print(get_string_length.description)
    print(get_string_length.metadata)

    tools = [get_string_length]

    template = """Answer the following questions as best you can. You have access to the following tools:

    {tools}
    
    Use the following format:
    
    Question: the input question you must answer
    Thought: you should always think about what to do
    Action: the action to take, should be one of [{tool_names}]
    Action Input: the input to the action
    Observation: the result of the action
    ... (this Thought/Action/Action Input/Observation can repeat N times)
    Thought: I now know the final answer
    Final Answer: the final answer to the original input question
    
    Begin!
    
    Question: {input}
    Thought:
    """

    #NOTE: The template taken from langchain hub. This the template contributed by Harrison Chase (creator of langchain).
    # We have removed {agent_scracthpad} because we will duscuss it and use later.
    """HOW to get the Template
    1- Google LangChain Hub
    2- Select the smith.langchain.hub link
    3- Scroll down to template by hwchase17/react

    https://smith.langchain.com/hub/hwchase17/react
    """

    prompt = PromptTemplate.from_template(template=template).partial(
        tools=render_text_description(tools), # bcz tools here are tool object and LLM expects text propmpts not objects
        tool_names=", ".join([tool.name for tool in tools])
    )

    llm = ChatOllama(model="llama3.2", temperture=0.0, stop=["\nObservation"], callbacks=[AgentCallbackHandler()])
    # llm = ChatOllama(model="llama3.2", temperture=0.0, model_kwargs={"stop":["\nObservation", "Observation"]}) -> If you using Gemini model

    #STOP: Specifies stop sequences that indicate when the model should stop generating tokens. For example, you might use specific strings to signal the end of a response.
    # NOTE: If you ever face any parsingoutput error most of the time its due to the indention in prompt

    agent_step =""
    while not isinstance(agent_step, AgentFinish):

        agent = {"input": lambda x: x['input_text']} | prompt | llm | ReActSingleInputOutputParser()

        resposne = agent.invoke({
            "input_text": "What is the length of the string 'World is CHAOTIC'?"
        })
        print(resposne.messages[0].content) 
        """Output:
        Question: What is the length of the string 'World is CHAOTIC'?
        Thought: To find the length of a string, I can use the get_string_length function.
        Action: get_string_length
        Action Input: 'World is CHAOTIC'

        Till now LLM doinf reasoning and parsing the output. what is the task, what tool to use  and what is the input.
        NOW to produce teh actual output- Observation, Final Answer we need to Perform Action
        """

        # Action
        agent_step: Union[AgentAction, AgentFinish] = resposne
        print("agent_step", agent_step)
        
        """
        uestion: What is the length of the string 'World is CHAOTIC'
        hought: I need to calculate the length of the given string.
        ction: get_string_length
        ction Input: 'World is CHAOTIC'
        gent_step tool='get_string_length' tool_input="'World is CHAOTIC'" log="Question: What is the length of 
        he string 'World is CHAOTIC'\nThought: I need to calculate the length of the given string.
        nAction: get_string_length\nAction Input: 'World is CHAOTIC'"
           """

    """
    This check not needed as we have added while loop.
    if isinstance(agent_step, AgentAction):
        # Perform the action
        tool_response = get_string_length.invoke(input={"text": agent_step.tool_input})
        print("tool_response", tool_response)   
    """
    #     # Now we can create a new response with the observation
    #     response_with_observation = agent_step | {"observation": tool_response}
    #     print("response_with_observation", response_with_observation) 

    #     # Final Answer
    #     final_answer = resposne.parse(response_with_observation)
    #     print("final_answer", final_answer)
    # else:
    #     # If the agent finished, we can directly access the final answer
    #     final_answer = resposne.parse(agent_step)
    #     print("final_answer", final_answer)


    # Perform the action using the tool
    # if isinstance(agent_step, AgentAction):
    #     tool_name = agent_step.tool
    #     tool_input = agent_step.tool_input
    #     tool_to_use = find_tool_by_name(tools, tool_name)
    #     observation = tool_to_use.func(str(tool_input))
    #     print()
    #     print("observation", observation)

    """
    Question: What is the length of the string 'World is CHAOTIC'
    Action: get_string_length
    Action Input: 'World is CHAOTIC'
    agent_step tool='get_string_length' tool_input="'World is CHAOTIC'" log="Question: What is the length of the string 'World is CHAOTIC'\nAction: get_string_length\nAction Input: 'World is CHAOTIC'"

    observation 16
    """







