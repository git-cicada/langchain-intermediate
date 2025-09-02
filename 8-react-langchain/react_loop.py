from dotenv import load_dotenv
from langchain.agents import tool
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import render_text_description
from langchain_ollama import ChatOllama
from langchain.agents.output_parsers.react_single_input import ReActSingleInputOutputParser
from typing import Union
from langchain.schema import AgentAction, AgentFinish
load_dotenv()

@tool
def get_string_length(text: str) -> int:
    """Returns the length of the input string."""
    text = text.strip("'/n").strip('"')
    return len(text)



# NOTE: As get_string_length() become a tool not regular function we should not use it making regular function call.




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
    Thought: {agent_scracthpad}
    """

    # NOTE: agent_scratchpad is used to keep track of the previous thoughts and actions taken by the agent.
    #In main.py file we are not receiving the observation, we can either take this as output and use downstream
    # or sent that output back to LLM as feedback to improve the next action. agent_scratchpad will be used in this scenario.

    prompt = PromptTemplate.from_template(template=template).partial(
        tools=render_text_description(tools), # bcz tools here are tool object and LLM expects text propmpts not objects
        tool_names=", ".join([tool.name for tool in tools])
    )

    llm = ChatOllama(model="llama3.2", temperture=0.0, stop=["\nObservation"])
    intermediate_steps = [] # This will be used to keep track of the intermediate steps taken by the agent.

    from langchain.agents.format_scratchpad import format_log_to_str
    #-> This convert the intermideiate steps to a string format that can be used in the prompt else it will be Agent object which could not be pased properly in  prompt.
    # Its used for ReactAgents

    # LangChain Expression Language
    agent = {"input": lambda x: x['input_text'],
             "agent_scracthpad": lambda x: format_log_to_str(x['agent_scracthpad'])
            } | prompt | llm | ReActSingleInputOutputParser()


    resposne = agent.invoke({
        "input_text": "What is the length of the string 'World is CHAOTIC'?",
        "agent_scracthpad": intermediate_steps
    })

    print(resposne.messages[0].content) 
    print()


    # Action
    agent_step: Union[AgentAction, AgentFinish] = resposne
    print("agent_step", agent_step)
    print()

    """
    Question: What is the length of the string 'World is CHAOTIC'
    Thought: I need to calculate the length of the given string.
    Action: get_string_length
    Action Input: 'World is CHAOTIC'
    agent_step tool='get_string_length' tool_input="'World is CHAOTIC'" log="Question: What is the length of 
    the string 'World is CHAOTIC'\nThought: I need to calculate the length of the given string.
    \nAction: get_string_length\nAction Input: 'World is CHAOTIC'"
    """

    # if isinstance(agent_step, AgentAction):
    #     # Perform the action
    #     tool_response = get_string_length.invoke(input={"text": agent_step.tool_input})
    #     print("tool_response", tool_response)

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
    if isinstance(agent_step, AgentAction):
        tool_name = agent_step.tool
        tool_input = agent_step.tool_input
        tool_to_use = find_tool_by_name(tools, tool_name)
        observation = tool_to_use.func(str(tool_input))
        print("observation", observation)
        intermediate_steps.append((agent_step, str(observation)))  # Append the step and observation to the intermediate steps


    print("intermediate_steps", intermediate_steps)
    print()


    ## Create second step pf the agent for intermediate steps

    # Action
    agent_step: Union[AgentAction, AgentFinish] = agent.invoke({
        "input_text": "What is the length of the string 'World is CHAOTIC?",
        "agent_scracthpad": intermediate_steps
    })
    print("agent_step-2", agent_step)
    print()

    if isinstance(agent_step, AgentFinish):
        print(agent_step.return_values)








