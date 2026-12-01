from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from tools import tools
from langchain_core.messages import ToolMessage
load_dotenv()
llm= ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    temperature=0
)
llm_tools= llm.bind_tools(tools)
def orchestrator(user_input):
    messages = [("user", user_input)]
    print("Orchestrator started")
    while True:
        response = llm_tools.invoke(messages)
        messages.append(response)
        if not response.tool_calls:
            return response.content
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            print("Executing:", tool_name)
            selected_tool = tool_map[tool_name]
            tool_result = selected_tool.invoke(tool_args)
            print("Result:", tool_result)
            tool_message = ToolMessage(
                content=str(tool_result),
                tool_call_id=tool_call["id"]
            )
            messages.append(tool_message)
tool_map = {tool.name: tool for tool in tools}