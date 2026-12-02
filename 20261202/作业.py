from langchain.tools import tool
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.messages import ToolMessage,BaseMessage,AIMessageChunk
from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel,Field
import os
import subprocess
model = ChatOllama(model = "qwen3.5:9b",base_url="http://127.0.0.1:11434")

class GetWeatherInput(BaseModel):
    city: str = Field(..., description="查询天气的城市")
class BashCommandInput(BaseModel):
    command: str = Field(..., description="要运行的bash命令")

@tool(args_schema=GetWeatherInput)
def get_weather(city: str) -> str:
    """获取城市的天气信息"""
    return "It's sunny in " + city

@tool(args_schema=BashCommandInput)
def run_bash_command(command: str) -> str:
    """
    运行bash命令
    """
    dangerous = ["rm -rf","sudo","shutdown","reboot","> /dev/"]
    if any(d in command for d in dangerous):
        return "命令包含危险操作，已拒绝执行"

    try:
        r = subprocess.run(command, 
                           shell=True,
                           cwd=os.getcwd(),
                           capture_output=True, 
                           text=True,
                           errors="replace",
                           timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "没有输出"
    
    except subprocess.TimeoutExpired:
        return "命令执行超时"
    except (FileNotFoundError,OSError):
        return "命令执行失败"
def run_tool(tool_name: str, parameters: dict):
    if tool_name == "get_weather":
        return get_weather.invoke(parameters)
    
    elif tool_name == "run_bash_command":
        return run_bash_command.invoke(parameters)
    else:
        raise ValueError(f"工具不存在：{tool_name}")
    
model_with_tool = model.bind_tools([get_weather, run_bash_command])

chat_prompt = ChatPromptTemplate.from_messages([
    ("system","你是一个聊天机器人，你的回答必须很忧郁"),
    MessagesPlaceholder(variable_name="history"),
])
chain = chat_prompt | model_with_tool

class State(TypedDict):
    message: Annotated[list[BaseMessage], add_messages]
    
def agent_node(state:State) -> State:
    res = chain.invoke({"history": state["message"]})
    return {"message": [res]}

def tools_node(state:State) -> State:
    last_message = state["message"][-1]
    toolmessage = []
    for tool in last_message.tool_calls:
        tool_name = tool['name']
        parameters = tool['args']      
        try:
            result = run_tool(tool_name, parameters)
        except Exception as exc:
            result = (
                f"工具调用失败：{type(exc).__name__}: {exc}"
            )
        toolmessage.append(ToolMessage(content=result,tool_call_id=tool["id"]))
    return {"message": toolmessage}

def message_edge(state:State) -> str:
    if state["message"][-1].tool_calls:
        return "tools_node"
    return END


graph = StateGraph(State)
graph.add_node("agent_node",agent_node)
graph.add_node("tools_node",tools_node)
graph.add_edge(START,"agent_node")
graph.add_conditional_edges("agent_node",message_edge,["tools_node",END])
graph.add_edge("tools_node","agent_node")
checkpointer = InMemorySaver()

config = {
    "configurable": {
        "thread_id": "session_001"
    }
}
compile_graph = graph.compile(checkpointer=checkpointer)

compile_graph.get_graph().draw_mermaid_png(output_file_path="graph.png")


while True:
    user_input = input("User: ")
    if user_input == "exit":
        break
    # res = compile_graph.invoke({'message': user_input},config=config)

    # print(res["message"][-1].content)
    # print("--------------------------------")
    for chunk,_ in compile_graph.stream(
        {"message": user_input},
        config=config,
        stream_mode="messages",
    ):
        content = chunk.content
        if content and isinstance(chunk, AIMessageChunk):
            print(content, end="", flush=True)
    
    print()
    print("--------------------------------")
        
