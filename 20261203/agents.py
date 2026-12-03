import os
import subprocess
from typing import Annotated, TypedDict

from langchain.tools import tool
from langchain_core.messages import (AIMessage,AIMessageChunk,BaseMessage,HumanMessage,ToolMessage,)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Send
from pydantic import BaseModel, Field


model = ChatOllama(model="qwen3.5:9b",base_url="http://127.0.0.1:11434",)


class GetWeatherInput(BaseModel):
    city: str = Field(..., description="要查询天气的城市")


class BashCommandInput(BaseModel):
    command: str = Field(..., description="要运行的命令")


@tool(args_schema=GetWeatherInput)
def get_weather(city: str) -> str:
    """获取指定城市的天气信息。"""
    return "It's sunny in " + city


@tool(args_schema=BashCommandInput)
def run_bash_command(command: str) -> str:
    """运行系统命令并返回输出。"""
    dangerous = ["rm -rf", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(word in command for word in dangerous):
        return "命令包含危险操作，已拒绝执行。"

    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
        )
        output = (result.stdout + result.stderr).strip()
        return output[:50000] if output else "命令没有输出。"
    except subprocess.TimeoutExpired:
        return "命令执行超时。"
    except (FileNotFoundError, OSError):
        return "命令执行失败。"


class State(TypedDict):
    message: Annotated[list[BaseMessage], add_messages]


def build_agent(tools, system_prompt):
    """构建单个 Agent 子图，图内部只允许调用传入的工具。"""
    tool_map = {agent_tool.name: agent_tool for agent_tool in tools}
    model_with_tools = model.bind_tools(tools)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="history"),
        ]
    )

    def agent_node(state: State):
        response = (prompt | model_with_tools).invoke(
            {"history": state["message"]}
        )
        return {"message": [response]}

    def tools_node(state: State):
        last_message = state["message"][-1]
        tool_messages = []

        for call in last_message.tool_calls:
            try:
                result = tool_map[call["name"]].invoke(call["args"])
            except Exception as exc:
                result = f"工具调用失败：{type(exc).__name__}: {exc}"

            tool_messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"],
                )
            )

        return {"message": tool_messages}

    def should_use_tools(state: State):
        if state["message"][-1].tool_calls:
            return "tools_node"
        return END

    graph = StateGraph(State)
    graph.add_node("agent_node", agent_node)
    graph.add_node("tools_node", tools_node)
    graph.add_edge(START, "agent_node")
    graph.add_conditional_edges("agent_node",should_use_tools,["tools_node", END],)
    graph.add_edge("tools_node", "agent_node")
    return graph.compile()


weather_agent = build_agent(
    [get_weather],
    "你只负责天气部分。需要查询天气时调用天气工具。"
    "如果用户同时提出其他任务，只完成天气部分，不要处理命令或文件任务。",
)

command_agent = build_agent(
    [run_bash_command],
    "你只负责文件系统和系统命令部分，不要处理天气查询。"
    "当前环境是 Windows，列目录使用 dir 或 Get-ChildItem，"
    "不要使用 ls、uname 等 Linux 命令。"
    "只执行完成任务所需的最小命令，并总结执行结果。",
)


def choose_agents(state: State):
    """让模型判断需要哪些子 Agent，并生成对应的并行任务。"""
    user_message = state["message"][-1]
    text = str(user_message.content)

    response = model.invoke(
        "你是多 Agent 调度器，负责判断完成用户需求需要哪些 Agent。"
        "可选 Agent 只有 weather_agent 和 command_agent。"
        "天气、温度、是否下雨、是否带伞等任务交给 weather_agent。"
        "查看目录、读取文件、运行程序或执行系统命令等任务交给 command_agent。"
        "只需要一个 Agent 时输出一个名称。"
        "需要两个 Agent 时同时输出两个名称，每行一个。"
        "不要解释，不要输出其他文字。\n\n"
        f"用户请求：{text}"
    )

    decision = str(response.content).strip().lower()
    tasks = []

    if "weather_agent" in decision:
        tasks.append(
            Send("weather_agent", {"message": state["message"]})
        )
    if "command_agent" in decision:
        tasks.append(
            Send("command_agent", {"message": state["message"]})
        )

    if not tasks:
        tasks.append(
            Send("command_agent", {"message": state["message"]})
        )
    return tasks


def summarize(state: State):
    """汇总所有子 Agent 的结果，生成最终回答。"""
    recent_messages = state["message"][-12:]
    history = "\n".join(
        f"{message.type}: {message.content}"
        for message in recent_messages
        if str(message.content).strip()
    )

    response = model.invoke(
        "你是结果汇总 Agent。请根据下面各子 Agent 的执行结果，"
        "完整回答用户最初的问题。不要编造未获得的信息。\n\n"
        f"对话和执行结果：\n{history}"
    )

    if str(response.content).strip():
        return {"message": [response]}

    # 汇总模型偶尔会返回空内容，此时直接合并各 Agent 的最终回答。
    final_answers = []
    for message in recent_messages:
        if (
            message.type == "ai"
            and not getattr(message, "tool_calls", None)
            and str(message.content).strip()
        ):
            final_answers.append(str(message.content))

    if final_answers:
        content = "\n\n".join(final_answers[-2:])
    else:
        content = "没有获得有效的 Agent 执行结果。"
    return {"message": [AIMessage(content=content)]}


main_builder = StateGraph(State)
main_builder.add_node("weather_agent", weather_agent)
main_builder.add_node("command_agent", command_agent)
main_builder.add_node("summarize", summarize)
main_builder.add_conditional_edges(
    START,
    choose_agents,
)
main_builder.add_edge("weather_agent", "summarize")
main_builder.add_edge("command_agent", "summarize")
main_builder.add_edge("summarize", END)

checkpointer = InMemorySaver()
compile_graph = main_builder.compile(checkpointer=checkpointer)

config = {
    "configurable": {
        "thread_id": "session_001",
    },

}


def main():
    while True:
        user_input = input("User: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        printed_content = False
        for chunk, metadata in compile_graph.stream(
            {"message": [HumanMessage(content=user_input)]},
            config=config,
            stream_mode="messages",
        ):
            if (
                metadata.get("langgraph_node") == "summarize"
                and chunk.content
                and isinstance(chunk, AIMessageChunk)
            ):
                print(chunk.content, end="", flush=True)
                printed_content = True

        if not printed_content:
            state = compile_graph.get_state(config)
            final_message = state.values["message"][-1]
            if str(final_message.content).strip():
                print(final_message.content, end="")

        print("\n--------------------------------")


if __name__ == "__main__":
    compile_graph.get_graph().draw_mermaid_png(
        output_file_path="graph.png",
    )
    main()
