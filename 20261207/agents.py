import os
import subprocess
from typing import Annotated, Literal, TypedDict

from langchain.tools import tool
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

model = ChatOllama(
    model="qwen3.5:9b",
    base_url="http://127.0.0.1:11434",
)


# ---------------- 工具定义 ----------------
class GetWeatherInput(BaseModel):
    city: str = Field(..., description="要查询天气的城市")


class BashCommandInput(BaseModel):
    command: str = Field(..., description="要运行的命令")


class AskHumanInput(BaseModel):
    question: str = Field(..., description="需要向人类确认的问题")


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
            command, shell=True, cwd=os.getcwd(),
            capture_output=True, text=True, errors="replace", timeout=120,
        )
        output = (result.stdout + result.stderr).strip()
        return output[:50000] if output else "命令没有输出。"
    except subprocess.TimeoutExpired:
        return "命令执行超时。"
    except (FileNotFoundError, OSError):
        return "命令执行失败。"


@tool(args_schema=AskHumanInput)
def ask_human(question: str) -> str:
    """缺少信息时向人类询问。"""
    print(f"\n[需要你补充信息] {question}")
    answer = input("[你] ").strip()
    return answer or "用户没有提供补充信息。"


# ---------------- 任务与计划结构 ----------------
TaskStatus = Literal["pending", "running", "done", "failed"]


class TaskPlan(BaseModel):
    description: str = Field(..., description="这一步要做什么")


class Plan(BaseModel):
    tasks: list[TaskPlan]


class Task(BaseModel):
    id: str
    description: str
    status: TaskStatus = "pending"
    result: str = ""


class Replan(BaseModel):
    tasks: list[Task]


# ---------------- 全局状态 ----------------
class State(TypedDict):
    message: Annotated[list[BaseMessage], add_messages]
    tasks: list[dict]


# ---------------- 工具链 ----------------
tool_list = [get_weather, run_bash_command, ask_human]
tool_map = {t.name: t for t in tool_list}
model_with_tool = model.bind_tools(tool_list)

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是可以查询天气、操作文件和运行 Windows 命令的助手。"
               "天气问题调用 get_weather；查看目录、读取文件、运行程序调用 run_bash_command；"
               "缺少信息或无法理解意图时调用 ask_human 确认，不要猜测。当前是 Windows 环境。"),
    MessagesPlaceholder(variable_name="history"),
])
chain = chat_prompt | model_with_tool


def run_tool(tool_name: str, parameters: dict):
    if tool_name not in tool_map:
        raise ValueError(f"工具不存在：{tool_name}")
    return tool_map[tool_name].invoke(parameters)


def run_executor(task_description: str) -> AIMessage:
    # 单任务内部的工具循环：模型调工具就执行，直到不再调工具
    history: list[BaseMessage] = [HumanMessage(content=task_description)]
    while True:
        response = chain.invoke({"history": history})
        history.append(response)
        if not response.tool_calls:
            return response
        for call in response.tool_calls:
            try:
                result = run_tool(call["name"], call["args"])
            except Exception as exc:
                result = f"工具调用失败：{type(exc).__name__}: {exc}"
            history.append(ToolMessage(content=str(result), tool_call_id=call["id"]))


# ---------------- 图节点 ----------------
def plan_node(state: State) -> State:
    # 主 Agent 把需求拆成有序任务列表
    user_text = str(state["message"][-1].content)
    planner = model.bind_tools([Plan], tool_choice="Plan")
    resp = planner.invoke([HumanMessage(content=f"请把下面需求拆成有序任务列表：{user_text}")])
    plan = Plan(**resp.tool_calls[0]["args"])
    tasks = [Task(id=f"t{i+1}", description=t.description) for i, t in enumerate(plan.tasks)]
    return {"tasks": [t.model_dump() for t in tasks]}


def pick_task_node(state: State) -> State:
    # 取第一条 pending 任务，标记为 running
    tasks = [Task(**t) for t in state["tasks"]]
    for task in tasks:
        if task.status == "pending":
            task.status = "running"
            break
    return {"tasks": [t.model_dump() for t in tasks]}


def execute_node(state: State) -> State:
    # 执行当前 running 任务，结果和状态回写覆写
    tasks = [Task(**t) for t in state["tasks"]]
    current = next(t for t in tasks if t.status == "running")
    reply = str(run_executor(current.description).content).strip()
    current.result = reply
    current.status = "failed" if any(k in reply for k in ["失败", "拒绝", "超时", "无法"]) else "done"
    return {"tasks": [t.model_dump() for t in tasks]}


def replan_node(state: State) -> State:
    # 根据执行结果重写剩余计划：保留已完成项，更新待办项
    tasks = [Task(**t) for t in state["tasks"]]
    latest = next(t for t in tasks if t.status in ("done", "failed"))
    replanner = model.bind_tools([Replan], tool_choice="Replan")
    resp = replanner.invoke([HumanMessage(content=(
        f"刚执行任务：{latest.description}\n执行结果：{latest.result}\n"
        "请结合结果重写整份计划：已完成/失败的保留结果，剩余任务可新增、修改或撤销。\n"
        f"当前任务列表：{[t.model_dump() for t in tasks]}"
    ))])
    try:
        updated = Replan(**resp.tool_calls[0]["args"]).tasks
        return {"tasks": [t.model_dump() for t in updated]}
    except Exception:
        return {"tasks": [t.model_dump() for t in tasks]}


def route_after_replan(state: State) -> str:
    # 还有待办就继续，否则结束
    return "pick_task" if any(t["status"] == "pending" for t in state["tasks"]) else END


# ---------------- 构图 ----------------
graph = StateGraph(State)
graph.add_node("plan", plan_node)
graph.add_node("pick_task", pick_task_node)
graph.add_node("execute", execute_node)
graph.add_node("replan", replan_node)

graph.add_edge(START, "plan")
graph.add_edge("plan", "pick_task")
graph.add_edge("pick_task", "execute")
graph.add_edge("execute", "replan")
graph.add_conditional_edges("replan", route_after_replan, ["pick_task", END])

checkpointer = InMemorySaver()
config = {"configurable": {"thread_id": "session_001"}}
compile_graph = graph.compile(checkpointer=checkpointer)


def main():
    while True:
        user_input = input("User: ").strip()
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        if not user_input:
            continue

        final_state = compile_graph.invoke(
            {"message": [HumanMessage(content=user_input)]}, config=config,
        )

        last = final_state["message"][-1]
        if isinstance(last, AIMessage) and str(last.content).strip():
            print(last.content)

        print("\n[任务清单]")
        for t in final_state["tasks"]:
            print(f"  - {t['id']} [{t['status']}] {t['description']}")
            if t["result"].strip():
                print(f"      结果：{t['result']}")
        print("\n--------------------------------")


if __name__ == "__main__":
    compile_graph.get_graph().draw_mermaid_png(output_file_path="graph.png")
    main()
