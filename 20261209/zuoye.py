"""
主从结构：create_agent + Middleware 实现
主智能体负责任务拆解与派发，从智能体负责具体执行。
"""

import os
from typing import Annotated, Any, Callable, Literal, NotRequired

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import ModelRequest, after_model, wrap_model_call, wrap_tool_call
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command

# ---------------- 基础配置 ----------------
load_dotenv()  # 读取 .env 环境变量

MODEL_NAME = "qwen3.5:9b"
BASE_URL = "http://localhost:11434/v1"

# 任务状态常量
PENDING = "pending"
RUNNING = "in_progress"
DONE = "completed"

# 中文状态 -> 英文状态 的映射
STATUS_ALIAS = {
    "pending": PENDING,
    "in_progress": RUNNING,
    "completed": DONE,
    "未进行": PENDING,
    "正在进行": RUNNING,
    "完成": DONE,
}


# ---------------- 从智能体的工具 ----------------
@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。"""
    data = {
        "北京": "晴，18°C，北风 2 级",
        "上海": "多云，22°C，东风 3 级",
        "广州": "小雨，26°C，南风 2 级",
    }
    return data.get(city, f"{city}：晴，20°C")


@tool
def calculate(expression: str) -> str:
    """计算只含数字和 + - * / 括号的算术表达式。"""
    allowed = set("0123456789+-*/(). ")
    # 先做输入校验，避免执行非法内容
    if not expression or any(ch not in allowed for ch in expression):
        return "无法计算：表达式只允许数字和 + - * / 括号"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as exc:
        return f"计算错误：{exc}"


# 从智能体的系统提示
SUB_SYSTEM = (
    "你是从智能体。完成交给你的这一项任务，然后用简短中文给出最终答案。"
    "你不能再派发任务，也不能修改任务列表；你能做的只有查天气和做算术。"
)


# ---------------- 主智能体状态 ----------------
class MasterState(AgentState):
    """在默认状态上增加任务列表和轮次计数。"""

    todos: NotRequired[list[dict]]
    rounds_since_todo: NotRequired[int]


# ---------------- 任务清单 ----------------
class Todo(BaseModel):
    """一条任务。"""

    content: str = Field(description="任务内容")
    status: Literal["pending", "in_progress", "completed", "未进行", "正在进行", "完成"] = Field(
        description="pending 未进行，in_progress 正在进行，completed 完成"
    )


def validate_todos(todos: list) -> list[dict]:
    """校验任务列表：最多 20 条，且只能有一个正在进行。"""
    if not isinstance(todos, list):
        raise ValueError("todos must be a list")
    if len(todos) > 20:
        raise ValueError("Max 20 todos allowed")

    validated = []
    in_progress_count = 0
    for index, todo in enumerate(todos):
        if isinstance(todo, Todo):
            todo = todo.model_dump()
        if not isinstance(todo, dict):
            raise ValueError(f"todos[{index}] must be an object")

        content = str(todo.get("content", "")).strip()
        status = STATUS_ALIAS.get(str(todo.get("status", PENDING)).strip(), "")

        if not content:
            raise ValueError(f"todos[{index}] requires content")
        if not status:
            raise ValueError(f"todos[{index}] has invalid status '{todo.get('status')}'")

        if status == RUNNING:
            in_progress_count += 1
        validated.append({"content": content, "status": status})

    if in_progress_count > 1:
        raise ValueError("Only one todo can be in_progress at a time")
    return validated


def render_todos(todos: list[dict]) -> str:
    """把任务列表渲染成文本看板。"""
    if not todos:
        return "No todos."

    lines = []
    for todo in todos:
        marker = {PENDING: "[ ]", RUNNING: "[>]", DONE: "[x]"}[todo["status"]]
        lines.append(f"{marker} {todo['content']}")

    done = sum(todo["status"] == DONE for todo in todos)
    lines.append(f"\n({done}/{len(todos)} completed)")
    return "\n".join(lines)


def _final_text(messages: list) -> str:
    """取出最后一条不带工具调用的 AI 回复，作为最终结果。"""
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            return content if isinstance(content, str) else str(content)
    return "(no summary)"


# ---------------- 主智能体的工具 ----------------
@tool
def todo_write(todos: list[Todo], runtime: ToolRuntime) -> Command:
    """提交完整任务列表并更新每项状态。根据最新执行结果改写整表，不要只改一条。"""
    tool_call_id = runtime.tool_call_id or ""

    try:
        validated = validate_todos(todos)
    except ValueError as exc:
        # 校验失败只返回错误文本，不修改状态，让模型下一轮自行纠正
        return Command(update={"messages": [ToolMessage(content=f"Error: {exc}", tool_call_id=tool_call_id)]})

    # 写入消息、任务列表，并把轮次计数清零
    return Command(
        update={
            "messages": [ToolMessage(content=render_todos(validated), tool_call_id=tool_call_id)],
            "todos": validated,
            "rounds_since_todo": 0,
        }
    )


# ---------------- 主智能体提示词 ----------------
MASTER_PROMPT = """你是主智能体，自己不查天气、不算数。
用 todo_write 维护任务列表。每次调用都提交完整列表，每一项包含 content 和 status。
status 只能是 pending（未进行）、in_progress（正在进行）、completed（完成）。
同时只能有一个 in_progress。列表最多 20 项。
用 task 把当前 in_progress 的任务派给从智能体。从智能体有一份全新对话，只能查天气和做算术，
不能再调用 task，也不能改任务列表。你只能看到它的最终文字，看不到它的工具过程。

规则：
- 多步任务开始前，先 todo_write。一项设为 in_progress，其余设为 pending。
- 然后调用 task。prompt 必须自包含：从智能体看不到主对话，前面已经得到的数字要写进 prompt。
- 看到最终文字后，再 todo_write 提交整表。结果足够就改为 completed，并把下一项改为 in_progress；
  结果不够就改回 pending。
- 一次回复里只调用一个工具。
- 如果系统提示里出现 <reminder>Update your todos.</reminder>，下一动作必须是 todo_write。
- 全部 completed 后，用中文汇总最终答案，不要再调用工具。
"""


# ---------------- 中间件：注入任务看板 ----------------
@wrap_model_call(state_schema=MasterState)
def board_prompt(request: ModelRequest, handler: Callable) -> Any:
    """每次调用模型前，把最新任务看板拼进 system prompt。"""
    board = render_todos(request.state.get("todos") or [])
    prompt = f"{MASTER_PROMPT}\n\n当前任务列表：\n{board}"

    # 连续多轮没更新任务列表时，追加提醒
    if request.state.get("rounds_since_todo", 0) >= 3:
        prompt += "\n\n<reminder>Update your todos.</reminder>"

    return handler(request.override(system_message=SystemMessage(content=prompt)))


# ---------------- 中间件：轮次计数 ----------------
@after_model(state_schema=MasterState)
def track_todos(state: MasterState, runtime) -> dict | None:
    """模型回话后统计轮次：写了看板就清零，没写就加一。"""
    last = state["messages"][-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    if not tool_calls:
        return None

    if any(call["name"] == "todo_write" for call in tool_calls):
        return {"rounds_since_todo": 0}

    return {"rounds_since_todo": state.get("rounds_since_todo", 0) + 1}


# ---------------- 中间件：日志观察 ----------------
@wrap_model_call
def log_model_calls(request: ModelRequest, handler: Callable) -> Any:
    """打印每轮模型调用的工具名。"""
    response = handler(request)
    messages = getattr(response, "result", None) or []
    message = messages[0] if messages else None
    tool_calls = getattr(message, "tool_calls", None) or []
    names = ", ".join(call["name"] for call in tool_calls) or "(无工具调用)"
    print(f"  [model] 决定调用：{names}")
    return response


@wrap_tool_call
def log_tool_calls(request, handler: Callable) -> ToolMessage:
    """打印每次工具调用的名称和参数。"""
    print(f"  [tool ] {request.tool_call['name']}({request.tool_call['args']})")
    return handler(request)


# ---------------- 组装智能体 ----------------
def build_agents(master_model, worker_model):
    """创建从智能体和主智能体。"""

    # 从智能体：只有两个工具
    worker_agent = create_agent(
        model=worker_model,
        tools=[get_weather, calculate],
        system_prompt=SUB_SYSTEM,
        middleware=[log_tool_calls],
    )

    @tool
    def task(prompt: str, runtime: ToolRuntime) -> str:
        """把当前 in_progress 的任务交给从智能体执行，只把最终结论交回主对话。"""
        if not prompt.strip():
            return "Error: prompt is required"

        # 检查当前是否有唯一一个正在进行的任务
        todos = list(runtime.state.get("todos") or [])
        running = [item for item in todos if item["status"] == RUNNING]
        if len(running) != 1:
            if not running:
                return "没有 in_progress 的任务。请先用 todo_write 把一项标为 in_progress。"
            return "in_progress 的任务超过一个，无法执行。"

        # 调用从智能体执行任务
        print("\n[Subagent started]")
        result = worker_agent.invoke(
            {"messages": [HumanMessage(content=prompt)]},
            config={"recursion_limit": 60},
        )

        print(f"[Subagent done] {_final_text(result['messages'])[:60]}")
        return f"从智能体结果：{_final_text(result['messages'])}"

    # 主智能体：任务列表工具 + 派发工具
    master_agent = create_agent(
        model=master_model,
        tools=[todo_write, task],
        system_prompt=MASTER_PROMPT,
        middleware=[board_prompt, track_todos, log_model_calls],
        state_schema=MasterState,
    )
    return master_agent, worker_agent


# ---------------- 入口 ----------------
def main() -> None:
    model = ChatOpenAI(model=MODEL_NAME, api_key="sk", base_url=BASE_URL)
    master_agent, _ = build_agents(model, model)

    question = "北京今天天气怎么样？如果气温是数字，再帮我算气温乘以 2 是多少。"
    print(f"用户：{question}")

    # 初始状态
    state = {
        "messages": [HumanMessage(content=question)],
        "todos": [],
        "rounds_since_todo": 0,
    }

    # 流式执行，按节点打印过程
    for event in master_agent.stream(state, config={"recursion_limit": 80}, stream_mode="updates"):
        for node, update in event.items():
            if not isinstance(update, dict):
                continue

            if update.get("todos") is not None:
                print(f"\n[{node}] 看板更新：\n{render_todos(update['todos'])}")

            for message in update.get("messages") or []:
                if getattr(message, "type", "") == "tool":
                    print(f"  [tool ] <- {message.content[:80]}")
                elif getattr(message, "type", "") == "ai" and not getattr(message, "tool_calls", None):
                    print(f"\n[{node}] 最终回答：{message.content}")

    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()
