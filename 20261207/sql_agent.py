import re
from typing import TypedDict

import pymysql
import pymysql.cursors
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

# ---------------- 数据库配置（本地 Docker MySQL） ----------------
DB_CONFIG = dict(
    host="127.0.0.1",
    port=13306,
    user="root",
    password="",
    database="shop_demo",
    charset="utf8mb4",
    cursorclass=pymysql.cursors.DictCursor,
)
ALLOWED_TABLES = ["products"]   # 允许查询的表白名单
ALLOWED_ROLES = {"admin", "user"}  # 允许查库的角色
MAX_RETRY = 3                   # 生成/校验失败最多重试次数

model = ChatOllama(model="qwen3.5:9b", base_url="http://127.0.0.1:11434")


# ---------------- 全局状态 ----------------
class State(TypedDict, total=False):
    question: str          # 用户自然语言问题
    role: str              # 当前用户角色（用于权限校验）
    schema: str            # 检索到的表结构描述
    columns: list[str]     # 表字段列表
    sql: str               # 生成的 SQL
    errors: list[str]      # 校验/执行过程中的错误信息
    retry: int             # 已重试次数
    rows: list[dict]       # 查询结果
    answer: str            # 最终自然语言回答
    denied: bool           # 是否权限不足


def get_conn():
    return pymysql.connect(**DB_CONFIG)


# ---------------- 1. 意图 / 权限校验 ----------------
def permission_node(state: State) -> State:
    role = state.get("role", "guest")
    return {"denied": role not in ALLOWED_ROLES}


# ---------------- 2. Schema 检索：读取白名单表的字段结构 ----------------
def schema_node(state: State) -> State:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SHOW FULL COLUMNS FROM products")
            columns = cur.fetchall()

    lines = ["表 products（商品表）可查询字段："]
    names = []
    for col in columns:
        names.append(col["Field"])
        lines.append(f"- {col['Field']} {col['Type']}：{col.get('Comment') or ''}")
    return {"schema": "\n".join(lines), "columns": names}


# ---------------- 3. SQL 生成 ----------------
def extract_sql(text: str) -> str:
    # 去掉 markdown 代码块，提取 SELECT 语句
    text = re.sub(r"```sql|```", "", text or "").strip()
    match = re.search(r"(SELECT\b[\s\S]*?)(;|$)", text, re.IGNORECASE)
    sql = match.group(1).strip() if match else text
    return sql.rstrip(";").strip()


def sql_gen_node(state: State) -> State:
    prompt = (
        "你是 SQL 生成器。根据用户问题和表结构，生成一条只读的 SELECT 查询。\n"
        "要求：\n"
        "- 只能查询 products 表，只能使用 SELECT，禁止增删改和任何 DDL；\n"
        "- 只输出一条 SQL，不要解释，不要代码块；\n"
        "- 字段名严格参照下面的表结构。\n\n"
        f"表结构：\n{state['schema']}\n\n"
        f"用户问题：{state['question']}"
    )
    resp = model.invoke([HumanMessage(content=prompt)])
    return {"sql": extract_sql(resp.content), "retry": state.get("retry", 0) + 1}


# ---------------- 4. 多层 SQL 校验 ----------------
FORBIDDEN = [
    "INSERT", "UPDATE", "DELETE", "REPLACE", "CREATE", "ALTER", "DROP",
    "TRUNCATE", "GRANT", "REVOKE", "MERGE", "CALL", "SET", "USE",
    "SHOW", "DESCRIBE", "EXPLAIN",
]


def sql_check_node(state: State) -> State:
    sql = state["sql"]
    errors = list(state.get("errors", []))

    # 4.1 只允许单条语句
    if ";" in sql:
        errors.append("禁止执行多条 SQL 语句")

    upper = sql.upper()
    # 4.2 必须以 SELECT 开头
    if not upper.lstrip().startswith("SELECT"):
        errors.append("只允许 SELECT 查询")

    # 4.3 禁止增删改 / DDL / 管理语句
    for kw in FORBIDDEN:
        if re.search(rf"\b{kw}\b", upper):
            errors.append(f"包含禁止操作：{kw}")

    # 4.4 表名白名单校验（忽略大小写和反引号）
    for table in re.findall(r"FROM\s+([`\w]+)", upper):
        if table.strip("`").lower() not in ALLOWED_TABLES:
            errors.append(f"非授权表：{table}")

    # 4.5 EXPLAIN 预检查：能被数据库正常解析才放行
    if not errors:
        try:
            with get_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"EXPLAIN {sql}")
                    cur.fetchall()
        except Exception as exc:
            errors.append(f"EXPLAIN 校验失败：{exc}")

    return {"errors": errors}


# ---------------- 5. EXPLAIN 通过后正式执行 ----------------
def execute_node(state: State) -> State:
    rows, err = [], None
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(state["sql"])
                rows = cur.fetchall()
    except Exception as exc:
        err = str(exc)

    errors = list(state.get("errors", []))
    if err:
        errors.append(f"执行失败：{err}")
    return {"rows": rows, "errors": errors}


# ---------------- 6. 结果校验：空结果 / 异常回到生成 ----------------
def result_check_node(state: State) -> State:
    errors = list(state.get("errors", []))
    if not state["rows"]:
        errors.append("查询结果为空或执行异常")
    return {"errors": errors}


# ---------------- 7. 自然语言回答 ----------------
def answer_node(state: State) -> State:
    if state.get("denied"):
        return {"answer": "抱歉，当前角色没有查询数据库的权限。"}

    if state["errors"]:
        return {"answer": "多次尝试后仍未能完成查询：" + "；".join(state["errors"][-2:])}

    rows = state["rows"]
    prompt = (
        "根据下面的查询结果，用中文简洁回答用户问题，不要编造未出现的数据。\n"
        f"用户问题：{state['question']}\n"
        f"查询结果（{len(rows)} 行）：{rows}"
    )
    resp = model.invoke([HumanMessage(content=prompt)])
    return {"answer": resp.content}


# ---------------- 路由条件 ----------------
def route_permission(state: State) -> str:
    return "answer" if state["denied"] else "schema"


def route_sql_check(state: State) -> str:
    if state["errors"]:
        return "sql_gen" if state["retry"] < MAX_RETRY else "answer"
    return "execute"


def route_result(state: State) -> str:
    if state["errors"]:
        return "sql_gen" if state["retry"] < MAX_RETRY else "answer"
    return "answer"


# ---------------- 构图 ----------------
graph = StateGraph(State)
graph.add_node("permission", permission_node)
graph.add_node("schema", schema_node)
graph.add_node("sql_gen", sql_gen_node)
graph.add_node("sql_check", sql_check_node)
graph.add_node("execute", execute_node)
graph.add_node("result_check", result_check_node)
graph.add_node("answer", answer_node)

graph.add_edge(START, "permission")
graph.add_conditional_edges("permission", route_permission, ["schema", "answer"])
graph.add_edge("schema", "sql_gen")
graph.add_edge("sql_gen", "sql_check")
graph.add_conditional_edges(
    "sql_check", route_sql_check, ["execute", "sql_gen", "answer"]
)
graph.add_edge("execute", "result_check")
graph.add_conditional_edges(
    "result_check", route_result, ["answer", "sql_gen"]
)
graph.add_edge("answer", END)

checkpointer = InMemorySaver()
config = {"configurable": {"thread_id": "sql_session_001"}}
compile_graph = graph.compile(checkpointer=checkpointer)


def main():
    while True:
        user_input = input("User: ").strip()
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        if not user_input:
            continue

        result = compile_graph.invoke(
            {"question": user_input, "role": "user"},
            config=config,
        )
        print(result["answer"])
        print(f"\n[SQL] {result.get('sql', '')}")
        print("-" * 40)


if __name__ == "__main__":
    compile_graph.get_graph().draw_mermaid_png(output_file_path="sql_graph.png")
    main()
