import html
from pathlib import Path
from urllib.parse import parse_qsl

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from langchain.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

app = FastAPI(title="简易问答")
model = ChatOpenAI(model="qwen4-max", api_key="sk-ws-H.XDMHYHH.JEkH.MEQCIEgfLtEbXtw_yoebuSTbCmwY1qeiJMnVpi8BssBN5pEMAiB5xkWrvy6ScGvzerp0oLXGf-90WL0tsA8rFfrlZEBbnQ",
                   base_url="https://ws-0jrimc7i3dbw0s28.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
                   extra_body={"enable_thinking": False}, temperature=1.2, top_p=0.9, max_tokens=2048)
messages = [SystemMessage(content="你是一个聊天助手，你的语言风格很幽默，可以适当用一些网络流行语")]
template_path = Path(__file__).resolve().parent / "templates" / "index.html"
PAGE = template_path.read_text(encoding="utf-8")


def render_page(question="", answer=""):
    if not question:
        return PAGE

    qa = (
        f'<div class="qa">'
        f'<b>你：</b>{html.escape(question)}<br><br>'
        f'<b>助手：</b>{html.escape(answer)}'
        f'</div>'
    )
    return PAGE.replace("<!--QA-->", qa)


@app.get("/", response_class=HTMLResponse)
def home():
    return render_page()


@app.post("/", response_class=HTMLResponse)
async def ask(request: Request):
    body = (await request.body()).decode("utf-8")
    form_data = dict(parse_qsl(body))
    question = form_data.get("question", "").strip()

    if not question:
        return render_page()

    messages.append(HumanMessage(content=question))
    answer = await model.ainvoke(messages)
    messages.append(answer)

    return render_page(question, str(answer.content))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
