import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from anthropic import AsyncAnthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"
STATIC_DIR = Path(__file__).resolve().parent / "static"
REPORT_PATH = PROJECT_ROOT / "eval_benchmark_report.json"

app = FastAPI(title="Gaming Analytics MCP Agent")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

class QueryRequest(BaseModel):
    question: str

@app.get("/")
async def serve_ui():
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/api/eval-report")
async def get_eval_report():
    if not REPORT_PATH.exists():
        return {"status": "empty", "results": []}
    return {"status": "ok", "results": json.loads(REPORT_PATH.read_text(encoding="utf-8"))}

@app.post("/api/ask")
async def ask_agent(req: QueryRequest):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="Thiếu ANTHROPIC_API_KEY trong file .env")

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        cwd=str(PROJECT_ROOT),
        env=os.environ.copy(),
    )

    anthropic_client = AsyncAnthropic(api_key=api_key)
    tool_trace = []

    try:
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                resource_resp = await session.read_resource("metrics://dictionary")
                dictionary_text = resource_resp.contents[0].text

                mcp_tools_resp = await session.list_tools()
                claude_tools = [
                    {
                        "name": t.name,
                        "description": t.description,
                        "input_schema": t.input_schema,
                    }
                    for t in mcp_tools_resp.tools
                ]

                messages = [{"role": "user", "content": req.question}]
                system_prompt = (
                    "Bạn là Senior Analytics AI Agent. Luôn dùng MCP Tools để truy vấn số liệu chính xác. "
                    "Nếu không có dữ liệu cho thị trường hoặc game được hỏi, báo rõ không có dữ liệu, tuyệt đối không suy đoán.\n\n"
                    f"{dictionary_text}"
                )

                while True:
                    response = await anthropic_client.messages.create(
                        model="claude-haiku-4-5-20251001",
                        system=system_prompt,
                        messages=messages,
                        tools=claude_tools,
                        max_tokens=800,
                    )

                    if response.stop_reason != "tool_use":
                        final_text = "\n".join(b.text for b in response.content if b.type == "text")
                        return {"answer": final_text, "tool_trace": tool_trace}

                    messages.append({"role": "assistant", "content": response.content})
                    tool_results = []

                    for block in response.content:
                        if block.type == "tool_use":
                            mcp_res = await session.call_tool(block.name, arguments=block.input)
                            res_text = "\n".join(
                                item.text for item in mcp_res.content if hasattr(item, "text")
                            ) or "[]"

                            tool_trace.append({
                                "tool": block.name,
                                "input": block.input,
                                "output": json.loads(res_text) if res_text.startswith("{") else res_text,
                            })

                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": res_text,
                            })

                    messages.append({"role": "user", "content": tool_results})
    finally:
        await anthropic_client.close()
