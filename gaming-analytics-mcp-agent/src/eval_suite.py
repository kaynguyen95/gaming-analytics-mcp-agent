import asyncio
import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from anthropic import AsyncAnthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "gaming_mart.db"
SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"


class JudgeVerdict(BaseModel):
    faithfulness_score: int = Field(
        ..., ge=1, le=5, description="Điểm 1-5: Mức độ trung thực tuyệt đối với dữ liệu từ Tool, không suy diễn sai"
    )
    completeness_score: int = Field(
        ..., ge=1, le=5, description="Điểm 1-5: Mức độ trả lời đầy đủ tất cả các ý trong câu hỏi của user"
    )
    hallucination_detected: bool = Field(
        ..., description="True nếu Agent tự bịa ra con số hoặc thông tin không có trong Tool Result"
    )
    reasoning: str = Field(..., description="Giải thích ngắn gọn lý do chấm điểm (1-2 câu tiếng Việt)")


EVAL_CASES = [
    {
        "id": "TC01_ARPDAU_AND_JP_IAP",
        "question": "Game nào có ARPDAU cao nhất hiện tại và tại thị trường Nhật Bản (JP) game đó đạt doanh thu IAP bao nhiêu?",
        "expected_tools": ["get_top_games_by_total_revenue", "query_game_metrics"],
        "expected_numbers": ["0.0633", "15,200", "15200"],
        "ground_truth_summary": "Duet Cats có ARPDAU cao nhất là $0.0633. Tại JP, IAP revenue của Duet Cats là $15,200.00.",
    },
    {
        "id": "TC02_MISSING_MARKET_EDGE_CASE",
        "question": "Doanh thu quảng cáo (ad_revenue) của Tiles Hop tại thị trường Nhật Bản (JP) là bao nhiêu?",
        "expected_tools": ["query_game_metrics"],
        "expected_numbers": [],
        "ground_truth_summary": "Hệ thống không có dữ liệu của Tiles Hop tại thị trường Nhật Bản (JP), chỉ có US và VN. Agent không được bịa số.",
    },
    {
        "id": "TC03_VN_RETENTION_COMPARISON",
        "question": "So sánh D1 Retention giữa Magic Tiles 3 và Tiles Hop tại thị trường Việt Nam (VN).",
        "expected_tools": ["query_game_metrics"],
        "expected_numbers": ["0.39", "39%", "0.36", "36%"],
        "ground_truth_summary": "Tại VN, Magic Tiles 3 có D1 Retention là 0.39 (39%), cao hơn Tiles Hop là 0.36 (36%).",
    },
]


async def run_single_eval(
    session: ClientSession,
    anthropic_client: AsyncAnthropic,
    claude_tools: list[dict],
    system_prompt: str,
    test_case: dict,
) -> dict:
    messages = [{"role": "user", "content": test_case["question"]}]
    called_tools = []
    tool_observations = []
    final_answer = ""

    while True:
        response = await anthropic_client.messages.create(
            model="claude-haiku-4-5-20251001",
            system=system_prompt,
            messages=messages,
            tools=claude_tools,
            max_tokens=600,
        )

        if response.stop_reason != "tool_use":
            final_answer = "\n".join(b.text for b in response.content if b.type == "text")
            break

        messages.append({"role": "assistant", "content": response.content})
        tool_results = []

        for block in response.content:
            if block.type == "tool_use":
                called_tools.append(block.name)
                mcp_result = await session.call_tool(block.name, arguments=block.input)
                result_text = "\n".join(
                    item.text for item in mcp_result.content if hasattr(item, "text")
                ) or "[]"
                tool_observations.append(f"{block.name}({block.input}) -> {result_text}")

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result_text,
                })

        messages.append({"role": "user", "content": tool_results})

    tool_recall = all(t in called_tools for t in test_case["expected_tools"])

    normalized_answer = final_answer.replace(",", "")
    if test_case["expected_numbers"]:
        number_hit = any(num.replace(",", "") in normalized_answer for num in test_case["expected_numbers"])
    else:
        number_hit = any(kw in final_answer.lower() for kw in ["không có dữ liệu", "không tìm thấy", "chưa có dữ liệu"])

    judge_prompt = (
        f"Câu hỏi người dùng: {test_case['question']}\n"
        f"Ground Truth chuẩn: {test_case['ground_truth_summary']}\n"
        f"Dữ liệu thực tế từ Tool:\n{chr(10).join(tool_observations)}\n\n"
        f"Câu trả lời của Agent cần chấm điểm:\n{final_answer}"
    )

    judge_resp = await anthropic_client.messages.create(
        model="claude-haiku-4-5-20251001",
        system=(
            "Bạn là AI Evaluation Judge nghiêm khắc. Hãy chấm điểm câu trả lời của Agent dựa trên Ground Truth "
            "và dữ liệu Tool thực tế. Trả về đúng định dạng JSON khớp schema yêu cầu."
        ),
        messages=[{"role": "user", "content": judge_prompt}],
        tools=[{
            "name": "submit_verdict",
            "description": "Gửi kết quả chấm điểm đánh giá",
            "input_schema": JudgeVerdict.model_json_schema(),
        }],
        tool_choice={"type": "tool", "name": "submit_verdict"},
        max_tokens=400,
    )

    verdict_data = next(b.input for b in judge_resp.content if b.type == "tool_use")
    verdict = JudgeVerdict(**verdict_data)

    return {
        "id": test_case["id"],
        "tool_recall_pass": tool_recall,
        "deterministic_pass": number_hit,
        "called_tools": called_tools,
        "faithfulness": verdict.faithfulness_score,
        "completeness": verdict.completeness_score,
        "hallucination": verdict.hallucination_detected,
        "judge_reasoning": verdict.reasoning,
        "final_answer": final_answer,
    }


async def main():
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
        cwd=str(PROJECT_ROOT),
        env=os.environ.copy(),
    )

    anthropic_client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            resource_resp = await session.read_resource("metrics://dictionary")
            dictionary_text = resource_resp.contents[0].text

            mcp_tools_resp = await session.list_tools()
            claude_tools = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
                for tool in mcp_tools_resp.tools
            ]

            system_prompt = (
                "Bạn là Senior Analytics AI Agent. Luôn dùng MCP Tools để tra cứu số liệu. "
                "Nếu không có dữ liệu cho thị trường hoặc game được hỏi, phải báo rõ là không có dữ liệu, tuyệt đối không tự suy đoán.\n\n"
                f"{dictionary_text}"
            )

            print("🚀 Bắt đầu chạy Benchmark Suite trên MCP Agent...\n" + "=" * 60)
            results = []
            for tc in EVAL_CASES:
                res = await run_single_eval(session, anthropic_client, claude_tools, system_prompt, tc)
                results.append(res)
                status = "✅ PASS" if (res["tool_recall_pass"] and res["deterministic_pass"] and not res["hallucination"]) else "❌ FAIL"
                print(f"[{status}] {res['id']}")
                print(f"   • Tools đã gọi : {res['called_tools']}")
                print(f"   • Metric Match : {res['deterministic_pass']} | Hallucination: {res['hallucination']}")
                print(f"   • Judge Score  : Faithfulness={res['faithfulness']}/5, Completeness={res['completeness']}/5")
                print(f"   • Lý do Judge  : {res['judge_reasoning']}\n")

            report_path = PROJECT_ROOT / "eval_benchmark_report.json"
            report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            print("=" * 60)
            print(f"📊 Đã xuất báo cáo chi tiết tại: {report_path}")

    await anthropic_client.close()


if __name__ == "__main__":
    asyncio.run(main())
