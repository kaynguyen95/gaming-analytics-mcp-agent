import sqlite3
from pathlib import Path
from typing import Literal
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("Gaming-Analytics-MCP-Server")
DB_PATH = Path(__file__).resolve().parent.parent / "gaming_mart.db"

def init_mock_mart():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS fact_daily_game_metrics (
            report_date TEXT,
            game_name TEXT,
            country TEXT,
            dau INTEGER,
            ad_revenue REAL,
            iap_revenue REAL,
            d1_retention REAL
        )
    """)
    cursor.execute("SELECT COUNT(*) FROM fact_daily_game_metrics")
    if cursor.fetchone()[0] == 0:
        sample_rows = [
            ("2026-11-30", "Magic Tiles 3", "US", 1250000, 48500.50, 12300.00, 0.42),
            ("2026-11-30", "Magic Tiles 3", "VN", 320000, 4200.00, 850.00, 0.39),
            ("2026-11-30", "Tiles Hop", "US", 890000, 31200.75, 7400.00, 0.38),
            ("2026-11-30", "Tiles Hop", "VN", 210000, 2850.00, 410.00, 0.36),
            ("2026-11-30", "Duet Cats", "US", 640000, 22400.00, 9100.50, 0.45),
            ("2026-11-30", "Duet Cats", "JP", 410000, 19800.25, 15200.00, 0.48),
        ]
        cursor.executemany(
            "INSERT INTO fact_daily_game_metrics VALUES (?, ?, ?, ?, ?, ?, ?)",
            sample_rows
        )
        conn.commit()
    conn.close()

init_mock_mart()

@mcp.resource("metrics://dictionary")
def get_metrics_dictionary() -> str:
    return (
        "DATA DICTIONARY (Bảng fact_daily_game_metrics):\n"
        "- DAU: Daily Active Users (Số người dùng hoạt động trong ngày)\n"
        "- Total Revenue = ad_revenue + iap_revenue (Đơn vị: USD)\n"
        "- ARPDAU = Total Revenue / DAU (Doanh thu trung bình trên mỗi DAU)\n"
        "- d1_retention: Tỷ lệ người chơi quay lại sau 1 ngày (0.42 = 42%)"
    )

@mcp.tool()
def query_game_metrics(
    game_name: Literal["Magic Tiles 3", "Tiles Hop", "Duet Cats"],
    country: str = "ALL"
) -> dict:
    """Truy vấn DAU, Ad Revenue, IAP Revenue và D1 Retention theo Game và Quốc gia."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    if country.upper() == "ALL":
        cursor.execute("SELECT * FROM fact_daily_game_metrics WHERE game_name = ?", (game_name,))
    else:
        cursor.execute(
            "SELECT * FROM fact_daily_game_metrics WHERE game_name = ? AND country = ?",
            (game_name, country.upper())
        )

    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    if not rows:
        return {"status": "not_found", "message": f"Không có dữ liệu cho {game_name} tại {country}", "data": []}
    return {"status": "ok", "count": len(rows), "data": rows}

@mcp.tool()
def get_top_games_by_total_revenue(limit: int = 3) -> dict:
    """Xếp hạng Top Game theo Tổng Doanh Thu (Ad + IAP), kèm tổng DAU và ARPDAU."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT 
            game_name,
            SUM(dau) AS total_dau,
            ROUND(SUM(ad_revenue + iap_revenue), 2) AS total_revenue_usd,
            ROUND(SUM(ad_revenue + iap_revenue) / SUM(dau), 4) AS arpdau_usd
        FROM fact_daily_game_metrics
        GROUP BY game_name
        ORDER BY total_revenue_usd DESC
        LIMIT ?
    """, (limit,))
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return {"status": "ok", "count": len(rows), "data": rows}

if __name__ == "__main__":
    mcp.run(transport="stdio")
