# 🎮 Gaming Analytics AI Agent (MCP v2.x + Claude + Eval Harness)

An end-to-end **Analytics Engineering & AI Agent** prototype demonstrating how to safely expose a game KPI Data Mart (`fact_daily_game_metrics`) to LLMs using the **Model Context Protocol (MCP SDK v2.x)**, **FastAPI**, and an automated **Hybrid Evaluation Suite**.

## 🏗️ Architecture

```text
[Web UI (HTML/Tailwind)] ──► [FastAPI Backend / MCP Client]
                                      │ (stdio JSON-RPC)
                                      ▼
                             [MCP Server v2.x]
                        ┌─────────────┴─────────────┐
                        ▼                           ▼
           [Resource: metrics://dictionary]   [Typed Tools]
           (KPI Definitions & Formulas)       • query_game_metrics(game, country)
                                              • get_top_games_by_total_revenue()
                                                    │
                                                    ▼
                                         [SQLite / BigQuery Mart]
```

## ✨ Key Engineering Highlights
- **Zero Free-Form Text-to-SQL Risk:** Exposes strictly typed MCP Tools (`Literal` enums & parameterized SQL) instead of letting LLMs run arbitrary SQL queries, preventing cost explosions and silent KPI miscalculations.
- **Single Source of Truth:** Injects standardized KPI definitions (`ARPDAU`, `D1 Retention`, `Total Revenue`) via an MCP Resource (`metrics://dictionary`).
- **Hybrid Automated Evaluation (`src/eval_suite.py`):**
  1. *Deterministic Assertions:* Verifies Tool Selection Recall and exact numerical ground-truth matching against the Data Mart.
  2. *LLM-as-a-Judge:* Uses Pydantic v2 structured outputs to score Faithfulness, Completeness, and Hallucination rate on missing-market edge cases.

## 🚀 Quickstart

1. **Install dependencies:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure API Key:**
   ```bash
   copy .env.example .env
   # Add your ANTHROPIC_API_KEY inside .env
   ```

3. **Run the Automated Eval Benchmark:**
   ```bash
   python src/eval_suite.py
   ```

4. **Launch the Web Dashboard:**
   ```bash
   uvicorn src.web_app:app --reload
   ```
   Open `http://127.0.0.1:8000` in your browser.
