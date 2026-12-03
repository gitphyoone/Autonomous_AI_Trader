# Autonomous AI Trader (MT5 Demo)

Gemini decides **direction** (BUY / SELL / HOLD + confidence). A deterministic risk engine
decides **whether, how much, and where** (SL/TP/lot), and orders go **only to MT5 demo accounts**.

```
every H1 close (+10s)
  ├─ market open?            stale tick → skip cycle
  ├─ account gate            kill switch, daily loss 3%, max 3 positions, max 6 trades/day  → skip AI
  └─ per pair (21)
       ├─ already in position → skip
       ├─ H1/M15/M5 closed candles → indicator features
       ├─ spread filter        hard cap 35 pts AND spread ≤ 15% of SL      → skip AI
       ├─ Gemini               signal + confidence (JSON validated, fail closed)
       ├─ confidence ≥ 70, H1 trend alignment, currency exposure ≤ 2
       ├─ plan                 SL = 1.5×ATR(H1), TP = 2R, lot from 0.5% equity risk
       └─ execute              DEMO guard → order_check (filling auto) → order_send → journal
```

## Setup (Windows, same PC as MT5)

1. Open MT5, log into a **demo** account, click **Algo Trading** (button must be green).
2. Python 3.10+:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   copy .env.example .env
   ```
3. Edit `.env`: set `GEMINI_API_KEY`, `GEMINI_MODEL`. Optionally `EXPECTED_DEMO_LOGIN` / `EXPECTED_DEMO_SERVER`.

## Run

| Command | What it does |
|---|---|
| `python run.py --check` | Account, demo status, Algo Trading, server time, symbols/spreads, risk gate. No orders. |
| `python run.py --check --test-ai` | Same, plus one real Gemini call. |
| `python run.py --once --dry-run` | One full scan; signals and plans only. |
| `python run.py --dry-run` | Loop on every candle close, no orders. |
| `python run.py` | Loop with demo orders (needs `DEMO_EXECUTION_ENABLED=true`). |

Recommended order: `--check` → `--check --test-ai` → `--dry-run` for a day or two → set
`DEMO_EXECUTION_ENABLED=true` → `python run.py`.

**Emergency stop:** create a file named `STOP` in the project folder → no new trades
(open positions keep their broker-side SL/TP). Delete it to resume. `Ctrl+C` stops the loop.

## Outputs

- `reports/decisions.csv` – every pair, every cycle: stage, AI signal/confidence/reason, spread, plan.
- `reports/execution_journal.jsonl` – every order request and broker result.
- `logs/agent.log` – rotating log.
- `state/daily_risk_<login>.json` – daily equity baseline; resets automatically at broker midnight.

## Safety guarantees

- Orders are refused unless **all** hold: `DEMO_EXECUTION_ENABLED=true`, account `trade_mode == DEMO`,
  optional login/server allow-list matches, MT5 Algo Trading on.
- Any AI error, bad JSON, wrong symbol or missing key → HOLD (fail closed).
- Lot size is never rounded *up* to the broker minimum (that would exceed the risk budget) — the trade is skipped instead.
- Every order carries SL and TP at the broker.

## Notes

- **Why H1 entries:** on this account's data, the XM spread is 17–64% of a 1.5×ATR stop on M15, but 7–27% on H1.
  The 15% spread-to-SL filter therefore leaves roughly 14 tradable pairs on H1 and none on M15.
- Broker time: auto = GMT+2 winter / GMT+3 summer (XM). `--check` prints the offset implied by the
  latest tick; if it differs while the market is open, set `BROKER_UTC_OFFSET_HOURS`.
- Tests (no MT5 needed, uses an in-memory fake MT5 + real XM candle fixtures): `pip install pytest && pytest tests`
