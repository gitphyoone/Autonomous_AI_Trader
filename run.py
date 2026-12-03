"""Entry point.

  python run.py --check            # connection / account / symbols / AI config check (no orders)
  python run.py --check --test-ai  # + one real Gemini call on the first pair
  python run.py --once --dry-run   # one full scan, signals + plans only
  python run.py --dry-run          # loop on every candle close, no orders
  python run.py                    # loop + DEMO execution (needs DEMO_EXECUTION_ENABLED=true)
"""
import argparse
import logging
import sys
from logging.handlers import RotatingFileHandler

from config import load_settings


def setup_logging(settings):
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    file_handler = RotatingFileHandler(settings.log_dir / "agent.log", maxBytes=5_000_000,
                                       backupCount=5, encoding="utf-8")
    file_handler.setFormatter(fmt)
    root.handlers = [console, file_handler]
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("google_genai").setLevel(logging.WARNING)


def check(agent, test_ai):
    s, c = agent.s, agent.c
    account = c.connect()
    print("\n===== ACCOUNT =====")
    print(f"Login: {account.login} | Server: {account.server} | Currency: {account.currency}")
    print(f"Balance: {account.balance:,.2f} | Equity: {account.equity:,.2f} | Leverage: 1:{account.leverage}")
    print(f"DEMO account: {c.is_demo()}")
    print(f"MT5 Algo Trading button ON: {c.terminal_trade_allowed()}")
    print(f"DEMO_EXECUTION_ENABLED: {s.demo_execution_enabled}")
    try:
        agent.executor.guard()
        print("Execution guard: PASS -> orders WILL be sent in normal mode")
    except Exception as error:
        print(f"Execution guard: BLOCKED -> {error}")

    print("\n===== SERVER TIME =====")
    print(f"Using broker UTC offset: {c.offset_hours():+.1f}h "
          f"({'.env' if s.broker_utc_offset_hours is not None else 'auto NY-close'})")
    print(f"Broker server date: {c.server_date()}")

    print("\n===== SYMBOLS =====")
    first = None
    for pair in s.pairs:
        symbol = c.resolve_symbol(pair)
        if symbol is None:
            print(f"{pair:7} -> UNAVAILABLE")
            continue
        first = first or (pair, symbol)
        info = c.symbol_info(symbol)
        try:
            tick = c.tick(symbol)
            status = f"spread {(tick.ask - tick.bid) / info.point:5.1f} pts | fresh"
        except Exception as error:
            status = f"{error}"
        print(f"{pair:7} -> {symbol:10} | digits {info.digits} | min lot {info.volume_min} | {status}")
    if first:
        observed = c.observed_offset_hours(first[1])
        if observed is not None:
            print(f"\nLatest {first[1]} tick implies offset {observed:+.2f}h "
                  "(meaningful only while market is open; should match the offset above)")

    print("\n===== RISK =====")
    ok, reason = agent.risk.account_gate()
    print(f"Account gate: {'PASS' if ok else 'BLOCKED'} - {reason}")
    print(f"Risk/trade {s.risk_per_trade_pct}% | daily loss limit {s.max_daily_loss_pct}% | "
          f"max positions {s.max_open_positions} | max trades/day {s.max_trades_per_day}")
    print(f"SL {s.sl_atr_mult}x ATR({s.entry_timeframe}) | RR 1:{s.reward_risk} | "
          f"min AI confidence {s.min_confidence}")

    print("\n===== AI =====")
    print(f"Provider: {s.ai_provider} | model: {s.gemini_model or '(not set)'} | enabled: {agent.ai.enabled}")
    calls = len(s.pairs) * 24 * 3600 // {"M5": 300, "M15": 900, "H1": 3600}[s.entry_timeframe]
    print(f"Worst-case AI calls/day: ~{calls} ({len(s.pairs)} pairs x {s.entry_timeframe} cycles). "
          "Compare with your model's requests-per-day limit in AI Studio.")
    if test_ai and agent.ai.enabled and first:
        from indicators import features
        from mt5_client import TIMEFRAMES
        pair, symbol = first
        info = c.symbol_info(symbol)
        feats = {tf: features(c.candles(symbol, tf, s.candle_count), info.digits) for tf in TIMEFRAMES}
        try:
            print(f"Test call on {pair}: {agent.ai.analyze_market(pair, feats)}")
        except Exception as error:
            print(f"Test call on {pair}: FAILED -> {type(error).__name__}: {str(error)[:400]}")
    print("\nCheck finished. No orders were sent.")


def main():
    parser = argparse.ArgumentParser(description="Autonomous AI Trader (MT5 demo)")
    parser.add_argument("--check", action="store_true", help="diagnostics only, no orders")
    parser.add_argument("--test-ai", action="store_true", help="with --check: make one AI call")
    parser.add_argument("--once", action="store_true", help="run a single cycle and exit")
    parser.add_argument("--dry-run", action="store_true", help="never send orders")
    args = parser.parse_args()

    settings = load_settings()
    setup_logging(settings)

    from agent import TradingAgent
    agent = TradingAgent(settings)
    dry_run = args.dry_run or not settings.demo_execution_enabled
    try:
        if args.check:
            check(agent, args.test_ai)
        elif args.once:
            agent.run_cycle(dry_run)
        else:
            if dry_run and not args.dry_run:
                logging.warning("DEMO_EXECUTION_ENABLED=false -> running in DRY-RUN mode")
            agent.run_forever(dry_run)
    except KeyboardInterrupt:
        logging.info("Stopped by user")
    finally:
        agent.c.shutdown()


if __name__ == "__main__":
    main()