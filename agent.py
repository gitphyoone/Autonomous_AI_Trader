"""One scan cycle: gate -> data -> spread filter -> AI -> risk plan -> (demo) execution."""
import csv
import logging
import time
from datetime import datetime, timezone

from ai_provider import AIProvider, AITransientError, QuotaExhausted
from executor import DemoExecutor, ExecutionBlocked
from indicators import features
from mt5_client import MT5Client, StaleDataError, TIMEFRAMES
from risk_manager import RiskManager, RiskRejected

log = logging.getLogger(__name__)

DECISION_FIELDS = [
    "cycle_utc", "pair", "symbol", "stage", "decision", "confidence", "reason",
    "spread_points", "spread_to_sl_pct", "h1_trend", "entry_trend", "side", "entry", "sl", "tp",
    "volume", "risk_pct", "executed", "ticket",
]


class TradingAgent:
    def __init__(self, settings, ai=None, client=None):
        self.s = settings
        self.c = client or MT5Client(settings)
        self.ai = ai or AIProvider(settings)
        self.risk = RiskManager(settings, self.c)
        self.executor = DemoExecutor(settings, self.c)
        self.decisions_file = settings.report_dir / "decisions.csv"

    # ---------------- reporting ----------------
    def _save(self, rows):
        if not rows:
            return
        new_file = not self.decisions_file.exists()
        with open(self.decisions_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=DECISION_FIELDS, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            writer.writerows(rows)

    # ---------------- cycle ----------------
    def run_cycle(self, dry_run):
        cycle = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = []
        self.c.connect()
        mode = "DRY-RUN" if dry_run else "DEMO-EXECUTION"
        log.info("===== CYCLE %s | %s | %d pairs =====", cycle, mode, len(self.s.pairs))

        if not self.ai.available():
            log.error("No signals this cycle (fail closed): %s", self.ai.blocked_reason())
            return rows

        # Market-open check on the first available symbol
        reference = next((s for s in map(self.c.resolve_symbol, self.s.pairs) if s), None)
        if reference is None:
            log.error("No tradable symbols resolved")
            return rows
        try:
            self.c.tick(reference)
        except StaleDataError as error:
            log.info("MARKET CLOSED / NO TICKS: %s - skipping cycle", error)
            return rows

        ok, reason = self.risk.account_gate()
        log.info("Account gate: %s", reason)
        if not ok:
            rows.append({"cycle_utc": cycle, "stage": "ACCOUNT_GATE", "decision": "BLOCKED", "reason": reason})
            self._save(rows)
            return rows

        executed = 0
        for pair in self.s.pairs:
            row = self._process_pair(cycle, pair, dry_run)
            rows.append(row)
            if row.get("stage") == "AI_QUOTA":
                log.error("Stopping scan: %s", row["reason"])
                break
            if row.get("executed"):
                executed += 1
                ok, reason = self.risk.account_gate()
                if not ok:
                    log.info("Account gate closed after fill: %s", reason)
                    break

        self._save(rows)
        signals = sum(1 for r in rows if r.get("decision") in ("BUY", "SELL"))
        log.info("Cycle done: %d analysed, %d signals, %d executed", len(rows), signals, executed)
        return rows

    def _process_pair(self, cycle, pair, dry_run):
        row = {"cycle_utc": cycle, "pair": pair, "decision": "HOLD", "executed": False}
        symbol = self.c.resolve_symbol(pair)
        row["symbol"] = symbol
        if symbol is None:
            return {**row, "stage": "SYMBOL", "reason": "Symbol unavailable at broker"}
        try:
            if self.risk.symbol_has_position(symbol):
                return {**row, "stage": "POSITION", "reason": "Already in position"}

            info = self.c.symbol_info(symbol)
            feats = {tf: features(self.c.candles(symbol, tf, self.s.candle_count), info.digits)
                     for tf in TIMEFRAMES}
            entry_atr = feats[self.s.entry_timeframe]["atr14"]
            row["h1_trend"] = feats["H1"]["trend"]
            row["entry_trend"] = feats[self.s.entry_timeframe]["trend"]

            row["spread_points"], row["spread_to_sl_pct"] = self.risk.spread_check(symbol, entry_atr)

            log.info("%s: asking AI (spread %.0f pts, %.1f%% of SL)", pair,
                     row["spread_points"], row["spread_to_sl_pct"])
            ai = self.ai.analyze_market(pair, feats)
            log.info("%s: AI %s conf %.0f | %s", pair, ai["signal"], ai["confidence"], ai["reason"])
            row.update(decision=ai["signal"], confidence=ai["confidence"], reason=ai["reason"])
            if ai["signal"] == "HOLD":
                return {**row, "stage": "AI"}
            if ai["confidence"] < self.s.min_confidence:
                return {**row, "stage": "CONFIDENCE",
                        "reason": f"conf {ai['confidence']:.0f} < {self.s.min_confidence:.0f} | {ai['reason']}"}

            plan = self.risk.build_plan(pair, symbol, ai["signal"], entry_atr, feats["H1"]["trend"])
            row.update(side=plan.side, entry=plan.entry, sl=plan.sl, tp=plan.tp,
                       volume=plan.volume, risk_pct=plan.risk_pct)
            log.info("SIGNAL %s %s conf %.0f | vol %.2f SL %s TP %s risk %.2f%% | %s",
                     plan.side, symbol, ai["confidence"], plan.volume, plan.sl, plan.tp,
                     plan.risk_pct, ai["reason"])
            if dry_run:
                return {**row, "stage": "PLAN", "reason": f"DRY-RUN | {ai['reason']}"}

            ok, gate_reason = self.risk.account_gate()
            if not ok:
                return {**row, "stage": "ACCOUNT_GATE", "reason": gate_reason}
            record = self.executor.execute(plan, ai)
            return {**row, "stage": "EXECUTED", "executed": True, "ticket": record["order"]}

        except QuotaExhausted as error:
            return {**row, "stage": "AI_QUOTA", "reason": str(error)}
        except AITransientError as error:
            log.warning("%s skipped: %s", pair, error)
            return {**row, "stage": "AI_UNAVAILABLE", "reason": str(error)}
        except StaleDataError as error:
            return {**row, "stage": "DATA", "reason": f"STALE: {error}"}
        except RiskRejected as error:
            return {**row, "stage": "RISK", "reason": str(error)}
        except ExecutionBlocked as error:
            log.warning("%s execution blocked: %s", pair, error)
            return {**row, "stage": "EXECUTION", "reason": str(error)}
        except Exception as error:  # fail closed per pair, keep scanning
            log.exception("%s error", pair)
            return {**row, "stage": "ERROR", "decision": "HOLD", "reason": f"{type(error).__name__}: {error}"}

    # ---------------- scheduler ----------------
    def seconds_to_next_cycle(self):
        period = TIMEFRAMES[self.s.entry_timeframe][1]
        now = self.c.server_now()
        return (int(now // period) + 1) * period + self.s.cycle_delay_seconds - now

    def run_forever(self, dry_run):
        backoff = 30
        while True:
            try:
                self.run_cycle(dry_run)
                backoff = 30
                wait = self.seconds_to_next_cycle()
                log.info("Next cycle in %.0fs (after %s candle close)", wait, self.s.entry_timeframe)
                time.sleep(max(1.0, wait))
            except KeyboardInterrupt:
                raise
            except Exception:
                log.exception("Cycle failed; reconnecting in %ds", backoff)
                self.c.shutdown()
                time.sleep(backoff)
                backoff = min(backoff * 2, 600)