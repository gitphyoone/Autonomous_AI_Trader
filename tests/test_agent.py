import json

import pytest

import fake_mt5
from ai_provider import validate_ai_result
from executor import ExecutionBlocked, filling_candidates
from risk_manager import RiskRejected, build_levels, currency_exposure, floor_volume

BUY = {"signal": "BUY", "confidence": 80.0, "reason": "test buy", "timeframe_analysis": {}}
SELL = {"signal": "SELL", "confidence": 80.0, "reason": "test sell", "timeframe_analysis": {}}


def by_pair(rows):
    return {r.get("pair"): r for r in rows}


# ---------------- pure risk helpers ----------------
def test_floor_volume_never_rounds_up_to_min():
    assert floor_volume(0.237, 0.01, 0.01, 100, 1.0) == 0.23
    assert floor_volume(5.0, 0.01, 0.01, 100, 1.0) == 1.0          # MAX_LOT cap
    with pytest.raises(RiskRejected):
        floor_volume(0.004, 0.01, 0.01, 100, 1.0)


def test_currency_exposure():
    exp = currency_exposure([("EUR", "USD", "BUY"), ("GBP", "USD", "BUY"), ("USD", "JPY", "SELL")])
    assert exp == {"EUR": 1, "USD": -3, "GBP": 1, "JPY": 1}


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_build_levels_geometry(side):
    entry, sl, tp, dist = build_levels(side, 1.10000, 1.10019, 0.0010, 1.5, 2.0, 1e-5, 5, 0)
    assert dist == pytest.approx(0.0015)
    if side == "BUY":
        assert entry == 1.10019 and sl < entry < tp
    else:
        assert entry == 1.10000 and tp < entry < sl
    assert abs(tp - entry) == pytest.approx(2 * abs(entry - sl), abs=2e-5)


def test_filling_candidates():
    assert filling_candidates(2) == [fake_mt5.ORDER_FILLING_IOC, fake_mt5.ORDER_FILLING_RETURN]
    assert filling_candidates(3)[0] == fake_mt5.ORDER_FILLING_FOK


def test_validate_ai_result_rejects_garbage():
    assert validate_ai_result({**BUY, "symbol": "eurusd"}, "EURUSD")["signal"] == "BUY"
    for bad in ({**BUY, "symbol": "GBPUSD"}, {**BUY, "symbol": "EURUSD", "signal": "LONG"},
                {**BUY, "symbol": "EURUSD", "confidence": True},
                {**BUY, "symbol": "EURUSD", "confidence": 150}, {**BUY, "symbol": "EURUSD", "reason": ""}):
        with pytest.raises(ValueError):
            validate_ai_result(bad, "EURUSD")


# ---------------- full cycles ----------------
def test_dry_run_builds_plan_without_orders(agent, mt5):
    agent.ai.responses["EURUSD"] = BUY
    rows = by_pair(agent.run_cycle(dry_run=True))
    assert rows["GBPUSD"]["stage"] == "SYMBOL"
    eur = rows["EURUSD"]
    assert eur["stage"] == "PLAN" and eur["side"] == "BUY" and eur["volume"] > 0
    assert eur["sl"] < eur["entry"] < eur["tp"]
    assert 0 < eur["risk_pct"] <= 0.5
    assert rows["USDJPY"]["stage"] == "AI" and rows["USDJPY"]["decision"] == "HOLD"
    assert mt5.sent == []
    assert (agent.s.report_dir / "decisions.csv").exists()
    # The AI got all three timeframes with deterministic features
    _, feats = agent.ai.calls[0]
    assert set(feats) == {"H1", "M15", "M5"} and "atr14" in feats["H1"]


def test_demo_execution_sends_order_and_journals(agent, mt5):
    agent.ai.responses["USDJPY"] = SELL
    rows = by_pair(agent.run_cycle(dry_run=False))
    row = rows["USDJPY"]
    assert row["stage"] == "EXECUTED", row
    assert len(mt5.sent) == 1
    req = mt5.sent[0]
    assert req["type"] == fake_mt5.ORDER_TYPE_SELL and req["type_filling"] == fake_mt5.ORDER_FILLING_IOC
    assert req["tp"] < req["price"] < req["sl"] and req["magic"] == agent.s.magic
    # risk: loss at SL <= 0.5% of equity
    loss = abs(fake_mt5.order_calc_profit(req["type"], "USDJPY", req["volume"], req["price"], req["sl"]))
    assert loss <= mt5.equity * 0.005 + 1e-6
    journal = (agent.s.report_dir / "execution_journal.jsonl").read_text().strip().splitlines()
    assert json.loads(journal[0])["retcode"] == fake_mt5.TRADE_RETCODE_DONE

    # Next cycle: already in position -> no AI call, no second order
    agent.ai.calls.clear()
    rows = by_pair(agent.run_cycle(dry_run=False))
    assert rows["USDJPY"]["stage"] == "POSITION"
    assert all(sym != "USDJPY" for sym, _ in agent.ai.calls)
    assert len(mt5.sent) == 1


def test_unsupported_filling_falls_back(agent, mt5):
    mt5.filling_flags = 3
    mt5.reject_fillings = {fake_mt5.ORDER_FILLING_FOK}
    agent.ai.responses["USDJPY"] = SELL
    assert by_pair(agent.run_cycle(dry_run=False))["USDJPY"]["stage"] == "EXECUTED"
    assert [c["type_filling"] for c in mt5.checks] == [fake_mt5.ORDER_FILLING_FOK, fake_mt5.ORDER_FILLING_IOC]


def test_real_account_is_never_traded(agent, mt5):
    mt5.trade_mode = fake_mt5.ACCOUNT_TRADE_MODE_REAL
    agent.ai.responses["USDJPY"] = SELL
    row = by_pair(agent.run_cycle(dry_run=False))["USDJPY"]
    assert row["stage"] == "EXECUTION" and "NOT a demo" in row["reason"]
    assert mt5.sent == []


def test_algo_trading_off_blocks(agent, mt5):
    mt5.algo_trading = False
    agent.ai.responses["USDJPY"] = SELL
    row = by_pair(agent.run_cycle(dry_run=False))["USDJPY"]
    assert row["stage"] == "EXECUTION" and mt5.sent == []


def test_low_confidence_no_plan(agent, mt5):
    agent.ai.responses["USDJPY"] = {**SELL, "confidence": 60.0}
    row = by_pair(agent.run_cycle(dry_run=False))["USDJPY"]
    assert row["stage"] == "CONFIDENCE" and mt5.sent == []


def test_h1_alignment_filter(agent, mt5):
    agent.s.require_h1_alignment = True
    agent.ai.responses["USDJPY"] = SELL
    agent.ai.responses["EURUSD"] = BUY
    rows = by_pair(agent.run_cycle(dry_run=True))
    for pair, side in (("USDJPY", "SELL"), ("EURUSD", "BUY")):
        row = rows[pair]
        conflict = (side == "BUY" and row["h1_trend"] == "BEARISH") or \
                   (side == "SELL" and row["h1_trend"] == "BULLISH")
        assert (row["stage"] == "RISK" and "H1_TREND_CONFLICT" in row["reason"]) == conflict


def test_spread_filter_skips_ai(agent, mt5):
    mt5.spread_override["EURUSD"] = 34   # under hard cap, but too big vs H1 stop
    agent.s.max_spread_to_sl_pct = 5
    rows = by_pair(agent.run_cycle(dry_run=True))
    assert rows["EURUSD"]["stage"] == "RISK" and "SPREAD" in rows["EURUSD"]["reason"]
    assert all(sym != "EURUSD" for sym, _ in agent.ai.calls)


def test_daily_loss_limit_blocks_before_ai(agent, mt5):
    agent.run_cycle(dry_run=True)                # sets baseline at 1,000,000
    mt5.equity = 965_000                          # -3.5%
    agent.ai.calls.clear()
    rows = agent.run_cycle(dry_run=False)
    assert rows[0]["stage"] == "ACCOUNT_GATE" and "DAILY_LOSS" in rows[0]["reason"]
    assert agent.ai.calls == [] and mt5.sent == []


def test_daily_baseline_resets_on_new_server_day(agent, mt5):
    agent.risk.update_daily_state()
    path = agent.risk._state_file()
    state = json.loads(path.read_text())
    state.update(server_date="2000-01-01", start_equity=2_000_000)
    path.write_text(json.dumps(state))
    new = agent.risk.update_daily_state()
    assert new["start_equity"] == mt5.equity and new["daily_loss_pct"] == 0


def test_max_positions_and_kill_switch(agent, mt5):
    agent.s.max_open_positions = 1
    agent.ai.responses = {"EURUSD": BUY, "USDJPY": SELL}
    rows = by_pair(agent.run_cycle(dry_run=False))
    assert rows["EURUSD"]["stage"] == "EXECUTED"
    assert "USDJPY" not in rows                   # loop stopped: gate closed after fill
    assert len(mt5.sent) == 1

    agent.s.kill_switch_file.write_text("stop")
    rows = agent.run_cycle(dry_run=False)
    assert "KILL_SWITCH" in rows[0]["reason"]


def test_market_closed_skips_cycle(agent, mt5):
    mt5.tick_lag = 3 * 3600
    assert agent.run_cycle(dry_run=False) == []
    assert agent.ai.calls == []


def test_volume_below_min_rejected_not_upsized(agent, mt5):
    mt5.volume_min = 50.0
    agent.ai.responses["USDJPY"] = SELL
    row = by_pair(agent.run_cycle(dry_run=False))["USDJPY"]
    assert row["stage"] == "RISK" and "below broker minimum" in row["reason"]
    assert mt5.sent == []


def test_ai_disabled_fails_closed(settings, mt5):
    from agent import TradingAgent
    from ai_provider import AIProvider
    agent = TradingAgent(settings, ai=AIProvider(settings))   # no key -> disabled
    assert agent.run_cycle(dry_run=False) == [] and mt5.sent == []


def test_prompt_contains_plan_and_data(settings):
    from ai_provider import AIProvider
    prompt = AIProvider(settings).build_prompt("EURUSD", {"H1": {"close": 1.1}})
    assert "1.5 x ATR14 of H1" in prompt and '"symbol": "EURUSD"' in prompt


def test_blank_env_values_fall_back_to_defaults(monkeypatch):
    from config import DEFAULT_PAIRS, load_settings
    for key in ("PAIRS", "ENTRY_TIMEFRAME", "RISK_PER_TRADE_PCT", "BROKER_UTC_OFFSET_HOURS", "MIN_CONFIDENCE"):
        monkeypatch.setenv(key, "")
    s = load_settings()
    assert s.pairs == DEFAULT_PAIRS and s.entry_timeframe == "H1"
    assert s.risk_per_trade_pct == 0.5 and s.broker_utc_offset_hours is None and s.min_confidence == 70


class _QuotaError(Exception):
    code = 429

    def __str__(self):
        return ("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier "
                "limit: 20, model: gemini-3.8-flash. Please retry in 4h6m")


class _Overloaded(Exception):
    code = 503


def _provider_with_errors(settings, errors):
    from types import SimpleNamespace
    from ai_provider import AIProvider
    settings.gemini_min_interval, settings.gemini_retry_base = 0, 0.01
    ai = AIProvider(settings)
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        error = errors.pop(0)
        if isinstance(error, Exception):
            raise error
        return SimpleNamespace(text=error)

    ai.client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    ai.enabled = True
    return ai, calls


def test_daily_quota_trips_breaker_without_retry(settings):
    from ai_provider import QuotaExhausted
    ai, calls = _provider_with_errors(settings, [_QuotaError()])
    with pytest.raises(QuotaExhausted):
        ai.analyze_market("EURUSD", {})
    assert len(calls) == 1 and not ai.available()
    with pytest.raises(QuotaExhausted):           # no further network calls
        ai.analyze_market("EURUSD", {})
    assert len(calls) == 1


def test_transient_503_then_quota(settings):
    from ai_provider import QuotaExhausted
    ai, calls = _provider_with_errors(settings, [_Overloaded(), _QuotaError()])
    with pytest.raises(QuotaExhausted):
        ai.analyze_market("EURUSD", {})
    assert len(calls) == 2


def test_transient_503_recovers(settings):
    ai, _ = _provider_with_errors(settings, [_Overloaded(), json.dumps({**BUY, "symbol": "EURUSD"})])
    assert ai.analyze_market("EURUSD", {})["signal"] == "BUY"


def test_cycle_stops_scanning_on_quota(agent, mt5):
    from ai_provider import QuotaExhausted
    agent.ai.responses["EURUSD"] = QuotaExhausted("quota gone")
    rows = by_pair(agent.run_cycle(dry_run=False))
    assert rows["EURUSD"]["stage"] == "AI_QUOTA"
    assert "USDJPY" not in rows and mt5.sent == []


def test_next_pacific_midnight():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from ai_provider import next_pacific_midnight_ts
    pt = ZoneInfo("America/Los_Angeles")
    ts = next_pacific_midnight_ts(datetime(2026, 12, 1, 20, 0, tzinfo=pt))
    assert datetime.fromtimestamp(ts, pt).strftime("%m-%d %H:%M") == "12-02 00:00"