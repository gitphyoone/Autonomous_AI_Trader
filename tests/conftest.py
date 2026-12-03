import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

import fake_mt5  # noqa: E402

sys.modules["MetaTrader5"] = fake_mt5


class FakeAI:
    enabled = True

    def __init__(self):
        self.responses = {}
        self.calls = []

    def available(self):
        return self.enabled

    def blocked_reason(self):
        return "" if self.enabled else "disabled"

    def analyze_market(self, symbol, feats):
        if isinstance(self.responses.get(symbol), Exception):
            raise self.responses[symbol]
        self.calls.append((symbol, feats))
        return self.responses.get(symbol, {"signal": "HOLD", "confidence": 50.0,
                                            "reason": "fake hold", "timeframe_analysis": {}})


@pytest.fixture
def mt5():
    fake_mt5.S.reset()
    return fake_mt5.S


@pytest.fixture
def settings(monkeypatch, tmp_path, mt5):
    env = {"PAIRS": "EURUSD,USDJPY,GBPUSD", "BROKER_UTC_OFFSET_HOURS": "2",
           "DEMO_EXECUTION_ENABLED": "true", "GEMINI_API_KEY": "", "GEMINI_MODEL": "",
           "MAX_SPREAD_TO_SL_PCT": "15", "MIN_CONFIDENCE": "70", "ENTRY_TIMEFRAME": "H1",
           "REQUIRE_H1_TREND_ALIGNMENT": "false"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    from config import load_settings
    s = load_settings()
    s.state_dir, s.report_dir, s.log_dir = tmp_path / "state", tmp_path / "reports", tmp_path / "logs"
    s.kill_switch_file = tmp_path / "STOP"
    for d in (s.state_dir, s.report_dir, s.log_dir):
        d.mkdir()
    return s


@pytest.fixture
def agent(settings):
    from agent import TradingAgent
    return TradingAgent(settings, ai=FakeAI())