"""Central configuration. Every setting comes from .env (see .env.example)."""
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_PAIRS = [
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD",
    "EURJPY", "GBPJPY", "AUDJPY", "NZDJPY", "CADJPY", "CHFJPY",
    "EURGBP", "EURAUD", "EURNZD", "EURCAD", "EURCHF",
    "GBPAUD", "GBPCAD", "GBPNZD",
]


def _str(name, default=""):
    value = os.getenv(name)
    # A key present but left blank in .env (e.g. "PAIRS=") means "use the default"
    if value is None or not value.strip():
        return default
    return value.strip()


def _bool(name, default=False):
    return _str(name, str(default)).lower() in ("1", "true", "yes", "on")


def _float(name, default, minimum=None, maximum=None):
    raw = _str(name, str(default))
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return value


def _int(name, default, minimum=None, maximum=None):
    return int(_float(name, default, minimum, maximum))


def _optional_float(name):
    raw = _str(name)
    return float(raw) if raw else None


@dataclass
class Settings:
    # --- MT5 connection (all optional: blank = attach to the running terminal)
    mt5_path: str = field(default_factory=lambda: _str("MT5_PATH"))
    mt5_login: str = field(default_factory=lambda: _str("MT5_LOGIN"))
    mt5_password: str = field(default_factory=lambda: _str("MT5_PASSWORD"))
    mt5_server: str = field(default_factory=lambda: _str("MT5_SERVER"))
    # Broker server-time offset from UTC in hours. Blank = auto (NY close + 7h,
    # i.e. GMT+2 winter / GMT+3 summer, which XM and most FX brokers use).
    broker_utc_offset_hours: float | None = field(
        default_factory=lambda: _optional_float("BROKER_UTC_OFFSET_HOURS"))

    # --- Execution safety
    demo_execution_enabled: bool = field(default_factory=lambda: _bool("DEMO_EXECUTION_ENABLED"))
    expected_demo_login: str = field(default_factory=lambda: _str("EXPECTED_DEMO_LOGIN"))
    expected_demo_server: str = field(default_factory=lambda: _str("EXPECTED_DEMO_SERVER"))
    magic: int = field(default_factory=lambda: _int("EA_MAGIC", 26012026, 1))
    max_deviation_points: int = field(default_factory=lambda: _int("MAX_DEVIATION_POINTS", 20, 0, 500))

    # --- Universe / timing
    pairs: list = field(default_factory=lambda: [
        p.strip().upper() for p in _str("PAIRS", ",".join(DEFAULT_PAIRS)).split(",") if p.strip()])
    entry_timeframe: str = field(default_factory=lambda: _str("ENTRY_TIMEFRAME", "H1").upper())
    candle_count: int = field(default_factory=lambda: _int("CANDLE_COUNT", 300, 220, 5000))
    cycle_delay_seconds: int = field(default_factory=lambda: _int("CYCLE_DELAY_SECONDS", 10, 0, 300))

    # --- Risk (deterministic; the AI cannot override any of these)
    risk_per_trade_pct: float = field(default_factory=lambda: _float("RISK_PER_TRADE_PCT", 0.5, 0.01, 1.0))
    max_daily_loss_pct: float = field(default_factory=lambda: _float("MAX_DAILY_LOSS_PCT", 3.0, 0.1, 20))
    max_open_positions: int = field(default_factory=lambda: _int("MAX_OPEN_POSITIONS", 3, 1, 20))
    max_trades_per_day: int = field(default_factory=lambda: _int("MAX_TRADES_PER_DAY", 6, 1, 100))
    max_currency_exposure: int = field(default_factory=lambda: _int("MAX_CURRENCY_EXPOSURE", 2, 1, 10))
    max_spread_points: float = field(default_factory=lambda: _float("MAX_SPREAD_POINTS", 35, 1))
    max_spread_to_sl_pct: float = field(default_factory=lambda: _float("MAX_SPREAD_TO_SL_PCT", 15, 1, 100))
    sl_atr_mult: float = field(default_factory=lambda: _float("SL_ATR_MULT", 1.5, 0.3, 10))
    reward_risk: float = field(default_factory=lambda: _float("REWARD_RISK", 2.0, 1.0, 10))
    max_lot: float = field(default_factory=lambda: _float("MAX_LOT", 1.0, 0.01))
    min_confidence: float = field(default_factory=lambda: _float("MIN_CONFIDENCE", 70, 0, 100))
    require_h1_alignment: bool = field(default_factory=lambda: _bool("REQUIRE_H1_TREND_ALIGNMENT", True))

    # --- AI
    ai_provider: str = field(default_factory=lambda: _str("AI_PROVIDER", "gemini").lower())
    gemini_api_key: str = field(default_factory=lambda: _str("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _str("GEMINI_MODEL"))
    gemini_min_interval: float = field(default_factory=lambda: _float("GEMINI_MIN_REQUEST_INTERVAL_SECONDS", 2.0, 0))
    gemini_max_retries: int = field(default_factory=lambda: _int("GEMINI_MAX_RETRIES", 2, 0, 5))
    gemini_timeout_seconds: float = field(default_factory=lambda: _float("GEMINI_TIMEOUT_SECONDS", 60, 5, 600))
    gemini_retry_base: float = field(default_factory=lambda: _float("GEMINI_RETRY_BASE_SECONDS", 3.0, 0.1))

    # --- Paths
    state_dir: Path = BASE_DIR / "state"
    report_dir: Path = BASE_DIR / "reports"
    log_dir: Path = BASE_DIR / "logs"
    kill_switch_file: Path = BASE_DIR / "STOP"

    def __post_init__(self):
        if self.entry_timeframe not in ("M5", "M15", "H1"):
            raise ValueError("ENTRY_TIMEFRAME must be M5, M15 or H1")
        if not self.pairs:
            raise ValueError("PAIRS is empty")
        for directory in (self.state_dir, self.report_dir, self.log_dir):
            directory.mkdir(parents=True, exist_ok=True)


def load_settings():
    return Settings()