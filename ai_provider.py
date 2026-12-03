"""Gemini market analyst. Returns direction + confidence only.

The AI never sets lot size, SL or TP and never sends orders: those come from
the deterministic risk engine.
"""
import json
import logging
import math
import re
import threading
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)


class AITransientError(RuntimeError):
    """Provider overloaded / rate limited after all retries: skip this pair, try next cycle."""


class QuotaExhausted(RuntimeError):
    """Daily quota used up: retrying is pointless until the quota resets."""


def next_pacific_midnight_ts(now=None):
    """Gemini requests-per-day quotas reset at midnight Pacific time."""
    pt = ZoneInfo("America/Los_Angeles")
    now = now or datetime.now(pt)
    nxt = (now.astimezone(pt) + timedelta(days=1)).replace(hour=0, minute=0, second=5, microsecond=0)
    return nxt.timestamp()


def is_daily_quota_error(error):
    text = str(error)
    return "PerDay" in text or "per_day" in text.lower() or "requests per day" in text.lower()

SYSTEM_PROMPT = """You are a conservative intraday Forex analyst.
You receive deterministic indicator summaries (closed candles only) for H1, M15 and M5.
Decide whether a NEW market order on the entry timeframe is justified right now.

Trade plan that will be applied if you choose BUY/SELL (you cannot change it):
- Stop loss = {sl_atr_mult} x ATR14 of {entry_tf} from entry.
- Take profit = {reward_risk} x stop distance.
So only signal a trade when price has realistic room to travel {reward_risk}R in that direction
before hitting nearby range highs/lows.

Rules:
- signal is BUY, SELL or HOLD. HOLD is the default; most scans should be HOLD.
- Prefer trades aligned with the H1 trend; counter-trend needs very strong evidence.
- Avoid entries that are already stretched (|dist_from_ema20_atr| > 2) or RSI at extremes in the trade direction.
- Mixed/conflicting timeframes -> HOLD.
- Never invent data that is not given.
- confidence is 0-100 for the chosen signal.

Return ONLY JSON:
{{"symbol": "<symbol>", "signal": "BUY|SELL|HOLD", "confidence": 0,
  "reason": "<max 2 sentences>",
  "timeframe_analysis": {{"H1": "...", "M15": "...", "M5": "..."}}}}"""


class AIProvider:
    def __init__(self, settings):
        self.s = settings
        self.client = None
        self.enabled = False
        self._lock = threading.Lock()
        self._last_start = 0.0
        self.blocked_until = 0.0   # epoch seconds; set when the daily quota is exhausted
        if settings.ai_provider != "gemini":
            log.error("Unsupported AI_PROVIDER=%s", settings.ai_provider)
            return
        if not (settings.gemini_api_key and settings.gemini_model):
            log.error("GEMINI_API_KEY / GEMINI_MODEL not set - AI disabled (fail closed)")
            return
        from google import genai
        from google.genai import types
        # Disable the SDK's own hidden retries (default 5 attempts, up to 60s waits each):
        # our loop below does the retrying, with visible logs. Timeout is in milliseconds.
        self.client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=int(settings.gemini_timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self.enabled = True

    # ---------------- transport ----------------
    def _pace(self):
        with self._lock:
            wait = self.s.gemini_min_interval - (time.monotonic() - self._last_start)
            if wait > 0:
                time.sleep(wait)
            self._last_start = time.monotonic()

    @staticmethod
    def _status(error):
        for attr in ("code", "status_code", "http_status"):
            value = getattr(error, attr, None)
            if isinstance(value, int):
                return value
        match = re.search(r"\b(429|500|502|503|504)\b", str(error))
        return int(match.group(1)) if match else None

    def available(self):
        return self.enabled and time.time() >= self.blocked_until

    def blocked_reason(self):
        if not self.enabled:
            return "AI disabled (GEMINI_API_KEY / GEMINI_MODEL not set)"
        if time.time() < self.blocked_until:
            until = datetime.fromtimestamp(self.blocked_until).strftime("%Y-%m-%d %H:%M")
            return f"Gemini daily quota exhausted; AI paused until {until} (local time)"
        return ""

    def _generate_json(self, prompt):
        if not self.available():
            raise QuotaExhausted(self.blocked_reason()) if self.enabled else RuntimeError(self.blocked_reason())
        for attempt in range(self.s.gemini_max_retries + 1):
            self._pace()
            try:
                response = self.client.models.generate_content(
                    model=self.s.gemini_model,
                    contents=prompt,
                    config={"response_mime_type": "application/json", "temperature": 0.2},
                )
                break
            except Exception as error:
                status = self._status(error)
                if status == 429 and is_daily_quota_error(error):
                    self.blocked_until = next_pacific_midnight_ts()
                    log.error("Gemini DAILY quota exhausted for %s. %s", self.s.gemini_model,
                              self.blocked_reason())
                    raise QuotaExhausted(self.blocked_reason()) from error
                timed_out = "timeout" in type(error).__name__.lower() or "timed out" in str(error).lower()
                if timed_out:
                    status = "TIMEOUT"
                elif status not in (429, 500, 502, 503, 504):
                    raise
                if attempt >= self.s.gemini_max_retries:
                    raise AITransientError(
                        f"Gemini HTTP {status} after {attempt + 1} attempts "
                        f"({self.s.gemini_model} overloaded/rate limited)") from error
                delay = self.s.gemini_retry_base * (2 ** attempt)
                log.warning("Gemini %s, retry %d/%d in %.1fs", status, attempt + 1,
                            self.s.gemini_max_retries, delay)
                time.sleep(delay)
        text = (response.text or "").strip()
        if not text:
            raise ValueError("Empty AI response")
        text = re.sub(r"^```(?:json)?|```$", "", text).strip()
        result = json.loads(text)
        if not isinstance(result, dict):
            raise ValueError("AI response is not a JSON object")
        return result

    # ---------------- analysis ----------------
    def build_prompt(self, symbol, timeframe_features):
        header = SYSTEM_PROMPT.format(sl_atr_mult=self.s.sl_atr_mult, reward_risk=self.s.reward_risk,
                                      entry_tf=self.s.entry_timeframe)
        payload = {"symbol": symbol, "entry_timeframe": self.s.entry_timeframe,
                   "timeframes": timeframe_features}
        return f"{header}\n\nData:\n{json.dumps(payload, indent=1)}"

    def analyze_market(self, symbol, timeframe_features):
        result = self._generate_json(self.build_prompt(symbol, timeframe_features))
        return validate_ai_result(result, symbol)


def validate_ai_result(result, symbol):
    signal = str(result.get("signal", "")).upper()
    if signal not in ("BUY", "SELL", "HOLD"):
        raise ValueError(f"Invalid AI signal {signal!r}")
    if str(result.get("symbol", "")).upper() != symbol.upper():
        raise ValueError(f"AI returned wrong symbol {result.get('symbol')!r}")
    confidence = result.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) \
            or not math.isfinite(confidence) or not 0 <= confidence <= 100:
        raise ValueError(f"Invalid AI confidence {confidence!r}")
    reason = result.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Missing AI reason")
    return {"signal": signal, "confidence": float(confidence), "reason": reason.strip(),
            "timeframe_analysis": result.get("timeframe_analysis") or {}}