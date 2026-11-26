"""OpenAI-compatible LLM adapter with caching and a fail-closed $2 budget."""
import fcntl
import hashlib
import json
import os
import ssl
import urllib.request
from contextlib import contextmanager

DEFAULT_BASE = "https://193.93.169.12/v1"
CACHE_PATH = os.environ.get("DIGIKALA_LLM_CACHE", "work/llm_cache.json")
USAGE_PATH = os.environ.get("DIGIKALA_API_USAGE", "reports/api_usage.json")
LIMITS = {
    "calls": 40,
    "tokens": 80000,
    "max_input": 6000,
    "max_output": 500,
    "budget": 2.00,
    "stop_at": 1.80,
}
DEFAULT_TARIFFS = {
    "gpt-5-nano": (0.05, 0.40),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
}
MODEL_PREFERENCE = [
    "gpt-5-nano",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash-lite",
    "gpt-4o-mini",
    "gpt-4.1-mini",
]


def _default_usage():
    return {
        "model": None,
        "paid_calls": 0,
        "cached_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reserved_calls": 0,
        "reserved_tokens": 0,
        "cost_usd": 0.0,
        "reserved_cost_usd": 0.0,
        "remaining_budget_usd": LIMITS["budget"],
        "within_budget": True,
        "stopped": False,
        "stop_reason": None,
    }


def _load_json(path, default):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return default


@contextmanager
def _locked(path):
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    with open(path + ".lock", "a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _save_json(path, value):
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    temporary = f"{path}.tmp.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def _tariff(model):
    input_env = os.environ.get("QBC13_PRICE_INPUT_PER_1M")
    output_env = os.environ.get("QBC13_PRICE_OUTPUT_PER_1M")
    if input_env is not None and output_env is not None:
        try:
            return float(input_env), float(output_env)
        except ValueError:
            return None
    lowered = (model or "").lower()
    for name, prices in DEFAULT_TARIFFS.items():
        if name in lowered:
            return prices
    return None


def _estimated_cost(model, input_tokens, output_tokens):
    tariff = _tariff(model)
    if tariff is None:
        return None
    return (input_tokens * tariff[0] + output_tokens * tariff[1]) / 1_000_000.0


def _ssl_context():
    ca_bundle = os.environ.get("QBC13_CA_BUNDLE")
    if ca_bundle:
        return ssl.create_default_context(cafile=ca_bundle)
    try:
        import truststore
    except ImportError:
        return ssl.create_default_context()
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


class BudgetTracker:
    def __init__(self, path=None):
        self.path = path or USAGE_PATH

    def _read(self):
        data = _default_usage()
        data.update(_load_json(self.path, {}))
        return data

    def _write(self, data):
        data["remaining_budget_usd"] = max(
            0.0,
            LIMITS["budget"] - float(data.get("cost_usd") or 0.0) - float(data.get("reserved_cost_usd") or 0.0),
        )
        data["within_budget"] = (
            not bool(data.get("stopped"))
            and float(data.get("cost_usd") or 0.0) + float(data.get("reserved_cost_usd") or 0.0)
            <= LIMITS["stop_at"]
        )
        _save_json(self.path, data)

    def reserve(self, model, input_tokens, output_tokens):
        with _locked(self.path):
            data = self._read()
            estimated = _estimated_cost(model, input_tokens, output_tokens)
            if estimated is None:
                data["stopped"] = True
                data["within_budget"] = False
                data["stop_reason"] = "missing model tariff; set QBC13_PRICE_INPUT_PER_1M and QBC13_PRICE_OUTPUT_PER_1M"
                self._write(data)
                return None
            projected_tokens = data["total_tokens"] + data.get("reserved_tokens", 0) + input_tokens + output_tokens
            projected_calls = data["paid_calls"] + data.get("reserved_calls", 0) + 1
            projected_cost = (
                float(data.get("cost_usd") or 0.0)
                + float(data.get("reserved_cost_usd") or 0.0)
                + estimated
            )
            if data.get("stopped") or projected_calls > LIMITS["calls"] or projected_tokens > LIMITS["tokens"]:
                data["stopped"] = True
                data["stop_reason"] = "call or token limit reached"
                self._write(data)
                return None
            if input_tokens > LIMITS["max_input"] or output_tokens > LIMITS["max_output"]:
                data["stop_reason"] = "per-call token limit exceeded"
                self._write(data)
                return None
            if projected_cost > LIMITS["stop_at"]:
                data["stopped"] = True
                data["stop_reason"] = "budget stop threshold reached"
                self._write(data)
                return None
            data["model"] = model
            data["reserved_calls"] = data.get("reserved_calls", 0) + 1
            data["reserved_tokens"] = data.get("reserved_tokens", 0) + input_tokens + output_tokens
            data["reserved_cost_usd"] = float(data.get("reserved_cost_usd") or 0.0) + estimated
            self._write(data)
            return {
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "estimated_cost": estimated,
            }

    def release(self, reservation):
        if not reservation:
            return
        with _locked(self.path):
            data = self._read()
            data["reserved_calls"] = max(0, data.get("reserved_calls", 0) - 1)
            data["reserved_tokens"] = max(
                0,
                data.get("reserved_tokens", 0) - reservation["input_tokens"] - reservation["output_tokens"],
            )
            data["reserved_cost_usd"] = max(
                0.0,
                float(data.get("reserved_cost_usd") or 0.0) - reservation["estimated_cost"],
            )
            self._write(data)

    def record(self, reservation, prompt_tokens, completion_tokens):
        with _locked(self.path):
            data = self._read()
            data["reserved_calls"] = max(0, data.get("reserved_calls", 0) - 1)
            data["reserved_tokens"] = max(
                0,
                data.get("reserved_tokens", 0) - reservation["input_tokens"] - reservation["output_tokens"],
            )
            data["reserved_cost_usd"] = max(
                0.0,
                float(data.get("reserved_cost_usd") or 0.0) - reservation["estimated_cost"],
            )
            prompt_tokens = max(int(prompt_tokens or 0), reservation["input_tokens"])
            completion_tokens = max(int(completion_tokens or 0), reservation["output_tokens"])
            actual_cost = _estimated_cost(reservation["model"], prompt_tokens, completion_tokens)
            if actual_cost is None:
                data["stopped"] = True
                data["within_budget"] = False
                data["stop_reason"] = "missing model tariff after response"
            data["model"] = reservation["model"]
            data["paid_calls"] = data.get("paid_calls", 0) + 1
            data["prompt_tokens"] = data.get("prompt_tokens", 0) + prompt_tokens
            data["completion_tokens"] = data.get("completion_tokens", 0) + completion_tokens
            data["total_tokens"] = data.get("total_tokens", 0) + prompt_tokens + completion_tokens
            data["cost_usd"] = float(data.get("cost_usd") or 0.0) + (actual_cost or 0.0)
            spent = data["cost_usd"] + float(data.get("reserved_cost_usd") or 0.0)
            if spent >= LIMITS["stop_at"]:
                data["stopped"] = True
                data["stop_reason"] = "budget stop threshold reached"
            if data["paid_calls"] >= LIMITS["calls"] or data["total_tokens"] >= LIMITS["tokens"]:
                data["stopped"] = True
                data["stop_reason"] = "call or token limit reached"
            self._write(data)

    def record_cached(self):
        with _locked(self.path):
            data = self._read()
            data["cached_calls"] = data.get("cached_calls", 0) + 1
            self._write(data)

    def summary(self):
        with _locked(self.path):
            data = self._read()
            self._write(data)
            return data


class LLMClient:
    def __init__(self):
        self.api_key = os.environ.get("QBC13_API_KEY", "")
        self.base = os.environ.get("QBC13_BASE_URL", DEFAULT_BASE).rstrip("/")
        self.model = os.environ.get("QBC13_MODEL")
        self.budget = BudgetTracker()
        self.cache = _load_json(CACHE_PATH, {})

    def available(self):
        return bool(self.api_key)

    def list_models(self):
        if not self.api_key:
            return []
        request = urllib.request.Request(
            self.base + "/models",
            headers={"Authorization": "Bearer " + self.api_key},
        )
        try:
            with urllib.request.urlopen(request, timeout=30, context=_ssl_context()) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return [item.get("id") for item in payload.get("data", []) if item.get("id")]
        except Exception:
            return []

    def _select_model(self):
        if self.model:
            return self.model
        models = self.list_models()
        for preferred in MODEL_PREFERENCE:
            for model in models:
                if preferred in model.lower() and _tariff(model) is not None:
                    self.model = model
                    return model
        return None

    def _cache_key(self, model, messages, max_tokens, temperature):
        payload = json.dumps(
            {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _cached(self, key):
        with _locked(CACHE_PATH):
            cache = _load_json(CACHE_PATH, {})
            return cache.get(key)

    def _store_cache(self, key, text):
        with _locked(CACHE_PATH):
            cache = _load_json(CACHE_PATH, {})
            cache[key] = text
            _save_json(CACHE_PATH, cache)

    def complete(self, messages, max_tokens=300, temperature=0.0, json_mode=False):
        if not self.available():
            return None
        model = self._select_model()
        if model is None:
            return None
        key = self._cache_key(model, messages, max_tokens, temperature)
        cached = self._cached(key)
        if cached is not None:
            self.budget.record_cached()
            return cached
        input_tokens = sum(len(str(message.get("content", ""))) for message in messages) // 4 + 10
        reservation = self.budget.reserve(model, input_tokens, max_tokens)
        if reservation is None:
            return None
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        request = urllib.request.Request(
            self.base + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            },
        )
        try:
            response = urllib.request.urlopen(request, timeout=60, context=_ssl_context())
        except Exception:
            self.budget.release(reservation)
            return None
        try:
            with response:
                output = json.loads(response.read().decode("utf-8"))
            text = output["choices"][0]["message"]["content"]
        except Exception:
            self.budget.record(reservation, reservation["input_tokens"], reservation["output_tokens"])
            return None
        usage = output.get("usage", {})
        self.budget.record(
            reservation,
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
        )
        self._store_cache(key, text)
        return text

    def parse_json(self, text):
        if text is None:
            return None
        text = str(text).strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
        try:
            return json.loads(text)
        except Exception:
            return None


def get_llm():
    return LLMClient()


class MockLLM:
    def __init__(self, responses=None):
        self.responses = responses or {}
        self.calls = 0

    def available(self):
        return True

    def complete(self, messages, max_tokens=300, temperature=0.0, json_mode=False):
        self.calls += 1
        for key, value in self.responses.items():
            if key in str(messages):
                return value
        return "{}"

    def parse_json(self, text):
        try:
            return json.loads(text)
        except Exception:
            return None

    def list_models(self):
        return ["mock-model"]
