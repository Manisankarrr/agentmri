"""Synthetic tool-use tasks with expected calls, so runs label themselves (no judge needed)."""

import re
import zlib

from agentmri.agent import Trace

CITIES = ["Chennai", "Oslo", "Lima", "Nairobi", "Hanoi", "Denver", "Porto", "Quito", "Perth", "Tunis", "Cusco",
          "Kyoto", "Accra", "Bergen", "Dakar", "Hobart", "Izmir", "Jaipur", "Lagos", "Malmo", "Nantes", "Osaka",
          "Pune", "Riga", "Salta", "Tartu", "Ulm", "Varna", "Windhoek", "Zagreb", "Bilbao", "Cebu", "Durban"]
CAPITALS = {"Peru": "Lima", "Kenya": "Nairobi", "Norway": "Oslo", "Vietnam": "Hanoi", "Chile": "Santiago",
            "Ghana": "Accra", "Latvia": "Riga", "Senegal": "Dakar", "Tunisia": "Tunis", "Ecuador": "Quito",
            "Croatia": "Zagreb", "Namibia": "Windhoek", "Bolivia": "Sucre", "Mongolia": "Ulaanbaatar",
            "Uruguay": "Montevideo", "Nepal": "Kathmandu", "Iceland": "Reykjavik", "Jordan": "Amman",
            "Laos": "Vientiane", "Malta": "Valletta", "Oman": "Muscat", "Rwanda": "Kigali", "Fiji": "Suva",
            "Bhutan": "Thimphu", "Estonia": "Tallinn", "Georgia": "Tbilisi", "Albania": "Tirana",
            "Zambia": "Lusaka", "Panama": "Panama City", "Cuba": "Havana", "Slovenia": "Ljubljana",
            "Armenia": "Yerevan", "Botswana": "Gaborone"}
FACTORS = {("km", "miles"): lambda v: v * 0.621371, ("miles", "km"): lambda v: v / 0.621371,
           ("kg", "pounds"): lambda v: v * 2.20462, ("celsius", "fahrenheit"): lambda v: v * 9 / 5 + 32,
           ("feet", "meters"): lambda v: v * 0.3048, ("liters", "gallons"): lambda v: v * 0.264172}
VALUES = [2, 5, 12, 30, 70, 150]
SKIES = ["sunny", "cloudy", "rain", "snow", "windy", "clear", "humid"]


def get_weather(city: str) -> str:
    if city not in CITIES:
        raise KeyError(f"unknown city {city!r}")
    h = zlib.crc32(city.encode())  # fixed fake weather per city, so runs are reproducible
    return f"{h % 40 - 5} C, {SKIES[h % len(SKIES)]}"


def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    return f"{FACTORS[(from_unit, to_unit)](value):.2f} {to_unit}"


def lookup_capital(country: str) -> str:
    return CAPITALS[country]


TOOLS = {"get_weather": get_weather, "convert_units": convert_units, "lookup_capital": lookup_capital}


def _schema(name, description, **params):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {k: {"type": t} for k, t in params.items()}, "required": list(params)}}}


SCHEMAS = [
    _schema("get_weather", "Current weather for a city", city="string"),
    _schema("convert_units", "Convert a value between units", value="number", from_unit="string", to_unit="string"),
    _schema("lookup_capital", "Capital city of a country", country="string"),
]
SYSTEM = {"role": "system", "content": "Answer using the tools when they help."}


TASK_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")


def check_task_ids(tasks: list[dict]) -> list[dict]:
    """Raise on a task_id that isn't a safe directory name (it becomes out/{task_id}-{i}/)."""
    for t in tasks:
        if not TASK_ID.match(t["task_id"]):
            raise ValueError(f"task_id {t['task_id']!r} must match {TASK_ID.pattern}")
    return tasks


def _task(family, key, question, tool, **arguments):
    return {"task_id": f"{family}-{key}".lower().replace(" ", "_"), "family": family, "question": question,
            "tool": tool, "arguments": arguments}


def _basic() -> list[dict]:
    weather = [_task("weather", c, f"What is the weather in {c} right now?", "get_weather", city=c) for c in CITIES]
    convert = [_task("convert", f"{v}-{a}-{b}", f"Convert {v} {a} to {b}.", "convert_units",
                     value=v, from_unit=a, to_unit=b) for (a, b) in FACTORS for v in VALUES]
    capital = [_task("capital", c, f"Look up the capital of {c}.", "lookup_capital", country=c) for c in CAPITALS]
    # interleave families, so the first n tasks cover all three
    longest = max(len(weather), len(convert), len(capital))
    return [f[i] for i in range(longest) for f in (weather, convert, capital) if i < len(f)]


TASK_SETS = {"basic": check_task_ids(_basic())}


def messages_for(task: dict) -> list[dict]:
    return [SYSTEM, {"role": "user", "content": task["question"]}]


def _norm(v):
    return v.strip().casefold() if isinstance(v, str) else v


def label_run(trace: Trace, task: dict) -> dict:
    """Judge the run's first well-formed call: correct / wrong_tool / wrong_argument / no_call.

    Strings compare case- and whitespace-insensitively; numbers by value (12 == 12.0, but "12" != 12).
    """
    malformed = sum(m["role"] == "tool" and "malformed tool_code" in m["content"] for m in trace.messages)
    expected = {"name": task["tool"], "arguments": task["arguments"]}
    if not trace.calls:
        return {"label": "no_call", "expected": expected, "actual": None, "malformed": malformed}
    first = trace.calls[0]
    actual = {"name": first["name"], "arguments": first["arguments"]}
    if first["name"] != task["tool"]:
        label = "wrong_tool"
    elif {k: _norm(v) for k, v in first["arguments"].items()} != {k: _norm(v) for k, v in task["arguments"].items()}:
        label = "wrong_argument"
    else:
        label = "correct"
    return {"label": label, "expected": expected, "actual": actual, "malformed": malformed}
