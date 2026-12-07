"""Synthetic tool-use tasks with expected calls, so runs label themselves (no judge needed)."""

import re
import unicodedata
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
# basic2 only (basic's task list is built from CITIES, CAPITALS and FACTORS, so those stay as they were)
CITIES2 = ["São Paulo", "Malmö", "Zürich", "Kraków", "Bogotá", "Reykjavík", "Düsseldorf", "Asunción", "Brașov",
           "Łódź", "Medellín", "Göteborg", "Rio de Janeiro", "Ho Chi Minh City", "Port-au-Prince", "Kuala Lumpur",
           "Addis Ababa", "Buenos Aires", "Cape Town", "Hong Kong", "Santa Cruz"]
CAPITALS2 = {"São Tomé and Príncipe": "São Tomé", "Côte d'Ivoire": "Yamoussoukro", "Türkiye": "Ankara",
             "México": "Mexico City", "Perú": "Lima", "Panamá": "Panama City",
             "Bosnia and Herzegovina": "Sarajevo", "Trinidad and Tobago": "Port of Spain",
             "Papua New Guinea": "Port Moresby", "Burkina Faso": "Ouagadougou", "New Zealand": "Wellington",
             "Sri Lanka": "Sri Jayawardenepura Kotte", "South Korea": "Seoul", "Costa Rica": "San José",
             "El Salvador": "San Salvador", "Sweden": "Stockholm", "Portugal": "Lisbon", "Japan": "Tokyo",
             "South Africa": "Pretoria", "Philippines": "Manila", "India": "New Delhi", "Spain": "Madrid"}
FACTORS2 = {("pounds", "kg"): lambda v: v / 2.20462, ("fahrenheit", "celsius"): lambda v: (v - 32) * 5 / 9,
            ("meters", "feet"): lambda v: v / 0.3048, ("gallons", "liters"): lambda v: v / 0.264172}
UNITS = ["km", "miles", "kg", "pounds", "celsius", "fahrenheit", "feet", "meters", "liters", "gallons"]
SKIES = ["sunny", "cloudy", "rain", "snow", "windy", "clear", "humid"]


def get_weather(city: str) -> str:
    if city not in CITIES and city not in CITIES2:
        raise KeyError(f"unknown city {city!r}")
    h = zlib.crc32(city.encode())  # fixed fake weather per city, so runs are reproducible
    return f"{h % 40 - 5} C, {SKIES[h % len(SKIES)]}"


def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    return f"{(FACTORS | FACTORS2)[(from_unit, to_unit)](value):.2f} {to_unit}"


def lookup_capital(country: str) -> str:
    return (CAPITALS | CAPITALS2)[country]


TOOLS = {"get_weather": get_weather, "convert_units": convert_units, "lookup_capital": lookup_capital}


def _schema(name, description, **params):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {k: {"type": t} for k, t in params.items()}, "required": list(params)}}}


SCHEMAS = [
    _schema("get_weather", "Current weather for a city", city="string"),
    _schema("convert_units", "Convert a value between units: " + ", ".join(UNITS), value="number", from_unit="string",
            to_unit="string"),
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


def _strip_accents(text: str) -> str:
    """NFKD with combining marks dropped (ł has no decomposition, so it is mapped by hand)."""
    text = unicodedata.normalize("NFKD", text.replace("ł", "l").replace("Ł", "L"))
    return "".join(c for c in text if not unicodedata.combining(c))


def _slug(text: str) -> str:
    ascii_ = _strip_accents(text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", ascii_.lower()).strip("_")


def _task2(family, kind, key, question, tool, **arguments):
    """basic2 task: ids are family-kind-slug (never clash with basic's family-key), kind says what makes it hard."""
    return {"task_id": f"{family}-{kind}-{_slug(str(key))}", "family": family, "kind": kind, "question": question,
            "tool": tool, "arguments": arguments}


def _basic2() -> list[dict]:
    """Harder tasks where a right and a wrong argument are both plausible inside every family.

    Expected arguments are the canonical form: city and country names exactly as the question spells
    them (accents kept), units by the names in the convert_units description, numbers as numbers.
    """
    w = lambda kind, c: _task2("weather", kind, c, f"What is the weather in {c} right now?", "get_weather", city=c)  # noqa: E731
    weather = ([w("accent", c) for c in CITIES2[:12]] + [w("multiword", c) for c in CITIES2[12:]]
               + [w("plain", c) for c in CITIES[:12]])
    conv = lambda kind, key, q, v, a, b: _task2("convert", kind, key, q, "convert_units", value=v, from_unit=a, to_unit=b)  # noqa: E731
    convert = [conv("alias", f"{v}-{a}-{b}", f"Convert {v} {qa} to {qb}.", v, a, b) for v, qa, qb, a, b in [
        (12, "lbs", "kilograms", "pounds", "kg"), (5, "kilometres", "mi", "km", "miles"),
        (70, "°F", "°C", "fahrenheit", "celsius"), (30, "ft", "m", "feet", "meters"),
        (2, "gal", "L", "gallons", "liters"), (150, "kilograms", "lb", "kg", "pounds"),
        (12, "mi", "kilometers", "miles", "km"), (30, "°C", "°F", "celsius", "fahrenheit"),
        (70, "metres", "feet", "meters", "feet"), (5, "litres", "US gallons", "liters", "gallons"),
        (2, "pound", "kg", "pounds", "kg"), (150, "km", "statute miles", "km", "miles")]]
    convert += [conv("reorder", f"{v}-{a}-{b}", q, v, a, b) for q, v, a, b in [
        ("How many miles is 30 km?", 30, "km", "miles"), ("How many kg is 150 pounds?", 150, "pounds", "kg"),
        ("What is 70 fahrenheit in celsius?", 70, "fahrenheit", "celsius"),
        ("How many feet are 12 meters?", 12, "meters", "feet"), ("How many liters are 5 gallons?", 5, "gallons", "liters"),
        ("In km, how far is 2 miles?", 2, "miles", "km"), ("What do 70 kg weigh in pounds?", 70, "kg", "pounds"),
        ("I have 30 gallons. How many liters is that?", 30, "gallons", "liters"),
        ("How many celsius is 5 fahrenheit?", 5, "fahrenheit", "celsius"),
        ("How many meters is 150 feet?", 150, "feet", "meters")]]
    convert += [conv("number", key, q, v, a, b) for key, q, v, a, b in [
        ("2.5-miles-km", "Convert 2.5 miles to km.", 2.5, "miles", "km"),
        ("1500-feet-meters", "Convert 1,500 feet to meters.", 1500, "feet", "meters"),
        ("12-kg-pounds-words", "Convert twelve kg to pounds.", 12, "kg", "pounds"),
        ("0.75-liters-gallons", "Convert 0.75 liters to gallons.", 0.75, "liters", "gallons"),
        ("minus-40-celsius-fahrenheit", "Convert -40 celsius to fahrenheit.", -40, "celsius", "fahrenheit"),
        ("1000-km-miles", "Convert 1000 km to miles.", 1000, "km", "miles")]]
    convert += [conv("plain", f"{v}-{a}-{b}", f"Convert {v} {a} to {b}.", v, a, b)
                for v, (a, b) in zip([5, 30, 70, 2, 150, 12], FACTORS)]
    cap = lambda kind, c, q=None: _task2("capital", kind, c, q or f"Look up the capital of {c}.", "lookup_capital", country=c)  # noqa: E731
    names2 = list(CAPITALS2)
    capital = ([cap("accent", c) for c in names2[:6]] + [cap("multiword", c) for c in names2[6:15]]
               + [cap("indirect", c, f"Look up the capital of the country that {city} is in.") for city, c in [
                   ("Malmö", "Sweden"), ("Porto", "Portugal"), ("Kyoto", "Japan"), ("Cusco", "Peru"),
                   ("Bergen", "Norway"), ("Durban", "South Africa"), ("Cebu", "Philippines"), ("Jaipur", "India"),
                   ("Bilbao", "Spain")]]
               + [cap("plain", c) for c in list(CAPITALS)[:9]])
    longest = max(len(weather), len(convert), len(capital))
    tasks = [f[i] for i in range(longest) for f in (weather, convert, capital) if i < len(f)]
    assert len({t["task_id"] for t in tasks}) == len(tasks), "duplicate basic2 task_id"
    return tasks


TASK_SETS = {"basic": check_task_ids(_basic()), "basic2": check_task_ids(_basic2())}


def messages_for(task: dict) -> list[dict]:
    return [SYSTEM, {"role": "user", "content": task["question"]}]


def _norm(v, fold=lambda s: s):
    return fold(v.strip().casefold()) if isinstance(v, str) else v


def _norm_args(args: dict, fold=lambda s: s) -> dict:
    return {k: _norm(v, fold) for k, v in args.items()}


def label_run(trace: Trace, task: dict) -> dict:
    """Judge the run's first well-formed call: correct / wrong_tool / wrong_argument / no_call.

    Strings compare case- and whitespace-insensitively; numbers by value (12 == 12.0, but "12" != 12).
    Accents count (Sao Paulo != São Paulo), but accent_only marks a wrong_argument that would match without them.
    """
    malformed = sum(m["role"] == "tool" and "malformed tool_code" in m["content"] for m in trace.messages)
    expected = {"name": task["tool"], "arguments": task["arguments"]}
    if not trace.calls:
        return {"label": "no_call", "expected": expected, "actual": None, "malformed": malformed, "accent_only": False}
    first = trace.calls[0]
    actual = {"name": first["name"], "arguments": first["arguments"]}
    if first["name"] != task["tool"]:
        label = "wrong_tool"
    elif _norm_args(first["arguments"]) != _norm_args(task["arguments"]):
        label = "wrong_argument"
    else:
        label = "correct"
    accent_only = label == "wrong_argument" and _norm_args(first["arguments"], _strip_accents) == _norm_args(
        task["arguments"], _strip_accents)
    return {"label": label, "expected": expected, "actual": actual, "malformed": malformed, "accent_only": accent_only}
