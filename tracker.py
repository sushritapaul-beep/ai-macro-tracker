"""
Core logic for the AI Macro Tracker.

Principle: "AI understands, data calculates."
  - The local LLM only turns words/photos into (food, quantity, unit).
  - Every calorie/macro number comes from nutrition.csv via the maths below.
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal

import httpx
import ollama
import pandas as pd
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from PIL import Image
from pydantic import BaseModel, Field
from rapidfuzz import fuzz, process

HERE = Path(__file__).parent
NUTRITION_CSV = HERE / "nutrition.csv"
DB_PATH = HERE / "macros.db"


def load_env(path: Path = HERE / ".env") -> None:
    """Read KEY=VALUE lines from .env into the environment (real env vars win)."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env()

# Gemini (cloud, free tier) if a key is set, otherwise Ollama (local). Override with AI_PROVIDER.
# Lite = fast and has the most free-tier capacity; the next ones are tried if it's busy or retired.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_MODELS = list(dict.fromkeys([GEMINI_MODEL, "gemini-3.1-flash-lite", "gemini-3.8-flash"]))
PROVIDER = os.getenv("AI_PROVIDER") or ("gemini" if os.getenv("GEMINI_API_KEY") else "ollama")

# Ollama models: env var first, then a smaller fallback if the first isn't pulled.
TEXT_MODELS = [os.getenv("TEXT_MODEL", "qwen2.5:7b"), "llama3.2:3b"]
VISION_MODELS = [os.getenv("VISION_MODEL", "qwen2.5vl:7b"), "gemma3:4b"]

MACROS = ["kcal", "protein", "carbs", "fat"]
DEFAULT_TARGETS = {"kcal": 2000, "protein": 90, "carbs": 250, "fat": 65}

# Standard serving sizes in grams. "piece" uses the food's own piece_g.
UNIT_GRAMS = {"bowl": 150, "plate": 200, "cup": 200, "glass": 250,
              "tbsp": 15, "tsp": 5, "g": 1, "ml": 1}
Unit = Literal["piece", "bowl", "plate", "cup", "glass", "tbsp", "tsp", "g", "ml"]
UNITS = list(Unit.__args__)


# ---------------------------------------------------------------------------
# Pydantic schemas: these become the JSON schema we pass to Ollama `format=`,
# so the model is forced to answer in exactly this shape.
# ---------------------------------------------------------------------------
class FoodItem(BaseModel):
    food: str
    quantity: float = Field(gt=0)
    unit: Unit


class MealParse(BaseModel):
    items: list[FoodItem]


class PhotoItem(FoodItem):
    confidence: float = Field(ge=0, le=1)


class PhotoParse(BaseModel):
    items: list[PhotoItem]


class MealOption(BaseModel):
    name: str
    description: str
    items: list[FoodItem]


class MealSuggestions(BaseModel):
    options: list[MealOption]


# ---------------------------------------------------------------------------
# Nutrition table + fuzzy matching
# ---------------------------------------------------------------------------
def load_foods(path: Path = NUTRITION_CSV) -> pd.DataFrame:
    """Load nutrition.csv, indexed by canonical food name."""
    df = pd.read_csv(path, dtype={"aliases": str}).fillna({"aliases": ""})
    if "source" not in df:
        df["source"] = "curated"
    df["food"] = df["food"].str.strip().str.lower()
    return df.set_index("food")


def core_foods(foods: pd.DataFrame) -> list[str]:
    """The hand-curated everyday foods. Prompts list only these (the full table, with ~900
    INDB recipes, is too long for small local models); matching still uses the full table."""
    return list(foods.index[foods["source"] == "curated"])


def _alias_map(foods: pd.DataFrame) -> dict[str, str]:
    """Every name and alias (lower-case) -> canonical food name."""
    names = {f: f for f in foods.index}
    for food, aliases in foods["aliases"].items():
        for a in aliases.split("|"):
            if a.strip():
                names[a.strip().lower()] = food
    return names


def match_food(name: str, foods: pd.DataFrame, cutoff: float = 80) -> str | None:
    """Map a free-text food name to a row in the table, or None if no good match."""
    names = _alias_map(foods)
    key = name.strip().lower()
    # 1) exact name/alias, also trying simple plurals ("rotis", "idlis", "mangoes")
    for candidate in (key, key.removesuffix("es"), key.removesuffix("s")):
        if candidate in names:
            return names[candidate]
    # 2) fuzzy match for typos like "chapathi" or "panner curry"
    best = process.extractOne(key, names.keys(), scorer=fuzz.ratio, score_cutoff=cutoff)
    return names[best[0]] if best else None


# ---------------------------------------------------------------------------
# Unit conversion + macro maths (the only place numbers are produced)
# ---------------------------------------------------------------------------
def to_grams(quantity: float, unit: str, piece_g: float | None) -> float | None:
    """Convert a quantity to grams. Returns None for 'piece' on non-countable foods."""
    if unit == "piece":
        if piece_g is None or pd.isna(piece_g):
            return None
        return quantity * piece_g
    return quantity * UNIT_GRAMS[unit]


def macros_for(food: str, quantity: float, unit: str, foods: pd.DataFrame) -> dict | None:
    """Grams + macros for one item, from the table. None if it can't be converted."""
    row = foods.loc[food]
    grams = to_grams(quantity, unit, row["piece_g"])
    if grams is None:
        return None
    factor = grams / 100
    return {"grams": round(grams, 1),
            **{m: round(float(row[m]) * factor, 1) for m in MACROS}}


def compute_rows(items: pd.DataFrame, foods: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Add grams + macros to a (food, quantity, unit) table.
    Returns (rows that could be calculated, list of problem messages)."""
    rows, problems = [], []
    for item in items.to_dict("records"):
        food, qty, unit = item.get("food"), item.get("quantity"), item.get("unit")
        if not food or not unit or qty is None or pd.isna(qty) or qty <= 0:
            continue  # half-filled row in the editor, skip quietly
        m = macros_for(food, float(qty), unit, foods)
        if m is None:
            problems.append(f"'{food}' can't be measured in pieces, pick bowl/g/etc.")
            continue
        rows.append({"food": food, "quantity": float(qty), "unit": unit, **m})
    return pd.DataFrame(rows, columns=["food", "quantity", "unit", "grams", *MACROS]), problems


def totals(rows: pd.DataFrame) -> dict:
    return {m: round(float(rows[m].sum()), 1) if len(rows) else 0.0 for m in MACROS}


# ---------------------------------------------------------------------------
# AI helpers (Gemini or Ollama, same inputs and outputs)
# ---------------------------------------------------------------------------
class AIError(Exception):
    """Friendly error message meant to be shown to the user as-is."""


OllamaError = AIError  # old name, kept for compatibility


def model_label() -> str:
    """Short description of which AI is in use, for the UI."""
    if PROVIDER == "gemini":
        return f"Gemini `{GEMINI_MODEL}` (cloud)"
    return f"Ollama `{TEXT_MODELS[0]}` / `{VISION_MODELS[0]}` (local)"


def pick_model(candidates: list[str]) -> str:
    """Return the first candidate model that is pulled locally."""
    try:
        installed = {m.model for m in ollama.list().models}
    except (ConnectionError, httpx.HTTPError) as e:
        raise OllamaError("Can't reach Ollama. Open the Ollama app or run `ollama serve`, then retry.") from e
    # "llama3.2:3b" may be listed as-is; a bare name like "gemma3" is listed as "gemma3:latest"
    installed |= {m.removesuffix(":latest") for m in installed}
    for name in candidates:
        if name in installed:
            return name
    raise OllamaError(f"Model not found. Run: `ollama pull {candidates[0]}` "
                      f"(or the smaller `ollama pull {candidates[-1]}`).")


def _gemini_chat(messages: list[dict], schema: dict | None) -> str:
    """Same as _chat, but through the Gemini API (key from GEMINI_API_KEY / .env)."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise AIError("No Gemini key found. Paste it after GEMINI_API_KEY= in the .env file, then restart.")
    system = "\n".join(m["content"] for m in messages if m["role"] == "system") or None
    parts = []
    for m in messages:
        if m["role"] == "user":
            parts.append(m["content"])
            parts += [genai_types.Part.from_bytes(data=img, mime_type="image/jpeg") for img in m.get("images", [])]
    config = genai_types.GenerateContentConfig(
        temperature=0, system_instruction=system,
        response_mime_type="application/json" if schema else None, response_json_schema=schema)
    client = genai.Client(api_key=key)  # keep a reference: an unreferenced client closes itself
    for model in GEMINI_MODELS:
        try:
            resp = client.models.generate_content(model=model, contents=parts, config=config)
        except genai_errors.APIError as e:
            if e.code in (404, 503) and model != GEMINI_MODELS[-1]:
                continue  # retired or overloaded: try the next model
            if e.code == 429:
                raise AIError("Gemini free-tier limit reached. Wait a minute (or until tomorrow for the daily limit).") from e
            if e.code in (400, 401, 403) and "key" in str(e).lower():
                raise AIError("Gemini rejected the API key. Check GEMINI_API_KEY in the .env file.") from e
            if e.code == 404:
                raise AIError(f"Gemini model `{model}` not found. Set GEMINI_MODEL in .env.") from e
            if e.code == 503:
                raise AIError("Gemini is overloaded right now. Please try again in a minute.") from e
            raise AIError(f"Gemini error: {e.message}") from e
        except (ConnectionError, httpx.HTTPError) as e:
            raise AIError("Can't reach Gemini. Check your internet connection.") from e
        if not resp.text:
            raise AIError("Gemini returned an empty answer (possibly blocked). Try again or rephrase.")
        return resp.text


def _chat(models: list[str], messages: list[dict], schema: dict | None = None) -> str:
    """One chat call at temperature 0. Returns the raw text of the reply."""
    if PROVIDER == "gemini":
        return _gemini_chat(messages, schema)
    model = pick_model(models)
    try:
        resp = ollama.chat(model=model, messages=messages, format=schema,
                           options={"temperature": 0})
    except ollama.ResponseError as e:
        if e.status_code == 404:
            raise OllamaError(f"Model not found. Run: `ollama pull {model}`") from e
        raise OllamaError(f"Ollama error: {e.error}") from e
    except (ConnectionError, httpx.HTTPError) as e:
        raise OllamaError("Lost connection to Ollama. Is it still running?") from e
    return resp.message.content


def _food_list(foods: pd.DataFrame) -> str:
    return ", ".join(core_foods(foods))


# ---------------------------------------------------------------------------
# Feature 2: text -> items
# ---------------------------------------------------------------------------
PARSE_PROMPT = """You extract the foods from a meal description.
The user may write in English or Hinglish ("aur" = and, "ek" = 1, "do" = 2, "teen" = 3,
"katori" = bowl, "gilas" = glass, "chamach" = tbsp).
For each food give: food (short common name), quantity (a number) and unit.
Use unit "piece" for countable things (roti, egg, idli, fruit, samosa).
If no amount is given, assume 1 of the most natural unit.
Prefer these known food names when they fit: {foods}.
Do NOT output calories or any nutrition numbers."""


def parse_meal_text(text: str, foods: pd.DataFrame) -> list[FoodItem]:
    reply = _chat(TEXT_MODELS, [
        {"role": "system", "content": PARSE_PROMPT.format(foods=_food_list(foods))},
        {"role": "user", "content": text},
    ], schema=MealParse.model_json_schema())
    return MealParse.model_validate_json(reply).items


def split_matched(items: list[FoodItem], foods: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Fuzzy-match parsed items. Returns (editor table of matched items, unmatched names)."""
    rows, unmatched = [], []
    for it in items:
        food = match_food(it.food, foods)
        if food is None:
            unmatched.append(it.food)
        else:
            rows.append({"food": food, **it.model_dump(exclude={"food"})})
    return pd.DataFrame(rows), unmatched


# ---------------------------------------------------------------------------
# Feature 6: photo -> items
# ---------------------------------------------------------------------------
PHOTO_PROMPT = """Look at this meal photo and list every dish or food you can see.
For each give: food, quantity, unit and confidence (0 to 1, how sure you are of the dish).
Use these food names whenever they fit: {foods}.
Serving guide: bowl = 150 g katori, plate = 200 g, cup = 200 ml, glass = 250 ml,
tbsp = 15 g, tsp = 5 g. Use "piece" for countable items (roti, idli, egg, fruit).
Estimate the amount visible on the plate. Do NOT output calories or nutrition numbers."""


def shrink_image(data: bytes, max_px: int = 1024) -> bytes:
    """Downscale so the longest side is <= max_px and re-encode as JPEG."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((max_px, max_px))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=90)
    return out.getvalue()


def analyze_photo(data: bytes, hint: str, foods: pd.DataFrame) -> list[PhotoItem]:
    prompt = PHOTO_PROMPT.format(foods=_food_list(foods))
    if hint.strip():
        prompt += f"\nHint from the user: {hint.strip()}"
    reply = _chat(VISION_MODELS, [
        {"role": "user", "content": prompt, "images": [shrink_image(data)]},
    ], schema=PhotoParse.model_json_schema())
    return PhotoParse.model_validate_json(reply).items


# ---------------------------------------------------------------------------
# Feature 3: SQLite storage
# ---------------------------------------------------------------------------
def connect(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(db_path)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL, day TEXT NOT NULL, source TEXT NOT NULL,
            food TEXT NOT NULL, quantity REAL, unit TEXT, grams REAL,
            kcal REAL, protein REAL, carbs REAL, fat REAL);
        CREATE INDEX IF NOT EXISTS idx_logs_day ON logs(day);
        CREATE TABLE IF NOT EXISTS summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL, start_day TEXT, end_day TEXT,
            stats_json TEXT, summary TEXT);
    """)
    return con


def save_entries(con, rows: pd.DataFrame, source: str, when: datetime | None = None) -> int:
    """Store calculated rows (from compute_rows). Returns the number saved."""
    when = when or datetime.now()
    data = [(when.isoformat(timespec="seconds"), when.date().isoformat(), source,
             r["food"], r["quantity"], r["unit"], r["grams"],
             r["kcal"], r["protein"], r["carbs"], r["fat"])
            for r in rows.to_dict("records")]
    with con:
        con.executemany("INSERT INTO logs (timestamp, day, source, food, quantity, unit, grams,"
                        " kcal, protein, carbs, fat) VALUES (?,?,?,?,?,?,?,?,?,?,?)", data)
    return len(data)


def get_logs(con, start: date, end: date) -> pd.DataFrame:
    """All log rows from start to end (inclusive)."""
    return pd.read_sql_query("SELECT * FROM logs WHERE day BETWEEN ? AND ? ORDER BY timestamp",
                             con, params=(start.isoformat(), end.isoformat()))


def delete_day(con, day: date) -> None:
    with con:
        con.execute("DELETE FROM logs WHERE day = ?", (day.isoformat(),))


# ---------------------------------------------------------------------------
# Feature 4: weekly stats (pandas) + AI summary of ONLY those numbers
# ---------------------------------------------------------------------------
def _slot(hour: int) -> str:
    if hour < 11:
        return "breakfast (before 11am)"
    if hour < 16:
        return "lunch (11am-4pm)"
    if hour < 19:
        return "snacks (4-7pm)"
    return "dinner (after 7pm)"


def on_target(value: float, target: float, macro: str) -> bool:
    """kcal: within +-10%. protein: at least 90%. carbs/fat: no more than 110%."""
    if macro == "kcal":
        return 0.9 * target <= value <= 1.1 * target
    if macro == "protein":
        return value >= 0.9 * target
    return value <= 1.1 * target


def week_stats(logs: pd.DataFrame, targets: dict, end: date) -> dict | None:
    """Summary numbers for the 7 days ending on `end`. None if nothing was logged."""
    if logs.empty:
        return None
    daily = logs.groupby("day")[MACROS].sum().round(1)
    gap = (daily["kcal"] - targets["kcal"]).abs()
    by_slot = logs.assign(slot=pd.to_datetime(logs["timestamp"]).dt.hour.map(_slot)) \
                  .groupby("slot")[MACROS].sum()
    share = (by_slot / by_slot.sum() * 100).round(0)
    return {
        "period": f"{(end - timedelta(days=6)).isoformat()} to {end.isoformat()}",
        "days_logged": int(len(daily)),
        "targets": targets,
        "daily_totals": {d: {m: float(v) for m, v in r.items()} for d, r in daily.iterrows()},
        "daily_averages": {m: round(float(daily[m].mean()), 1) for m in MACROS},
        "days_on_target": {m: int(sum(on_target(v, targets[m], m) for v in daily[m])) for m in MACROS},
        "on_target_rules": on_target.__doc__,
        "best_day_closest_to_kcal_target": gap.idxmin(),
        "worst_day_furthest_from_kcal_target": gap.idxmax(),
        "percent_of_week_by_time_of_day": {s: {m: float(v) for m, v in r.items()}
                                           for s, r in share.iterrows()},
    }


SUMMARY_PROMPT = """You are a friendly nutrition-tracking assistant.
Below are statistics for the user's last 7 days, computed from their food log.
Write a short summary (under 180 words) with:
1. One or two sentences on how the week went overall.
2. 2-3 patterns you notice (bullet points).
3. 1-2 small, practical tips (bullet points).
Use ONLY the numbers provided. Do not invent or estimate any other numbers.
Be encouraging, not preachy. This is not medical advice."""


def weekly_summary(stats: dict) -> str:
    return _chat(TEXT_MODELS, [
        {"role": "system", "content": SUMMARY_PROMPT},
        {"role": "user", "content": json.dumps(stats, indent=1)},
    ])


def save_summary(con, stats: dict, summary: str) -> None:
    start, end = stats["period"].split(" to ")
    with con:
        con.execute("INSERT INTO summaries (created_at, start_day, end_day, stats_json, summary)"
                    " VALUES (?,?,?,?,?)", (datetime.now().isoformat(timespec="seconds"),
                                            start, end, json.dumps(stats), summary))


def list_summaries(con) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM summaries ORDER BY id DESC", con)


# ---------------------------------------------------------------------------
# Feature 5: meal suggestions (LLM picks foods, table computes macros)
# ---------------------------------------------------------------------------
SUGGEST_PROMPT = """You suggest simple Indian meals.
Use ONLY foods from this list (exact names): {foods}.
Serving units: piece, bowl (150 g), plate (200 g), cup (200 ml), glass (250 ml), tbsp, tsp, g, ml.
Give 3 different meal options that fit the remaining budget and preferences below.
Do NOT output calories or nutrition numbers; they will be calculated separately."""


def remaining(targets: dict, eaten: dict) -> dict:
    return {m: round(targets[m] - eaten[m], 1) for m in MACROS}


MEAT = {"chicken curry", "butter chicken", "grilled chicken", "fish curry", "chicken biryani"}
EGGS = {"egg", "omelette", "egg bhurji"}


def allowed_foods(foods: pd.DataFrame, diet: str, dislikes: str) -> list[str]:
    """Foods the suggester may use, given diet ('Vegetarian'/'Eggetarian'/...) and dislikes."""
    banned = {match_food(d, foods) for d in dislikes.split(",") if d.strip()}
    if diet == "Vegetarian":
        banned |= MEAT | EGGS
    elif diet == "Eggetarian":
        banned |= MEAT
    return [f for f in core_foods(foods) if f not in banned]


def suggest_meals(left: dict, prefs: str, foods: pd.DataFrame, allowed: list[str] | None = None) -> list[dict]:
    """Ask for options, then recompute real macros from the table.
    Each result: {name, description, rows, totals, kcal_pct, overshoot, skipped}."""
    allowed = allowed or list(foods.index)
    schema = MealSuggestions.model_json_schema()
    schema["$defs"]["FoodItem"]["properties"]["food"]["enum"] = allowed  # model can only pick these
    reply = _chat(TEXT_MODELS, [
        {"role": "system", "content": SUGGEST_PROMPT.format(foods=", ".join(allowed))},
        {"role": "user", "content": f"Remaining today: {left['kcal']:.0f} kcal, {left['protein']:.0f} g protein, "
                                    f"{left['carbs']:.0f} g carbs, {left['fat']:.0f} g fat.\n"
                                    f"Preferences: {prefs}"},
    ], schema=schema)
    return [score_option(o, left, foods) for o in MealSuggestions.model_validate_json(reply).options]


def score_option(option: MealOption, left: dict, foods: pd.DataFrame) -> dict:
    """Real macros for one suggested option + how it fits what's left today."""
    items, skipped = split_matched(option.items, foods)
    rows, problems = compute_rows(items, foods) if len(items) else (pd.DataFrame(), [])
    t = totals(rows)
    budget = max(left["kcal"], 1)
    return {"name": option.name, "description": option.description, "rows": rows, "totals": t,
            "kcal_pct": round(t["kcal"] / budget * 100),
            "overshoot": t["kcal"] > 1.15 * left["kcal"],  # >15% over remaining calories
            "skipped": skipped + problems}
