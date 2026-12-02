"""Tests for tracker.py. Ollama is mocked, so these run without any model."""
import json
import os
import sys
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tracker  # noqa: E402

FOODS = tracker.load_foods()


def fake_ollama(monkeypatch, reply: dict | str, installed=("qwen2.5:7b",)):
    """Make ollama.list/chat return canned data; records the last chat kwargs."""
    calls = {}
    monkeypatch.setattr(tracker, "PROVIDER", "ollama")
    monkeypatch.setattr(tracker.ollama, "list", lambda: SimpleNamespace(
        models=[SimpleNamespace(model=m) for m in installed]))

    def chat(**kwargs):
        calls.update(kwargs)
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return SimpleNamespace(message=SimpleNamespace(content=content))

    monkeypatch.setattr(tracker.ollama, "chat", chat)
    return calls


# ---------- nutrition table ----------
def test_table_is_sane():
    assert len(FOODS) >= 800
    assert FOODS.index.is_unique
    assert (FOODS[tracker.MACROS] >= 0).all().all()
    assert (FOODS["fat"] <= 100).all() and (FOODS.loc[FOODS["source"] == "INDB", "fat"] <= 35).all()
    # every name and alias points to exactly one food
    names = list(FOODS.index) + [a for s in FOODS["aliases"] for a in s.split("|") if a]
    assert len(names) == len(set(names))


def test_core_foods_used_in_prompts():
    core = tracker.core_foods(FOODS)
    assert "roti" in core and "onion" in core and len(core) < 100
    assert "pav bhaji" not in core  # INDB recipe: matchable, but not listed in prompts
    assert "pav bhaji" not in tracker._food_list(FOODS)


# ---------- matching ----------
@pytest.mark.parametrize("name,expected", [
    ("roti", "roti"), ("Rotis", "roti"), ("chapathi", "roti"),
    ("chaas", "buttermilk"), ("dahi", "curd"), ("dal", "dal"),
    ("paneer curry", "paneer curry"), ("panner curry", "paneer curry"),
    ("idlis", "idli"), ("mangoes", "mango"), ("rice", "white rice"),
    # INDB recipes and the extra everyday foods
    ("dal makhani", "dal makhani"), ("pav bhaji", "pav bhaji"), ("rava dosa", "semolina dosa"),
    ("Pickles", "pickle"), ("Green Chilies", "green chilli"), ("Lime", "lemon"), ("Aloo Tikki", "aloo tikki"),
])
def test_match_food(name, expected):
    assert tracker.match_food(name, FOODS) == expected


@pytest.mark.parametrize("name", ["sushi", "tacos", "cornflakes"])
def test_match_food_unknown(name):
    assert tracker.match_food(name, FOODS) is None


# ---------- unit conversion ----------
def test_to_grams():
    assert tracker.to_grams(2, "bowl", None) == 300
    assert tracker.to_grams(1, "glass", None) == 250
    assert tracker.to_grams(3, "tsp", None) == 15
    assert tracker.to_grams(2, "piece", 40) == 80
    assert tracker.to_grams(1, "piece", float("nan")) is None


# ---------- macro maths ----------
def test_macros_for_roti():
    m = tracker.macros_for("roti", 2, "piece", FOODS)  # 2 x 40 g at 264 kcal/100 g
    assert m["grams"] == 80
    assert m["kcal"] == pytest.approx(211.2, abs=0.1)
    assert m["protein"] == pytest.approx(7.0, abs=0.1)


def test_compute_rows_and_totals():
    items = pd.DataFrame([
        {"food": "roti", "quantity": 2, "unit": "piece"},
        {"food": "dal", "quantity": 1, "unit": "bowl"},
        {"food": "white rice", "quantity": 1, "unit": "piece"},  # rice has no piece_g
        {"food": None, "quantity": None, "unit": None},           # blank editor row
    ])
    rows, problems = tracker.compute_rows(items, FOODS)
    assert list(rows["food"]) == ["roti", "dal"]
    assert len(problems) == 1 and "white rice" in problems[0]
    t = tracker.totals(rows)
    assert t["kcal"] == pytest.approx(211.2 + 174.0, abs=0.2)


# ---------- text parsing (mocked LLM) ----------
def test_parse_and_split(monkeypatch):
    calls = fake_ollama(monkeypatch, {"items": [
        {"food": "rotis", "quantity": 2, "unit": "piece"},
        {"food": "dal", "quantity": 1, "unit": "bowl"},
        {"food": "chaas", "quantity": 1, "unit": "glass"},
        {"food": "sushi", "quantity": 1, "unit": "piece"},
    ]})
    items = tracker.parse_meal_text("2 roti aur dal, chaas and sushi", FOODS)
    assert calls["options"]["temperature"] == 0
    assert calls["format"]["title"] == "MealParse"
    table, unmatched = tracker.split_matched(items, FOODS)
    assert list(table["food"]) == ["roti", "dal", "buttermilk"]
    assert unmatched == ["sushi"]


def test_bad_unit_rejected(monkeypatch):
    fake_ollama(monkeypatch, {"items": [{"food": "roti", "quantity": 2, "unit": "handful"}]})
    with pytest.raises(Exception):
        tracker.parse_meal_text("2 roti", FOODS)


def test_model_fallback_and_missing(monkeypatch):
    fake_ollama(monkeypatch, {"items": []}, installed=("llama3.2:3b",))
    assert tracker.pick_model(tracker.TEXT_MODELS) == "llama3.2:3b"
    fake_ollama(monkeypatch, {"items": []}, installed=())
    with pytest.raises(tracker.OllamaError, match="ollama pull"):
        tracker.pick_model(tracker.TEXT_MODELS)


def test_ollama_not_running(monkeypatch):
    def down():
        raise ConnectionError("refused")
    monkeypatch.setattr(tracker.ollama, "list", down)
    with pytest.raises(tracker.OllamaError, match="ollama serve"):
        tracker.pick_model(tracker.TEXT_MODELS)


# ---------- Gemini provider (mocked) ----------
def fake_gemini(monkeypatch, reply: dict | str | Exception, key="test-key"):
    calls = {}
    monkeypatch.setattr(tracker, "PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", key)

    class FakeModels:
        def generate_content(self, **kwargs):
            calls.update(kwargs)
            if isinstance(reply, Exception):
                raise reply
            return SimpleNamespace(text=reply if isinstance(reply, str) else json.dumps(reply))

    monkeypatch.setattr(tracker.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    return calls


def test_gemini_parse(monkeypatch):
    calls = fake_gemini(monkeypatch, {"items": [{"food": "roti", "quantity": 2, "unit": "piece"}]})
    items = tracker.parse_meal_text("2 roti", FOODS)
    assert items[0].food == "roti"
    assert calls["config"].temperature == 0
    assert calls["config"].response_json_schema["title"] == "MealParse"
    assert "Hinglish" in calls["config"].system_instruction and calls["contents"] == ["2 roti"]


def test_gemini_photo_sends_image(monkeypatch):
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.new("RGB", (50, 50)).save(buf, format="PNG")
    calls = fake_gemini(monkeypatch, {"items": [{"food": "idli", "quantity": 3, "unit": "piece", "confidence": 0.9}]})
    tracker.analyze_photo(buf.getvalue(), "", FOODS)
    assert calls["contents"][1].inline_data.mime_type == "image/jpeg"


def test_gemini_errors(monkeypatch):
    fake_gemini(monkeypatch, "", key="")
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(tracker.AIError, match=".env"):
        tracker.weekly_summary({})
    fake_gemini(monkeypatch, tracker.genai_errors.ClientError(429, {"error": {"message": "quota"}}))
    with pytest.raises(tracker.AIError, match="limit"):
        tracker.weekly_summary({})
    fake_gemini(monkeypatch, tracker.genai_errors.ClientError(400, {"error": {"message": "API key not valid"}}))
    with pytest.raises(tracker.AIError, match="rejected the API key"):
        tracker.weekly_summary({})


def test_load_env(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("# comment\nFOO_TEST_KEY=abc123\nEMPTY_TEST=\n", encoding="utf-8")
    monkeypatch.delenv("FOO_TEST_KEY", raising=False)
    tracker.load_env(tmp_path / ".env")
    assert os.environ["FOO_TEST_KEY"] == "abc123"
    monkeypatch.delenv("FOO_TEST_KEY")


# ---------- database ----------
def test_db_roundtrip(tmp_path):
    con = tracker.connect(tmp_path / "t.db")
    rows, _ = tracker.compute_rows(pd.DataFrame([{"food": "egg", "quantity": 2, "unit": "piece"}]), FOODS)
    day = date(2026, 1, 5)
    tracker.save_entries(con, rows, "text", datetime(2026, 1, 5, 8, 30))
    logs = tracker.get_logs(con, day, day)
    assert len(logs) == 1 and logs.loc[0, "kcal"] == 155.0 and logs.loc[0, "source"] == "text"
    tracker.delete_day(con, day)
    assert tracker.get_logs(con, day, day).empty


# ---------- weekly stats + summary ----------
def test_week_stats_and_summary(tmp_path, monkeypatch):
    con = tracker.connect(tmp_path / "t.db")
    egg, _ = tracker.compute_rows(pd.DataFrame([{"food": "egg", "quantity": 2, "unit": "piece"}]), FOODS)
    rice, _ = tracker.compute_rows(pd.DataFrame([{"food": "white rice", "quantity": 10, "unit": "bowl"}]), FOODS)
    tracker.save_entries(con, egg, "text", datetime(2026, 1, 1, 8))     # 155 kcal
    tracker.save_entries(con, rice, "text", datetime(2026, 1, 2, 13))   # 1950 kcal
    end = date(2026, 1, 7)
    stats = tracker.week_stats(tracker.get_logs(con, date(2026, 1, 1), end), tracker.DEFAULT_TARGETS, end)
    assert stats["days_logged"] == 2
    assert stats["days_on_target"]["kcal"] == 1
    assert stats["best_day_closest_to_kcal_target"] == "2026-01-02"
    assert stats["worst_day_furthest_from_kcal_target"] == "2026-01-01"
    assert stats["percent_of_week_by_time_of_day"]["lunch (11am-4pm)"]["kcal"] > 90
    json.dumps(stats)  # must be serialisable for the LLM + DB

    calls = fake_ollama(monkeypatch, "Great week!")
    text = tracker.weekly_summary(stats)
    assert text == "Great week!" and "1950" in calls["messages"][1]["content"]
    tracker.save_summary(con, stats, text)
    assert tracker.list_summaries(con).loc[0, "summary"] == "Great week!"


def test_week_stats_empty():
    assert tracker.week_stats(pd.DataFrame(), tracker.DEFAULT_TARGETS, date.today()) is None


# ---------- suggestions ----------
def test_suggestions_scored_from_table(monkeypatch):
    calls = fake_ollama(monkeypatch, {"options": [
        {"name": "Light", "description": "dal rice", "items": [
            {"food": "dal", "quantity": 1, "unit": "bowl"},
            {"food": "white rice", "quantity": 1, "unit": "bowl"}]},
        {"name": "Huge", "description": "lots of parathas", "items": [
            {"food": "paratha", "quantity": 6, "unit": "piece"}]},
    ]})
    left = {"kcal": 500, "protein": 30, "carbs": 60, "fat": 20}
    opts = tracker.suggest_meals(left, "veg, lunch", FOODS)
    assert "dal" in calls["format"]["$defs"]["FoodItem"]["properties"]["food"]["enum"]
    light, huge = opts
    assert light["totals"]["kcal"] == pytest.approx(174 + 195, abs=0.2)  # from the table, not the LLM
    assert not light["overshoot"]
    assert huge["overshoot"]  # 6 x 80 g paratha = 1565 kcal > 575


def test_allowed_foods():
    veg = tracker.allowed_foods(FOODS, "Vegetarian", "bhindi, dahi")
    assert "dal" in veg and "egg" not in veg and "chicken curry" not in veg
    assert "bhindi" not in veg and "curd" not in veg
    egg = tracker.allowed_foods(FOODS, "Eggetarian", "")
    assert "omelette" in egg and "fish curry" not in egg
    assert tracker.allowed_foods(FOODS, "Non-vegetarian", "") == tracker.core_foods(FOODS)


# ---------- photo ----------
def test_shrink_image():
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.new("RGB", (3000, 2000), "orange").save(buf, format="PNG")
    out = Image.open(io.BytesIO(tracker.shrink_image(buf.getvalue())))
    assert max(out.size) == 1024 and out.format == "JPEG"


def test_analyze_photo(monkeypatch):
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.new("RGB", (50, 50)).save(buf, format="PNG")
    calls = fake_ollama(monkeypatch, {"items": [
        {"food": "idli", "quantity": 3, "unit": "piece", "confidence": 0.9}]},
        installed=("gemma3:4b",))
    items = tracker.analyze_photo(buf.getvalue(), "south indian breakfast", FOODS)
    assert calls["model"] == "gemma3:4b"
    assert "south indian breakfast" in calls["messages"][0]["content"]
    assert items[0].confidence == 0.9


def test_gemini_falls_back_when_model_busy(monkeypatch):
    """First model overloaded (503) -> the next model in GEMINI_MODELS answers."""
    tried = []
    monkeypatch.setattr(tracker, "PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    class FakeModels:
        def generate_content(self, model, **kwargs):
            tried.append(model)
            if len(tried) == 1:
                raise tracker.genai_errors.ServerError(503, {"error": {"message": "high demand"}})
            return SimpleNamespace(text="ok")

    monkeypatch.setattr(tracker.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    assert tracker.weekly_summary({}) == "ok"
    assert tried == tracker.GEMINI_MODELS[:2]
