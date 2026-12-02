# 🥗 AI Macro Tracker

Log Indian meals by **typing** ("2 roti aur ek katori dal") or by **photo**. An AI model works out
*what* you ate and *how much*; calories, protein, carbs and fat are then **calculated from a
nutrition table**, never guessed by the AI.

> **AI understands, data calculates.**

Built with Streamlit, Pydantic structured output, rapidfuzz and SQLite. The AI runs either on
**Google Gemini** (free tier, fast) or fully **offline on your laptop with Ollama** (free, private).

## Features

| Tab | What it does |
|---|---|
| 📊 **Dashboard** | Today's calories and macros vs. your targets as colour-coded cards with progress bars, a donut chart of where your calories come from, a date picker for past days, and the entries table. |
| ✍️ **Log Meal** | Type a meal in English or Hinglish. The AI returns `food, quantity, unit` as JSON, names are fuzzy-matched to the nutrition table, and unknown foods are flagged. Edit the result, preview the macros, then save. |
| 📷 **Meal Photo** | Upload a photo or use the webcam, with an optional hint. The AI lists the dishes with amounts and a confidence score, and you confirm them in the same editable table. |
| 💡 **Suggest a Meal** | Uses what's left of today's targets plus your diet (veg / eggetarian / non-veg), dislikes and meal type. The AI can only pick foods from the table (enforced by the JSON schema), real macros are recalculated, and options more than 15% over your remaining calories are hidden. |
| 📅 **Weekly Summary** | pandas computes the week's numbers (daily totals, averages, days on target, best/worst day, share by time of day). Only those numbers go to the AI, which writes a short, friendly summary with tips. Summaries are saved. |

Light and dark themes follow your system setting.

## Setup

You need **Python 3.10+**.

```bash
git clone https://github.com/<your-username>/ai-macro-tracker.git
cd ai-macro-tracker
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Then pick **one** AI option:

### Option A: Google Gemini (recommended: fast, free tier)

1. Get a free key at **https://aistudio.google.com** → *Get API key*.
2. Create a file called `.env` in the project folder containing:
   ```
   GEMINI_API_KEY=your-key-here
   ```
   `.env` is in `.gitignore`, so your key is never committed.

The app uses `gemini-3.5-flash-lite` by default and automatically falls back to another model if
one is busy. Change it with `GEMINI_MODEL=...` in `.env`.

> With Gemini, your meal text and photos are sent to Google (free-tier data may be used to
> improve Google's products), and an internet connection is needed.

### Option B: Ollama (offline, everything stays on your laptop)

1. Install Ollama from https://ollama.com/download and open it.
2. Download the models (one-time):
   ```bash
   ollama pull qwen2.5:7b      # text (~4.7 GB)    smaller: ollama pull llama3.2:3b
   ollama pull qwen2.5vl:7b    # photos (~6 GB)    smaller: ollama pull gemma3:4b
   ```
3. Leave `GEMINI_API_KEY` empty (or don't create `.env`). To use other models, set
   `TEXT_MODEL` / `VISION_MODEL` in `.env`, e.g. `TEXT_MODEL=gemma3:4b`.

Local models are slower (often 30-60 s per request on a laptop) but free and private.

### Run

```bash
streamlit run app.py
```

Open http://localhost:8501. Optional extras:

```bash
python seed_demo_data.py    # fills the 7 days before today with sample meals (demo the weekly summary)
pytest                      # runs the tests; the AI is mocked, so no key or models needed
```

## How it works

```
 you ──"2 roti aur dal"──►  AI (Gemini or Ollama) ──JSON {food, quantity, unit}──┐
 you ──📷 photo──────────►  AI vision model       ──JSON {+ confidence}─────────┤
                                                                                 ▼
                                        rapidfuzz name match ──► nutrition.csv (per 100 g)
                                                                                 │
                                        unit → grams → macros   (plain Python)   │
                                                                                 ▼
                                        ✏️ editable confirm table ──► SQLite (macros.db)
                                                                                 │
                     pandas weekly stats ──numbers only──► AI ──► summary text
                     remaining macros ──► AI picks foods from the table ──► macros recalculated
```

The AI never produces a number that gets saved: it only names foods and amounts, and you confirm
them before anything is stored.

**Serving sizes:** bowl 150 g · plate 200 g · cup 200 g · glass 250 g · tbsp 15 g · tsp 5 g ·
g/ml 1 · piece = the food's own `piece_g` (e.g. roti 40 g).

**"On target" rules:** calories within ±10%, protein ≥ 90% of target, carbs and fat ≤ 110%.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `tracker.py` | AI calls (Gemini / Ollama), Pydantic schemas, fuzzy matching, macro maths, SQLite |
| `nutrition.csv` | Nutrition table (per 100 g) with aliases and grams per piece |
| `import_indb.py` | Rebuilds the INDB part of `nutrition.csv` |
| `seed_demo_data.py` | Adds a week of sample meals |
| `tests/test_tracker.py` | pytest tests (AI calls mocked) |
| `.streamlit/config.toml` | Theme; app only reachable from your own computer |

Your food log is stored locally in `macros.db`, which is git-ignored.

## Nutrition data

`nutrition.csv` has **918 foods**, all per 100 g, from two sources (column `source`):

- **curated (67 everyday foods):** hand-entered approximate values based on IFCT 2017 (Indian Food
  Composition Tables, National Institute of Nutrition) and typical home recipes, with
  Hindi/Hinglish aliases and grams per piece. These win when names clash, and they're the only
  foods listed in AI prompts and used for meal suggestions (a short list works better with small
  models).
- **INDB (851 recipes):** the [Indian Nutrient Databank](https://github.com/lindsayjaacks/Indian-Nutrient-Databank-INDB-)
  (Vijayakumar et al., *Current Developments in Nutrition*, 2024), recipe values computed from
  IFCT 2017 ingredients. Used to match what you eat. Recipes above 35 g fat / 100 g were left out:
  in INDB these are mostly deep-fried items where all the frying oil was counted. Rebuild with
  `pip install openpyxl` then `python import_indb.py`.

Recipes vary a lot (oil, ghee, portion size), so all values are **estimates**. Verify them against
IFCT or your own recipes and edit the CSV; the app picks up changes on restart.

## Disclaimer

This app gives **estimates** for personal tracking only. It is **not medical or dietary advice**.
Talk to a doctor or registered dietitian before changing your diet.
