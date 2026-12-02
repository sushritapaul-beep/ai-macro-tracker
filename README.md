# 🥗 AI Macro Tracker (local, free)

Log meals by typing ("2 roti aur ek katori dal") or by photo. Local AI models running in
**Ollama** work out *what* you ate and *how much*; calories, protein, carbs and fat are then
**calculated from a nutrition table**, never guessed by the AI.

> **AI understands, data calculates.**

No paid APIs and no internet needed at runtime. Everything runs on your laptop.

## Setup

1. **Install Ollama:** https://ollama.com/download (then open the app, or run `ollama serve`).
2. **Pull the models** (one-time download):
   ```bash
   ollama pull qwen2.5:7b      # text model (~4.7 GB)   fallback: ollama pull llama3.2:3b
   ollama pull qwen2.5vl:7b    # vision model (~6 GB)   fallback: ollama pull gemma3:4b
   ```
   Want different models? Set `TEXT_MODEL` / `VISION_MODEL`, e.g. `set TEXT_MODEL=gemma3:4b` (Windows)
   or `export TEXT_MODEL=gemma3:4b` (macOS/Linux).
   **Or use Google Gemini (free tier, cloud, usually better results):** get a key at
   https://aistudio.google.com → *Get API key*, and paste it after `GEMINI_API_KEY=` in the `.env`
   file. When a key is set, the app uses Gemini; when it's empty, it uses Ollama. `.env` is in
   `.gitignore`, so the key never gets committed. Note that with Gemini your meal text and photos
   are sent to Google (free-tier data may be used to improve Google's products) and an internet
   connection is needed.
3. **Create a virtual environment and install dependencies** (Python 3.10+):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
4. **Run it:**
   ```bash
   streamlit run app.py
   ```
5. Optional demo data and tests:
   ```bash
   python seed_demo_data.py        # fills the 7 days before today with sample meals
   pytest                          # runs the tests (Ollama is mocked, so no models needed)
   ```

## Features

| Tab | What it does |
|---|---|
| 📊 Dashboard | Today's totals vs. sidebar targets (2000 kcal / 90 g P / 250 g C / 65 g F by default), progress bars, date picker for past days, entry table, "clear day". |
| ✍️ Log Meal | Type a meal in English or Hinglish. The LLM extracts `food, quantity, unit` as JSON, names are fuzzy-matched to the table, and unknown foods are shown as a warning. Edit in a table, preview the macros, then save. |
| 📷 Meal Photo | Upload a photo or use the webcam, with an optional hint. The vision model lists dishes with amounts and a confidence score, and you confirm them in the same editable table. |
| 💡 Suggest a Meal | Uses today's remaining macros plus diet/dislikes/meal type. The LLM can only pick foods from the table (enforced by the JSON schema), real macros are recomputed, and options more than 15% over remaining calories are hidden. "Log this" saves one. |
| 📅 Weekly Summary | pandas computes the week's stats (daily totals, averages, days on target, best/worst day, share by time of day). Only those numbers go to the LLM for a short friendly summary. Summaries are saved and can be viewed again later. |

**Serving sizes:** bowl 150 g · plate 200 g · cup 200 g · glass 250 g · tbsp 15 g · tsp 5 g ·
g/ml 1 · piece = the food's `piece_g` column.

**"On target" rules:** calories within ±10 %, protein ≥ 90 % of target, carbs and fat ≤ 110 %.

## Architecture

```
 you ──"2 roti aur dal"──►  Ollama text model  ──JSON {food, quantity, unit}──┐
 you ──📷 photo──────────►  Ollama vision model ──JSON {+ confidence}─────────┤
                                                                              ▼
                                      rapidfuzz match ──► nutrition.csv (per 100 g)
                                                                              │
                                      unit → grams → macros  (pure Python)    │
                                                                              ▼
                                      ✏️ editable confirm table ──► SQLite macros.db
                                                                              │
                     pandas weekly stats ──numbers only──► Ollama ──► summary text
                     remaining macros ──► Ollama picks foods ──► macros recomputed from table
```

Files:
- `nutrition.csv`: food data (per 100 g), aliases separated by `|`, grams per piece
- `tracker.py`: Pydantic schemas, Ollama calls, fuzzy matching, macro maths, SQLite
- `app.py`: Streamlit UI
- `seed_demo_data.py`: a week of sample logs
- `tests/test_tracker.py`: pytest tests (Ollama mocked)

## Nutrition data

`nutrition.csv` has ~920 foods, all per 100 g, from two sources (column `source`):

- **curated** (67 everyday foods): hand-entered, approximate values based loosely on IFCT 2017
  (Indian Food Composition Tables, NIN) and typical home recipes, with aliases (Hindi/Hinglish
  names) and grams per piece. These always win over INDB when names clash, and they're the only
  foods listed in AI prompts and used for meal suggestions (short list = better results from
  small models).
- **INDB** (~850 recipes): the [Indian Nutrient Databank](https://github.com/lindsayjaacks/Indian-Nutrient-Databank-INDB-)
  (Vijayakumar et al., *Current Developments in Nutrition*, 2024), recipe values computed from
  IFCT 2017 ingredients. Used for matching what you eat. Recipes with more than 35 g fat / 100 g
  were left out: in INDB these are mostly deep-fried items where all the frying oil was counted.
  Rebuild with `pip install openpyxl` then `python import_indb.py`.

Recipes vary a lot (oil, ghee, portion size), so all values are **estimates**. **Verify them**
against IFCT or your own recipes and edit the CSV; the app picks up changes on restart.

## Disclaimer

This app gives **estimates** for personal tracking only. It is **not medical or dietary advice**.
Talk to a doctor or registered dietitian before making changes to your diet.
