"""
Merge the Indian Nutrient Databank (INDB) recipes into nutrition.csv.

INDB: ~1,014 common Indian recipes with nutrients per 100 g, built on IFCT 2017.
  Vijayakumar et al. (2024), Current Developments in Nutrition.
  https://github.com/lindsayjaacks/Indian-Nutrient-Databank-INDB-

Usage (one-off; the result is already committed in nutrition.csv):
    pip install openpyxl
    python import_indb.py                 # downloads INDB.xlsx from GitHub
    python import_indb.py path/to/INDB.xlsx

Rules:
  - Hand-curated rows (source = curated) always win: INDB rows whose name clashes are skipped,
    and INDB aliases that clash with an existing name/alias are dropped.
  - Recipes above MAX_FAT g fat / 100 g are skipped: in INDB these are almost all deep-fried
    items where the full frying oil was counted (e.g. poori ~740 kcal / 100 g), which is unrealistic.
  - piece_g comes from INDB's serving size when the serving is a countable item (roti, idli, vada...).
"""
import itertools
import re
import sys

import pandas as pd

URL = "https://raw.githubusercontent.com/lindsayjaacks/Indian-Nutrient-Databank-INDB-/main/INDB.xlsx"
CSV = "nutrition.csv"
MAX_FAT = 35  # g per 100 g
COUNTABLE = {
    "piece", "roti", "chapati", "naan", "parantha", "poori", "bhatura", "dosa", "idli", "vada", "samosa",
    "egg", "biscuit", "cookie", "slice", "large slice", "ladoo", "burfi", "cutlet", "tikki", "kabab", "kebab",
    "pakora", "kachori", "cheela", "uttapam", "pancake", "sandwich", "triangle", "toasted triangle", "patty",
    "kofta", "thepla", "khakhra", "appam", "gulab jamun", "bonda", "roll", "spring roll", "kaathi roll",
    "bun", "bread roll", "dhokla", "muthia", "square", "tart", "pastry", "puff", "gunjia", "omelette",
    "pesarattu", "toast", "burger",
}


def variants(text: str) -> list[str]:
    """'Suji/Rava dosa' -> ['suji dosa', 'rava dosa'] (each slash-word expands)."""
    words = [w.split("/") for w in text.lower().replace(",", " ").split()]
    return [" ".join(p) for p in itertools.product(*words)]


def names_for(food_name: str) -> list[str]:
    """Canonical name first, then aliases from slashes and (brackets)."""
    main = re.sub(r"\(.*?\)", "", food_name).strip()
    inner = re.findall(r"\((.*?)\)", food_name)
    out = variants(main) + [v for part in inner for v in variants(part)]
    return list(dict.fromkeys(n.strip() for n in out if n.strip()))  # dedupe, keep order


DESCRIPTORS = {"toasted", "vegetarian", "steamed", "stirred", "dry", "wet", "grilled", "thin"}


def is_real_alias(name: str) -> bool:
    """Skip bracket notes that describe rather than name a dish: '(dry)', '(with chicken)'."""
    return name not in DESCRIPTORS and name.split()[0] not in {"with", "without"}


def main(src: str = URL) -> None:
    core = pd.read_csv(CSV, dtype={"aliases": str}).fillna({"aliases": ""})
    if "source" not in core:
        core["source"] = "curated"
    core = core[core["source"] != "INDB"]  # re-runnable: rebuild INDB rows from scratch
    taken = set(core["food"].str.lower())
    taken |= {a for s in core["aliases"] for a in s.split("|") if a}

    indb = pd.read_excel(src)
    rows, skipped_fat = [], 0
    for r in indb.to_dict("records"):
        if pd.isna(r["energy_kcal"]) or r["energy_kcal"] <= 0:
            continue
        if r["fat_g"] > MAX_FAT:
            skipped_fat += 1
            continue
        names = names_for(str(r["food_name"]))
        if not names or names[0] in taken:
            continue  # curated (or earlier INDB) row already covers it
        aliases = [n for n in names[1:] if n not in taken and is_real_alias(n)]
        taken |= {names[0], *aliases}
        unit = str(r["servings_unit"]).strip().lower()
        serving_g = r["unit_serving_energy_kcal"] / r["energy_kcal"] * 100
        rows.append({
            "food": names[0], "aliases": "|".join(aliases),
            "piece_g": round(serving_g) if unit in COUNTABLE and serving_g > 0 else None,
            "kcal": round(r["energy_kcal"], 1), "protein": round(r["protein_g"], 1),
            "carbs": round(r["carb_g"], 1), "fat": round(r["fat_g"], 1), "source": "INDB",
        })
    out = pd.concat([core, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(CSV, index=False)
    print(f"{len(core)} curated + {len(rows)} INDB rows written to {CSV} "
          f"({skipped_fat} skipped for > {MAX_FAT} g fat/100 g).")


if __name__ == "__main__":
    main(*sys.argv[1:])
