"""Fill the last 7 days (before today) with sample meals so the Weekly Summary can be demoed.
Usage:  python seed_demo_data.py          (adds demo logs)
        python seed_demo_data.py --reset  (clears those 7 days first)
"""
import random
import sys
from datetime import date, datetime, time, timedelta

import pandas as pd

import tracker

# (hour, [(food, quantity, unit), ...])
MEALS = {
    "breakfast": [(8, [("poha", 1, "plate"), ("tea", 1, "cup")]),
                  (9, [("idli", 3, "piece"), ("sambar", 1, "bowl"), ("coffee", 1, "cup")]),
                  (8, [("omelette", 2, "piece"), ("bread", 2, "piece"), ("tea", 1, "cup")]),
                  (9, [("aloo paratha", 2, "piece"), ("curd", 1, "bowl")])],
    "lunch": [(13, [("roti", 3, "piece"), ("dal", 1, "bowl"), ("mixed veg", 1, "bowl"), ("salad", 1, "bowl")]),
              (13, [("white rice", 1, "plate"), ("rajma", 1, "bowl"), ("buttermilk", 1, "glass")]),
              (14, [("chicken biryani", 1, "plate"), ("curd", 1, "bowl")])],
    "snack": [(17, [("tea", 1, "cup"), ("samosa", 1, "piece")]),
              (17, [("banana", 1, "piece"), ("peanuts", 30, "g")]),
              (18, [("tea", 1, "cup")])],
    "dinner": [(21, [("roti", 2, "piece"), ("paneer curry", 1, "bowl")]),
               (20, [("white rice", 1, "bowl"), ("chicken curry", 1, "bowl"), ("salad", 1, "bowl")]),
               (21, [("khichdi", 1.5, "bowl"), ("curd", 1, "bowl")])],
}


def main():
    random.seed(42)
    foods = tracker.load_foods()
    con = tracker.connect()
    if "--reset" in sys.argv:
        for i in range(1, 8):
            tracker.delete_day(con, date.today() - timedelta(days=i))
    total = 0
    for i in range(1, 8):
        day = date.today() - timedelta(days=i)
        for slot, options in MEALS.items():
            if slot == "snack" and random.random() < 0.3:
                continue  # skip some snacks for variety
            hour, items = random.choice(options)
            rows, _ = tracker.compute_rows(pd.DataFrame(items, columns=["food", "quantity", "unit"]), foods)
            total += tracker.save_entries(con, rows, "text", datetime.combine(day, time(hour, random.randint(0, 59))))
    print(f"Added {total} demo log entries for the 7 days before today.")


if __name__ == "__main__":
    main()
