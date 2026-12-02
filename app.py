"""
AI Macro Tracker - Streamlit UI.
Run with:  streamlit run app.py

The AI only identifies foods and amounts; every number shown or saved is
calculated from nutrition.csv by tracker.py.
"""
from datetime import date, timedelta
from html import escape

import altair as alt
import pandas as pd
import streamlit as st
from pydantic import ValidationError

import tracker

st.set_page_config(page_title="AI Macro Tracker", page_icon="🥗", layout="wide")


@st.cache_data
def load_foods() -> pd.DataFrame:
    return tracker.load_foods()


FOODS = load_foods()
con = tracker.connect()  # cheap; a fresh connection per rerun avoids thread issues
today = date.today()

# ---------------------------------------------------------------- look & feel
# Colours per theme (validated categorical slots for protein/carbs/fat, brand colour for kcal).
DARK = getattr(st.context.theme, "type", "light") == "dark"
PALETTE = ({"kcal": "#f97316", "protein": "#338ced", "carbs": "#e76624", "fat": "#00a888",
            "surface": "#15120f", "muted": "#9c9c9c", "text": "#f3ece6"} if DARK else
           {"kcal": "#c2410c", "protein": "#257de0", "carbs": "#f47230", "fat": "#00b894",
            "surface": "#fffaf5", "muted": "#666666", "text": "#2b2118"})
META = {"kcal": ("🔥", "Calories", "kcal"), "protein": ("💪", "Protein", "g"),
        "carbs": ("🌾", "Carbs", "g"), "fat": ("🥑", "Fat", "g")}
LABELS = {m: f"{name} ({unit})" for m, (_, name, unit) in META.items()}
SOURCE_ICON = {"text": "✍️ text", "photo": "📷 photo", "suggestion": "💡 suggestion"}

st.markdown("""
<style>
.block-container {padding-top: 3.6rem; max-width: 1180px;}
.mt-hero {background: linear-gradient(120deg, #7c2d12 0%, #c2410c 55%, #9a3412 100%);
  color: #fff; border-radius: 20px; padding: 22px 26px; margin-bottom: 18px;
  display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap;}
.mt-hero h1 {color: #fff; font-size: 1.9rem; margin: 0; padding: 0;}
.mt-hero p {margin: 4px 0 0; color: #fde7d6;}
.mt-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 6px 0 14px;}
.mt-card {border: 1px solid rgba(128,128,128,.22); background: rgba(128,128,128,.06);
  border-radius: 16px; padding: 14px 16px;}
.mt-label {font-size: .85rem; display: flex; align-items: center; gap: 7px; opacity: .85;}
.mt-dot {width: 10px; height: 10px; border-radius: 50%; display: inline-block;}
.mt-value {font-size: 1.65rem; font-weight: 700; margin: 2px 0 10px; line-height: 1.2;}
.mt-unit {font-size: .9rem; font-weight: 400; opacity: .7;}
.mt-bar {height: 8px; border-radius: 999px; background: rgba(128,128,128,.2); overflow: hidden;}
.mt-bar > div {height: 100%; border-radius: 999px;}
.mt-sub {font-size: .8rem; margin-top: 7px; opacity: .8;}
.mt-chips {display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 10px;}
.mt-chip {border: 1px solid rgba(128,128,128,.25); border-radius: 999px; padding: 3px 12px;
  font-size: .85rem; display: inline-flex; align-items: center; gap: 6px;}
.stTabs [data-baseweb="tab"] {font-size: 1rem; padding: 10px 16px;}
.mt-empty {text-align: center; padding: 28px 10px; opacity: .8; border: 1px dashed rgba(128,128,128,.35);
  border-radius: 16px;}
</style>""", unsafe_allow_html=True)


def macro_cards(values: dict, targets: dict | None = None, caption: str = "") -> None:
    """Row of colour-coded macro cards. With targets: value / target, a progress bar and left/over."""
    cards = []
    for m in tracker.MACROS:
        icon, name, unit = META[m]
        v = values[m]
        if targets:
            tgt = targets[m]
            pct = min(v / tgt, 1.0) * 100 if tgt else 0
            left = tgt - v
            sub = f"{left:.0f} {unit} left" if left >= 0 else f"⚠️ {-left:.0f} {unit} over target"
            body = (f'<div class="mt-value">{v:.0f}<span class="mt-unit"> / {tgt} {unit}</span></div>'
                    f'<div class="mt-bar"><div style="width:{pct:.0f}%;background:{PALETTE[m]}"></div></div>'
                    f'<div class="mt-sub">{sub}</div>')
        else:
            body = (f'<div class="mt-value">{v:.0f}<span class="mt-unit"> {unit}</span></div>'
                    + (f'<div class="mt-sub">{caption}</div>' if caption else ""))
        cards.append(f'<div class="mt-card"><div class="mt-label"><span class="mt-dot" '
                     f'style="background:{PALETTE[m]}"></span>{icon} {name}</div>{body}</div>')
    st.markdown(f'<div class="mt-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def macro_chips(t: dict) -> str:
    return '<div class="mt-chips">' + "".join(
        f'<span class="mt-chip"><span class="mt-dot" style="background:{PALETTE[m]}"></span>'
        f'{t[m]:.0f} {META[m][2]} {META[m][1].lower()}</span>' for m in tracker.MACROS) + "</div>"


def calorie_donut(t: dict) -> alt.Chart:
    """Where the calories come from: protein & carbs 4 kcal/g, fat 9 kcal/g."""
    kcal = {"Protein": t["protein"] * 4, "Carbs": t["carbs"] * 4, "Fat": t["fat"] * 9}
    total = sum(kcal.values()) or 1
    df = pd.DataFrame({"macro": list(kcal), "kcal": list(kcal.values())})
    df["share"] = df["kcal"] / total
    df["label"] = [f"{m} {s:.0%}" for m, s in zip(df["macro"], df["share"])]
    colors = [PALETTE["protein"], PALETTE["carbs"], PALETTE["fat"]]
    arcs = alt.Chart(df).mark_arc(innerRadius=68, outerRadius=105, stroke=PALETTE["surface"],
                                  strokeWidth=2, cornerRadius=4).encode(
        theta=alt.Theta("kcal:Q", stack=True),
        order=alt.Order("macro:N", sort="descending"),
        color=alt.Color("label:N", scale=alt.Scale(domain=list(df["label"]), range=colors),
                        legend=alt.Legend(title=None, orient="bottom", labelFontSize=13)),
        tooltip=[alt.Tooltip("macro:N", title="Macro"), alt.Tooltip("kcal:Q", format=".0f", title="kcal"),
                 alt.Tooltip("share:Q", format=".0%", title="Share")])
    center = alt.Chart(pd.DataFrame({"t": [f"{t['kcal']:.0f} kcal"]})).mark_text(
        fontSize=18, fontWeight="bold", color=PALETTE["text"]).encode(text="t:N")
    return (arcs + center).properties(height=280)


def entries_table(df: pd.DataFrame) -> None:
    df = df.assign(source=df["source"].map(SOURCE_ICON).fillna(df["source"]))
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        "time": "Time", "source": "Source", "food": "Food", "quantity": "Qty", "unit": "Unit",
        "grams": st.column_config.NumberColumn("Grams", format="%.0f g"),
        **{m: st.column_config.NumberColumn(LABELS[m], format="%.0f") for m in tracker.MACROS}})


# ---------------------------------------------------------------- sidebar
st.sidebar.markdown("## 🎯 Daily targets")
targets = {m: st.sidebar.number_input(f"{META[m][0]} {LABELS[m]}", min_value=0, value=v,
                                      step=5 if m != "kcal" else 50)
           for m, v in tracker.DEFAULT_TARGETS.items()}
st.sidebar.divider()
st.sidebar.caption("⚠️ Estimates only, not medical or dietary advice.")

st.markdown(f"""<div class="mt-hero"><div><h1>🥗 AI Macro Tracker</h1>
<p>AI understands, data calculates · {today:%A, %d %B}</p></div></div>""", unsafe_allow_html=True)

# A message that survives st.rerun() (e.g. "Saved 3 items")
if msg := st.session_state.pop("flash", None):
    st.toast(msg, icon="✅")
    st.success(msg)


# ---------------------------------------------------------------- helpers
def run_ai(spinner: str, fn, *args):
    """Call an AI function with a spinner and friendly errors. Returns None on failure."""
    with st.spinner(spinner):
        try:
            return fn(*args)
        except tracker.AIError as e:
            st.error(str(e), icon="🚫")
        except ValidationError:
            st.error("The AI reply wasn't in the expected format. Please try again or rephrase.", icon="🚫")
    return None


def editor_table(df: pd.DataFrame) -> pd.DataFrame:
    """Make sure the editor always has typed food/quantity/unit columns, even when empty."""
    base = pd.DataFrame({"food": pd.Series(dtype=str), "quantity": pd.Series(dtype=float),
                         "unit": pd.Series(dtype=str)})
    return pd.concat([base, df], ignore_index=True) if len(df) else base


def confirm_and_save(key: str, source: str):
    """Shared confirm step: editable table -> live macro preview -> Save to SQLite."""
    items = st.session_state[key]
    with st.container(border=True):
        st.markdown("#### ✏️ Check & edit")
        st.caption("Fix anything the AI got wrong. Add rows at the bottom, or select a row and delete it.")
        config = {
            "food": st.column_config.SelectboxColumn("Food", options=list(FOODS.index), required=True),
            "quantity": st.column_config.NumberColumn("Quantity", min_value=0.0, step=0.5, required=True),
            "unit": st.column_config.SelectboxColumn("Unit", options=tracker.UNITS, required=True),
        }
        if "confidence" in items:
            config["confidence"] = st.column_config.ProgressColumn("AI confidence", min_value=0, max_value=1)
        edited = st.data_editor(items, key=f"{key}_editor", num_rows="dynamic", column_config=config,
                                disabled=["confidence"], width="stretch", hide_index=True)

        rows, problems = tracker.compute_rows(edited, FOODS)
        for p in problems:
            st.warning(p, icon="⚖️")
        st.markdown("#### 🧮 This meal")
        macro_cards(tracker.totals(rows), caption="from the nutrition table")
        with st.expander("Per-item breakdown"):
            st.dataframe(rows, hide_index=True, width="stretch", column_config={
                "grams": st.column_config.NumberColumn("Grams", format="%.0f g"),
                **{m: st.column_config.NumberColumn(LABELS[m], format="%.1f") for m in tracker.MACROS}})

        if st.button("💾 Save to log", key=f"{key}_save", type="primary", disabled=rows.empty, width="stretch"):
            n = tracker.save_entries(con, rows, source)
            for k in (key, f"{key}_editor", f"{key}_unmatched"):
                st.session_state.pop(k, None)
            st.session_state.flash = f"Saved {n} item(s) to today's log."
            st.rerun()


def show_unmatched(key: str):
    if missing := st.session_state.get(f"{key}_unmatched"):
        st.warning("**Not in the nutrition table, so not counted:** " + ", ".join(missing)
                   + ". Add a row below with the closest food, or add them to nutrition.csv.", icon="🔎")


def todays_totals() -> dict:
    return tracker.totals(tracker.get_logs(con, today, today))


tab_dash, tab_text, tab_photo, tab_suggest, tab_week = st.tabs(
    ["📊 Dashboard", "✍️ Log Meal", "📷 Meal Photo", "💡 Suggest a Meal", "📅 Weekly Summary"])

# ---------------------------------------------------------------- dashboard
with tab_dash:
    c1, _ = st.columns([1, 3])
    day = c1.date_input("Day", today, max_value=today, key="dash_day")
    logs = tracker.get_logs(con, day, day)
    t = tracker.totals(logs)
    macro_cards(t, targets)

    if logs.empty:
        st.markdown('<div class="mt-empty">🍽️<br><b>Nothing logged for this day yet.</b><br>'
                    'Head to <b>Log Meal</b> or <b>Meal Photo</b> to add something.</div>', unsafe_allow_html=True)
    else:
        left_col, right_col = st.columns([1, 2], gap="large")
        with left_col:
            st.markdown("#### Where your calories come from")
            st.altair_chart(calorie_donut(t), width="stretch")
        with right_col:
            st.markdown(f"#### Entries · {len(logs)}")
            logs["time"] = pd.to_datetime(logs["timestamp"]).dt.strftime("%H:%M")
            entries_table(logs[["time", "source", "food", "quantity", "unit", "grams", *tracker.MACROS]])
            with st.popover("🗑️ Clear this day"):
                sure = st.checkbox(f"Yes, delete all {len(logs)} entries for {day:%d %b}")
                if st.button("Delete entries", disabled=not sure, type="primary"):
                    tracker.delete_day(con, day)
                    st.session_state.flash = f"Cleared {day}."
                    st.rerun()

# ---------------------------------------------------------------- text logging
with tab_text:
    with st.container(border=True):
        st.markdown("#### What did you eat?")
        st.caption("English or Hinglish both work, e.g. *2 rotis, a bowl of dal and a glass of chaas* "
                   "or *2 roti aur ek katori rajma*.")
        text = st.text_area("Meal description", label_visibility="collapsed",
                            placeholder="2 rotis, a bowl of dal and a glass of chaas")
        if st.button("🔍 Analyse meal", type="primary", disabled=not text.strip()):
            items = run_ai("Reading your meal with AI…", tracker.parse_meal_text, text, FOODS)
            if items is not None:
                table, st.session_state.text_unmatched = tracker.split_matched(items, FOODS)
                st.session_state.text = editor_table(table)
                st.session_state.pop("text_editor", None)  # reset edits from a previous meal
    if "text" in st.session_state:
        show_unmatched("text")
        confirm_and_save("text", "text")

# ---------------------------------------------------------------- photo logging
with tab_photo:
    with st.container(border=True):
        st.markdown("#### Snap or upload your plate")
        mode = st.segmented_control("Photo source", ["📁 Upload", "📸 Webcam"], default="📁 Upload",
                                    label_visibility="collapsed")
        img_col, form_col = st.columns([1, 1], gap="large")
        with form_col:
            img = (st.camera_input("Take a photo of your meal") if mode == "📸 Webcam"
                   else st.file_uploader("Meal photo", type=["jpg", "jpeg", "png", "webp"]))
            hint = st.text_input("Optional hint", placeholder="e.g. rajma chawal, about one plate")
            clicked = st.button("🔍 Analyse photo", type="primary", disabled=img is None)
        with img_col:
            if img:
                st.image(img, width="stretch")
            else:
                st.markdown('<div class="mt-empty">📷<br>Your photo will appear here.</div>',
                            unsafe_allow_html=True)
    if clicked:
        items = run_ai("Looking at your photo… the first analysis can be slower "
                       "(local models need a minute to load).", tracker.analyze_photo, img.getvalue(), hint, FOODS)
        if items is not None:
            table, st.session_state.photo_unmatched = tracker.split_matched(items, FOODS)
            st.session_state.photo = editor_table(table)
            st.session_state.pop("photo_editor", None)
    if "photo" in st.session_state:
        show_unmatched("photo")
        confirm_and_save("photo", "photo")

# ---------------------------------------------------------------- suggestions
with tab_suggest:
    left = tracker.remaining(targets, todays_totals())
    st.markdown("#### Left for today")
    macro_cards({m: max(v, 0) for m, v in left.items()}, caption="remaining")

    with st.container(border=True):
        c1, c2 = st.columns(2)
        diet = c1.segmented_control("Diet", ["🥦 Vegetarian", "🥚 Eggetarian", "🍗 Non-veg"],
                                    default="🥦 Vegetarian")
        meal_type = c2.segmented_control("Meal", ["Breakfast", "Lunch", "Dinner", "Snack"], default="Lunch")
        c1, c2 = st.columns(2)
        dislikes = c1.text_input("Foods to avoid", placeholder="e.g. bhindi, curd")
        request = c2.text_input("Anything else?", placeholder="e.g. high protein, quick to make")
        if left["kcal"] <= 0:
            st.info("You've already reached today's calorie target, so suggestions may overshoot.", icon="ℹ️")
        if st.button("💡 Suggest meals", type="primary"):
            diet_name = {"🥦 Vegetarian": "Vegetarian", "🥚 Eggetarian": "Eggetarian"}.get(diet, "Non-vegetarian")
            allowed = tracker.allowed_foods(FOODS, diet_name, dislikes)
            prefs = f"{diet_name}, {meal_type or 'any meal'}. {request}".strip()
            opts = run_ai("Thinking up meals from your food list…", tracker.suggest_meals, left, prefs, FOODS, allowed)
            if opts is not None:
                st.session_state.suggestions = opts

    opts = st.session_state.get("suggestions", [])
    good = [o for o in opts if not o["overshoot"] and len(o["rows"])]
    cols = st.columns(max(len(good), 1))
    for i, (col, o) in enumerate(zip(cols, good)):
        with col.container(border=True):
            st.markdown(f"#### {escape(o['name'])}")
            st.caption(o["description"])
            st.markdown(macro_chips(o["totals"]), unsafe_allow_html=True)
            pct = o["kcal_pct"]
            st.progress(min(pct, 100) / 100, text=f"Uses {pct}% of your remaining calories")
            for r in o["rows"].to_dict("records"):
                st.markdown(f"- {r['quantity']:g} {r['unit']} **{r['food']}** · {r['kcal']:.0f} kcal")
            if o["skipped"]:
                st.caption("Ignored: " + "; ".join(o["skipped"]))
            if st.button("✅ Log this", key=f"log_suggestion_{i}", width="stretch"):
                tracker.save_entries(con, o["rows"], "suggestion")
                st.session_state.pop("suggestions")
                st.session_state.flash = f"Logged '{o['name']}'."
                st.rerun()
    if dropped := [o for o in opts if o not in good]:
        st.warning(f"{len(dropped)} option(s) hidden for going more than 15% over your remaining calories: "
                   + ", ".join(f"{o['name']} ({o['totals']['kcal']:.0f} kcal)" for o in dropped), icon="⚖️")
    if opts and not good:
        st.info("No option fit. Try a lighter meal type or ask for 'smaller portions'.", icon="ℹ️")

# ---------------------------------------------------------------- weekly summary
with tab_week:
    c1, _ = st.columns([1, 3])
    end = c1.date_input("Week ending", today, max_value=today, key="week_end")
    stats = tracker.week_stats(tracker.get_logs(con, end - timedelta(days=6), end), targets, end)
    if stats is None:
        st.markdown('<div class="mt-empty">📅<br><b>No logs in this week.</b><br>'
                    'Tip: run <code>python seed_demo_data.py</code> to load a demo week.</div>',
                    unsafe_allow_html=True)
    else:
        st.caption(f"{stats['period']} · {stats['days_logged']} day(s) logged")
        cards = {m: stats["daily_averages"][m] for m in tracker.MACROS}
        macro_cards(cards, caption="daily average")
        on = stats["days_on_target"]
        st.markdown('<div class="mt-chips">' + "".join(
            f'<span class="mt-chip">{META[m][0]} {META[m][1]} on target {on[m]}/{stats["days_logged"]} days</span>'
            for m in tracker.MACROS) + "</div>", unsafe_allow_html=True)

        daily = pd.DataFrame(stats["daily_totals"]).T.rename_axis("day").reset_index()
        daily["label"] = pd.to_datetime(daily["day"]).dt.strftime("%a %d")
        bars = alt.Chart(daily).mark_bar(color=PALETTE["kcal"], cornerRadiusTopLeft=4,
                                         cornerRadiusTopRight=4, size=34).encode(
            x=alt.X("label:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("kcal:Q", title="kcal"),
            tooltip=[alt.Tooltip("day:N", title="Day"), alt.Tooltip("kcal:Q", format=".0f"),
                     alt.Tooltip("protein:Q", format=".0f", title="Protein g"),
                     alt.Tooltip("carbs:Q", format=".0f", title="Carbs g"),
                     alt.Tooltip("fat:Q", format=".0f", title="Fat g")])
        target_line = alt.Chart(pd.DataFrame({"y": [targets["kcal"]]})).mark_rule(
            strokeDash=[5, 4], strokeWidth=2, color=PALETTE["muted"]).encode(y="y:Q")
        target_text = target_line.mark_text(align="left", dx=4, dy=-8, color=PALETTE["muted"]).encode(
            x=alt.value(0), text=alt.value(f"Target {targets['kcal']} kcal"))
        st.markdown("#### Calories per day")
        st.altair_chart((bars + target_line + target_text).properties(height=300), width="stretch")
        with st.expander("🔍 Exact numbers sent to the AI"):
            st.json(stats)

        if st.button("✨ Generate AI summary", type="primary"):
            text = run_ai("Writing your weekly summary…", tracker.weekly_summary, stats)
            if text:
                tracker.save_summary(con, stats, text)
                st.session_state.flash = "Summary saved below."
                st.rerun()

    past = tracker.list_summaries(con)
    if len(past):
        st.markdown("#### 📝 Saved summaries")
        idx = st.selectbox("Pick a summary", past.index, label_visibility="collapsed",
                           format_func=lambda i: f"{past.at[i, 'created_at'][:16].replace('T', ' ')}  "
                                                 f"({past.at[i, 'start_day']} → {past.at[i, 'end_day']})")
        with st.container(border=True):
            st.markdown(past.at[idx, "summary"])
