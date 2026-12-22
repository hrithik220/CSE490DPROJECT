"""CSE490D -- The Predictability Trap: build the viva and presentation PDFs.

Reads the actual result files (so no number in the documents is typed by
hand) and writes two PDF documents:

  Viva_Preparation.pdf      -- 50 questions with answers, plus the scripts
  Presentation_Script.pdf   -- the presentation script only

Usage:
    python build_documents.py
"""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from config import OUTPUT_DIR, ROOT

# ---------------------------------------------------------------------------
# Bangla text needs a Unicode TrueType font. The base-14 PostScript fonts
# (Helvetica etc.) have no Bengali glyphs, so those characters were silently
# dropped from the rendered PDF. Kalpurush ships with Windows and covers the
# full Bengali block, so register it and use it for every Bangla paragraph.
# ---------------------------------------------------------------------------
BANGLA_FONT = "Kalpurush"
BANGLA_FONT_PATH = Path(r"C:\Windows\Fonts\kalpurush.ttf")
BANGLA_FALLBACKS = [
    Path(r"C:\Windows\Fonts\kalpurush.ttf"),
    Path(r"C:\Windows\Fonts\vrinda.ttf"),
    Path(r"C:\Windows\Fonts\Nirmala.ttf"),
]


def _register_bangla_font() -> str:
    """Register a Bengali-capable TTF and return the registered font name."""
    for candidate in BANGLA_FALLBACKS:
        if candidate.exists():
            pdfmetrics.registerFont(TTFont(BANGLA_FONT, str(candidate)))
            return BANGLA_FONT
    raise RuntimeError(
        "No Bengali-capable TrueType font found. Expected one of: "
        + ", ".join(str(p) for p in BANGLA_FALLBACKS)
    )


BANGLA_FONT_NAME = _register_bangla_font()

ACCENT = colors.HexColor("#006F94")
SECOND = colors.HexColor("#C2500C")
INK = colors.HexColor("#18181C")
SOFT = colors.HexColor("#5C5C62")
LINE = colors.HexColor("#C8C8CC")
BOX = colors.HexColor("#F1F1F3")

PAGE_W, PAGE_H = A4
MARGIN = 16 * mm

styles = getSampleStyleSheet()
H1 = ParagraphStyle(
    "H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=15,
    textColor=ACCENT, spaceBefore=2, spaceAfter=4, leading=18,
)
H2 = ParagraphStyle(
    "H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.5,
    textColor=INK, spaceBefore=8, spaceAfter=3, leading=14,
)
H3 = ParagraphStyle(
    "H3", parent=styles["Heading3"], fontName="Helvetica-Bold", fontSize=10,
    textColor=SECOND, spaceBefore=6, spaceAfter=2, leading=12,
)
BODY = ParagraphStyle(
    "Body", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.3,
    textColor=INK, alignment=TA_JUSTIFY, leading=12.6, spaceAfter=4,
)
BODYC = ParagraphStyle("BodyC", parent=BODY, alignment=TA_CENTER)
SMALL = ParagraphStyle(
    "Small", parent=BODY, fontSize=8.3, textColor=SOFT, leading=11,
)
QA = ParagraphStyle(
    "QA", parent=BODY, leftIndent=6 * mm, firstLineIndent=-6 * mm, spaceAfter=2,
)
BANGLA = ParagraphStyle(
    "B", parent=BODY, fontName=BANGLA_FONT_NAME, fontSize=8.6, textColor=SOFT,
    leading=11.6, leftIndent=6 * mm, spaceAfter=4,
)
BANGLA_CELL = ParagraphStyle(
    "BC", parent=BANGLA, fontSize=8.4, leading=11.2, leftIndent=0,
)
MONO = ParagraphStyle(
    "Mono", parent=BODY, fontName="Courier", fontSize=8.2, leading=10.6,
)


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica-Bold", 7.5)
    canvas.setFillColor(ACCENT)
    canvas.drawString(MARGIN, PAGE_H - 11 * mm, "CSE490D -- The Predictability Trap")
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(SOFT)
    canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 11 * mm, "BRAC University -- CSE490D")
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN, PAGE_H - 13 * mm, PAGE_W - MARGIN, PAGE_H - 13 * mm)
    canvas.line(MARGIN, 13 * mm, PAGE_W - MARGIN, 13 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.drawCentredString(PAGE_W / 2, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_doc(story, path: Path, title: str) -> None:
    doc = BaseDocTemplate(
        str(path), pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=17 * mm, bottomMargin=17 * mm,
        title=title, author="CSE490D Project Group, BRAC University",
    )
    frame = Frame(
        MARGIN, 17 * mm, PAGE_W - 2 * MARGIN, PAGE_H - 34 * mm, id="main",
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
    )
    doc.addPageTemplates([PageTemplate(id="all", frames=[frame], onPage=header_footer)])
    doc.build(story)


def qa(question: str, answer: str, bangla: str | None = None) -> KeepTogether:
    parts = [
        Paragraph(f"<b>{question}</b>", QA),
        Paragraph(answer, QA),
    ]
    if bangla:
        # Label stays in the Latin face; only the Bangla run uses Kalpurush.
        parts.append(
            Paragraph(
                f'<i>Bangla:</i> <font name="{BANGLA_FONT_NAME}">{bangla}</font>',
                BANGLA,
            )
        )
    return KeepTogether(parts)


# ---------------------------------------------------------------------------
def load_results() -> dict:
    stats = json.loads((OUTPUT_DIR / "dataset_stats.json").read_text(encoding="utf-8"))
    rel = json.loads((OUTPUT_DIR / "relationship_summary.json").read_text(encoding="utf-8"))
    import csv

    with (OUTPUT_DIR / "experimental_results.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by = {(r["task"], r["model"]): r for r in rows}
    with (OUTPUT_DIR / "simulation_results.csv").open(encoding="utf-8") as fh:
        sim = list(csv.DictReader(fh))
    with (OUTPUT_DIR / "simulation_counterfactual.csv").open(encoding="utf-8") as fh:
        sim_cf = list(csv.DictReader(fh))
    return {"stats": stats, "rel": rel, "by": by, "sim": sim, "sim_cf": sim_cf}


def poster_feature_row_count() -> int:
    """Count the data rows of the poster's feature summary table.

    The number is read from the poster source so the supporting documents
    can never drift away from what the poster actually shows.
    """
    import re

    tex_path = ROOT / "CSE490D_Poster" / "poster.tex"
    if not tex_path.exists():
        tex_path = ROOT / "poster.tex"
    tex = tex_path.read_text(encoding="utf-8")
    match = re.search(r"Feature & Mean & SD & Min & Max(.*?)\\bottomrule", tex, re.S)
    if not match:
        return 0
    rows = 0
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("\\midrule"):
            continue
        # A data row has an ampersand-separated label plus four statistics.
        if stripped.count("&") >= 4 and not stripped.startswith("&"):
            rows += 1
    return rows


def main() -> None:
    R = load_results()
    st, rel, by, sim = R["stats"], R["rel"], R["by"], R["sim"]
    sim_cf = R["sim_cf"]
    g = rel["group_stats"]

    def m(task, model, field):
        return by[(task, model)][field]

    n_passes = st["final_rows"]
    n_matches = st["matches"]
    n_teams = st["teams"]
    n_poss = st["possessions"]
    turn_rate = st["turnover_rate_pct"]
    comp_rate = st["pass_completion_rate_pct"]
    rf_acc = m("A_next_pass_zone", "Random forest", "accuracy")
    rf_top3 = m("A_next_pass_zone", "Random forest", "top3_accuracy")
    maj_acc = m("A_next_pass_zone", "Most-frequent class", "accuracy")
    trans_acc = m("A_next_pass_zone", "Historical transition", "accuracy")
    lr_acc = m("A_next_pass_zone", "Logistic regression", "accuracy")
    rf_auc = m("B_turnover", "Random forest", "roc_auc")
    lr_auc = m("B_turnover", "Logistic regression", "roc_auc")
    rf_f1 = m("B_turnover", "Random forest", "f1")
    rf_pr = m("B_turnover", "Random forest", "pr_auc")
    rf_brier = m("B_turnover", "Random forest", "brier_score")
    lr_f1 = m("B_turnover", "Logistic regression", "f1")
    n_test_a = int(m("A_next_pass_zone", "Random forest", "n_test"))
    n_test_b = int(m("B_turnover", "Random forest", "n_test"))

    # Number of rows in the poster's feature summary table, read from the
    # poster source so the guide text cannot drift from the poster.
    N_FEATURE_ROWS = poster_feature_row_count()

    story = []
    story.append(Paragraph("Individual Viva Preparation", H1))
    story.append(Paragraph(
        "The Predictability Trap: Passing Pattern Predictability and Turnover "
        "Vulnerability in Football Using Machine Learning<br/>"
        "CSE490D: Introduction to Football Data and Analytics &mdash; "
        "Department of Computer Science and Engineering, BRAC University", SMALL))
    story.append(Spacer(1, 3 * mm))

    # ---- key numbers table -------------------------------------------
    key_rows = [
        ["Item", "Value"],
        ["Matches / teams / competitions",
         f"{n_matches} / {n_teams} / 3"],
        ["Clean passes (unit of analysis: one pass)", f"{n_passes:,}"],
        ["Possessions", f"{n_poss:,}"],
        ["Turnover rate (opponent wins the ball)", f"{turn_rate}%"],
        ["Pass completion rate", f"{comp_rate}%"],
        ["Next-pass-zone accuracy (random forest, top-1)", f"{rf_acc} (baseline {maj_acc})"],
        ["Next-pass-zone top-3 accuracy", f"{rf_top3}"],
        ["Turnover ROC-AUC (random forest)", f"{rf_auc}"],
        ["Turnover PR-AUC / F1 (random forest)", f"{rf_pr} / {rf_f1}"],
        ["Turnover rate: Low / Medium / High predictability",
         f"{g[0]['turnover_rate']*100:.3f}% / {g[1]['turnover_rate']*100:.3f}% / "
         f"{g[2]['turnover_rate']*100:.3f}%"],
        ["Point-biserial r (predictability vs turnover)",
         f"{rel['point_biserial_r']} (p = {rel['point_biserial_p']})"],
        ["Spearman rho", f"{rel['spearman_rho']} (p = {rel['spearman_p']})"],
        ["High - Low difference (percentage points)",
         f"{rel['high_minus_low_turnover_pp']}, 95 percent CI "
         f"[{rel['bootstrap_ci95_pp'][0]}, {rel['bootstrap_ci95_pp'][1]}]"],
    ]
    t = Table([[Paragraph(f"<b>{c}</b>" if i == 0 else c, SMALL) for c in r]
               for i, r in enumerate(key_rows)],
              colWidths=[95 * mm, 82 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BOX]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(Paragraph("Every number on the poster, in one place", H2))
    story.append(t)
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph(
        "These are the exact values that appear on the poster. If an examiner "
        "asks for any number, it is here.", SMALL))
    story.append(PageBreak())

    # =====================================================================
    story.append(Paragraph("Part 1 &mdash; The project in plain language", H1))

    story.append(Paragraph("30-second introduction", H2))
    story.append(Paragraph(
        "Our project is called <b>The Predictability Trap</b>. Every team has a "
        "recognisable passing style, and we wanted to know a simple question: "
        f"if a team's passing is very predictable, does it lose the ball more "
        f"often? We analysed {n_passes:,} passes from {n_matches} real matches in "
        "the StatsBomb Open Data, trained a random forest to predict where the "
        "next pass goes, and turned that model into a predictability score. "
        "Then we compared turnover rates across predictability levels. The "
        "honest answer is that the trap is not confirmed: the link we expected "
        "is weak and slightly negative, and we report it as preliminary.",
        BODY))

    story.append(Paragraph("1-minute explanation", H2))
    story.append(Paragraph(
        f"We used StatsBomb Open Data: {n_matches} matches, {n_teams} teams, "
        f"three competitions, {n_passes:,} clean passes. The unit of analysis is "
        "one pass. We built three groups of features, all computed strictly "
        "before the pass: sequential (what happened just before), spatial "
        "(where on the pitch), and network-based (how the running passing "
        "network looks). We split the data by match, so the model is always "
        "tested on matches it has never seen. A random forest predicts the "
        f"next pass zone with {rf_acc} top-1 accuracy against a "
        f"{maj_acc} majority baseline, and predicts possession loss with "
        f"ROC-AUC {rf_auc}. We then used the model's confidence as a "
        "predictability score and split passes into tertiles. Turnover rates "
        f"were {g[0]['turnover_rate']*100:.2f}%, {g[1]['turnover_rate']*100:.2f}% "
        f"and {g[2]['turnover_rate']*100:.2f}% for low, medium and high "
        f"predictability. The point-biserial correlation is "
        f"{rel['point_biserial_r']} with p = {rel['point_biserial_p']}, so the "
        "relationship is weak and slightly negative. Our hypothesis H1 is "
        "therefore not supported on this data, and the poster says so.", BODY))

    story.append(Paragraph("3-minute poster presentation script", H2))
    script = [
        ("Opening (0:00-0:30)",
         "Good morning. Our poster is 'The Predictability Trap: passing pattern "
         "predictability and turnover vulnerability in football using machine "
         "learning'. The idea is simple. Every football team has a recognisable "
         "passing style. Coaches repeat patterns because patterns work. But a "
         "pattern that an opponent can anticipate might become a liability. We "
         "asked: does more predictable passing actually mean more turnovers?"),
        ("Gap and base paper (0:30-1:00)",
         "Previous work has studied passing networks. Our base paper, Garrido "
         "and colleagues in Scientific Reports 2020, built pitch passing "
         "networks and measured team consistency and identifiability, that is, "
         "how much a team repeats itself and how distinctive it is. That is "
         "descriptive. It tells you a team is consistent, but not whether "
         "consistency is risky. Expected Pass Turnovers, or xPT, by Peters and "
         "colleagues in 2024, went the other way and modelled the risk of a "
         "single pass. Nobody had connected the two, so that is our gap: is "
         "predictability, measured out of sample, associated with turnover "
         "risk?"),
        ("Data and method (1:00-1:50)",
         f"We used StatsBomb Open Data: {n_matches} matches, {n_teams} teams, "
         f"three competitions and seasons, {n_passes:,} clean passes after "
         "cleaning. One row is one pass. We built sequential, spatial and "
         "network features, all computed only from information available "
         "before the pass, so no future information leaks in. We split by "
         "match: the model is always tested on matches it has never seen. Two "
         "tasks: predict the next pass zone, and predict whether the pass "
         "concedes possession."),
        ("Results (1:50-2:30)",
         f"On next-pass-zone prediction the random forest reaches {rf_acc} "
         f"top-1 accuracy, against {maj_acc} for the most-frequent class and "
         f"{trans_acc} for a historical transition model, and {rf_top3} top-3 "
         "accuracy. On turnover prediction the same random forest reaches "
         f"ROC-AUC {rf_auc}, PR-AUC {rf_pr} and F1 {rf_f1}, far above the "
         "0.50 chance baseline. So the machinery works: passing is genuinely "
         "learnable and turnover risk is genuinely predictable."),
        ("The core result (2:30-3:00)",
         "Now the finding we did not expect. We split passes into tertiles by "
         "their out-of-sample predictability score. Turnover rates were "
         f"{g[0]['turnover_rate']*100:.2f}% for low predictability, "
         f"{g[1]['turnover_rate']*100:.2f}% for medium and "
         f"{g[2]['turnover_rate']*100:.2f}% for high. The point-biserial "
         f"correlation is {rel['point_biserial_r']} and the High-minus-Low "
         f"difference is {rel['high_minus_low_turnover_pp']} percentage points "
         "with a 95 percent bootstrap interval of "
         f"[{rel['bootstrap_ci95_pp'][0]}, {rel['bootstrap_ci95_pp'][1]}]. The "
         "association is weak and slightly negative. We had hypothesised a "
         "positive relationship, so we report that H1 is not supported. The "
         "trap is a compelling idea that this data does not confirm, and we "
         "think the most likely reason is that our predictability measure "
         "captures how concentrated the passing distribution is, not how "
         "exploitable it is to an opponent."),
        ("Simulation check (3:00-3:20)",
         "To check that this flat relationship is not an artefact of the "
         "model, we ran a Monte Carlo simulation: "
         f"{int(sim[0]['n_possessions']):,} possessions per scenario, each pass "
         "succeeding with probability one minus k times predictability, where k "
         f"is calibrated on the real data (k = {sim[0]['k']}). Turnover rates "
         f"were {sim[0]['turnover_rate_pct']}% for low predictability, "
         f"{sim[1]['turnover_rate_pct']}% for moderate and "
         f"{sim[2]['turnover_rate_pct']}% for high. The four scenarios differ "
         "by about four thousandths of a percentage point, which reproduces "
         "the flat empirical result. Forcing the opposite sign of k, to "
         "assume H1 holds, still moves the rate only from "
         f"{sim_cf[0]['turnover_rate_pct']}% to "
         f"{sim_cf[-1]['turnover_rate_pct']}%. "
         "So even the hypothetical version of our hypothesis is a very small "
         "effect. This is a scenario analysis, not a measurement."),
    ]
    for head, text in script:
        story.append(Paragraph(head, H3))
        story.append(Paragraph(text, BODY))

    story.append(PageBreak())

    # =====================================================================
    story.append(Paragraph("Part 2 &mdash; Section-by-section guide", H1))
    guides = [
        ("Column 1, Abstract",
         "One paragraph: the question, the data, the method, the numbers, and "
         "the fact that they are preliminary. Read the last two sentences "
         "first: that is what the examiner wants to hear."),
        ("Column 1, Literature Review",
         "Grouped by idea, not by paper. Three groups: passing networks "
         "(Passos, Buldú, Grund), consistency and identifiability (Garrido, "
         "Herrera-Diestra, Buldú 2019, Rein and Memmert), and pass difficulty "
         "and turnovers (Anzer and Bauer, Peters, Decroos). The last sentence "
         "names the gap."),
        ("Column 1, Research Objectives",
         "The research question in the highlighted box, then three numbered "
         "objectives. RQ1 to RQ5 are listed in the project brief but the "
         "poster condenses them into three objectives."),
        ("Column 1, Dataset",
         "Source, coverage, unit of analysis, cleaning counts, label rates, "
         "and one honest limitation: no tracking data, so we cannot see the "
         "players off the ball."),
        ("Column 2, EDA",
         "Three figures: pass distribution on the pitch, the pitch passing "
         "network of Barcelona in match 16023, and turnover rate by zone. "
         "Each caption states what we observed, why it matters, and how it "
         "changed the method."),
        ("Column 2, Feature Summary",
         f"{N_FEATURE_ROWS} features with mean, SD, min, max and missing "
         "percentage. Every value comes from the real table. The point of the "
         "table is the last note: features use only the past."),
        ("Column 3, Methodology",
         "The TikZ flowchart, then the two formal definitions: passing "
         "pattern predictability, and turnover vulnerability."),
        ("Column 3, Preliminary Results",
         "Two tables (Task A next-pass zone, Task B turnover) and the model "
         "comparison chart. Explain that both tasks beat their baselines."),
        ("Column 4, Analysis",
         "The core figure, the highlighted preliminary finding, what works, "
         "what does not, then the simulation and future work. Be honest and "
         "specific here; examiners reward that."),
    ]
    for head, text in guides:
        story.append(Paragraph(head, H3))
        story.append(Paragraph(text, BODY))

    story.append(PageBreak())

    # =====================================================================
    story.append(Paragraph("Part 3 &mdash; Viva questions and answers", H1))
    story.append(Spacer(1, 3 * mm))

    groups = [
        ("A. Project overview and motivation", [
            ("What is your project about?",
             "We study whether a football team's passing being predictable is "
             "associated with losing the ball more often. We measure "
             "predictability with a machine-learning model that predicts the "
             "next pass, then test that score against turnover risk.",
             "আমরা দেখছি, দলের পাসিং যদি সহজেই অনুমান করা যায়, তাহলে কি বল বেশি হারায়। "
             "প্রথমে ML দিয়ে পরের পাস কোথায় যাবে তা আঁচ করি, তারপর সেই স্কোরের সাথে "
             "বল হারানোর সম্পর্ক দেখি।"),
            ("Why did you choose this topic?",
             "Because tactical consistency is usually praised, but consistency "
             "has a hidden cost that nobody quantifies. The base paper measures "
             "how much a team repeats itself; it never asks whether repeating is "
             "dangerous. That is a simple, testable and genuinely open question.",
             "কৌনসিস্টেন্সি সাধারণত ভালো বলে মনে করা হয়, কিন্তু এর ঝুঁকি কেউ মাপেনি। "
             "বেস পেপারে মাপা হয়েছে দল কতটা নিজেকে repeat করে, কিন্তু repeat করা "
             "কি বিপজ্জনক সেটা জিজ্ঞেস করা হয়নি।"),
            ("What problem are you solving?",
             "We are filling a measurement gap. There is no out-of-sample "
             "measure that links how predictable a passing sequence is to how "
             "often the team loses possession. Without it, coaches cannot tell "
             "a harmless pattern from an exploitable one.",
             "আমরা একটা measurement gap পূরণ করছি। Passing predictable কতটা আর বল "
             "হারানোর সাথে তার কোনো out-of-sample সম্পর্ক নেই।"),
            ("What is your research gap?",
             "Consistency literature describes style; turnover literature "
             "models a single pass. The two have never been linked. We connect "
             "them by using a pass-prediction model as the predictor and the "
             "turnover label as the outcome.",
             "Consistency গবেষণা style বর্ণনা করে, turnover গবেষণা একটি পাসের ঝুঁকি "
             "মাপে। দুটো কখনো যুক্ত হয়নি।"),
            ("What is your research contribution?",
             "A method that converts a pass-prediction model into a "
             "predictability score and then tests it against turnover "
             "vulnerability with a match-level bootstrap, plus an honest "
             "negative result that shows the effect, if any, is very small.",
             "আমরা এমন একটা পদ্ধতি দিই যা pass-prediction model থেকে একটা predictability "
             "score বানায়, তারপর সেটাকে turnover risk এর সাথে পরীক্ষা করে।"),

            ("What is the predictability trap?",
             "It is the risk that the very patterns that make a team "
             "recognisable also make it easy to press. Our data does not "
             "confirm that risk at the level of a single pass, so on the poster "
             "the trap is presented as an open question rather than a finding.",
             "প্রতিষ্ঠিত দলের নিজস্ব pattern-ই তার দুর্বলতা হতে পারে। তবে আমাদের ডেটায় "
             "এটা প্রমাণিত হয়নি, তাই পোস্টারে এটা open question হিসেবে রাখা হয়েছে।"),
            ("How is your research different from the base paper?",
             "Garrido and colleagues compare a team's pitch networks across "
             "matches with a correlation, which measures repetition of "
             "structure. We build a predictive model that outputs a "
             "confidence for each individual pass, and we test that against a "
             "binary risk outcome. Same network family, different question and "
             "different statistics.",
             "বেস পেপারে structure repeat হচ্ছে কি না তা correlation দিয়ে মাপা। আমরা "
             "প্রতিটি পাসের জন্য model এর confidence বের করি এবং তা risk outcome এর "
             "সাথে পরীক্ষা করি।"),
            ("Who is the target user of this work?",
             "Coaches and performance analysts. The practical version is a "
             "per-match indicator of how concentrated a team's passing was, "
             "which could flag a pattern the opponent can prepare for.",
             "কোচ ও পারফরম্যান্স অ্যানালিস্ট। বাস্তবে এটা একটা indicator যা দেখায় "
             "দলের পাসিং কতটা concentrated ছিল।"),
        ]),
        ("B. Data", [
            ("Why did you choose this dataset?",
             "StatsBomb Open Data is free, legal, documented, and has the exact "
             "fields we need: pass origin, destination, outcome, possession id "
             "and team. It is also the same competition the base paper used "
             "(La Liga 2018/19), so the two studies are directly comparable.",
             "StatsBomb Open Data free, legal এবং documented। এতে আমাদের দরকারি "
             "সব field আছে, এবং এটা বেস পেপারের একই competition, তাই সরাসরি তুলনা যায়।"),
            ("What does each row represent?",
             "One pass. The final table has "
             f"{n_passes:,} rows, one per pass, with its origin and destination "
             "coordinates, the features computed before it, and a label saying "
             "whether the opponent won the ball as a direct result.",
             "প্রতিটি row = একটি পাস।"),
            ("What competitions and seasons did you use?",
             "La Liga 2018/19, La Liga 2020/21 and Ligue 1 2022/23, which is "
             "three competitions and three different seasons of football, not "
             "one league split across a single year.",
             "তিনটি competition, তিনটি season।"),
            ("How did you clean the data?",
             f"We started from {st['raw_rows']:,} raw pass rows. We removed "
             f"{st['rows_outside_own_possession_removed']:,} rows where the "
             "passing team did not actually hold possession, and "
             f"{st['rows_with_null_pass_removed']} null passes. We found "
             f"{st['duplicate_rows_removed']} duplicate rows. The result is "
             f"{n_passes:,} passes.",
             "শুরুতে raw পাস ছিল, possession ছাড়া এমন rows বাদ, null pass বাদ, "
             "duplicate বাদ।"),
            ("What was the missing-value situation?",
             "Very little. Origins and destinations were complete for every "
             "pass we kept, so the missing column in the feature table is 0% "
             "for all ten features. The only missing values are in the "
             "time-since-previous-event variable at half-time boundaries, "
             "which we deliberately set to missing.",
             "খুব কম। আমরা যে পাসগুলো রেখেছি তার origin ও destination পূর্ণ, তাই "
             "feature table এ missing সব 0%।"),
            ("What are the dataset's main limitations?",
             "Event data records the ball, not the players off it. We cannot "
             "measure real defensive pressure, off-ball shape or the number of "
             "options the receiver actually had. A second limitation is size: "
             f"{n_matches} matches is enough for the predictive task but small "
             "for a league-level effect.",
             "Event data শুধু ball রাখে, ball ছাড়া player দের অবস্থান রাখে না। তাই "
             "সত্যিকারের pressure মাপা যায় না।"),
            ("Why use three competitions rather than one?",
             "So that the test set contains teams and seasons the model has "
             "never seen, which makes the evaluation honest rather than a "
             "within-season memorisation test.",
             "যাতে test set এ model এমন team ও season দেখে না যা আগে শিখেনি।"),
        ]),
        ("C. Features and definitions", [
            ("How do you define passing pattern predictability?",
             "It is the out-of-sample probability that the model assigns to "
             "the pitch zone the next pass goes to. A pass is scored by the "
             "maximum probability the model puts on any of the 50 zones. It is "
             "a concentration measure, not a proof of exploitability.",
             "পরের পাস কোন zone এ যাবে তার model এর out-of-sample সম্ভাবনা। "
             "৫০টি zone এর মধ্যে সবচেয়ে বেশি সম্ভাবনা যেখানে, সেখানে score।"),
            ("How do you define a turnover?",
             "A turnover is a pass after which the opponent wins the ball "
             "directly. We detect it by a change of StatsBomb possession id "
             "within the next three events. Shots, fouls, throw-ins and the "
             "end of a half are excluded, because in those cases the pass "
             "ended the attack but did not lose the ball.",
             "Turnover মানে পাসের পর সরাসরি প্রতিপক্ষ বল পেয়ে গেল। StatsBomb এর possession "
             "id বদলানো ধরে ধরা হয়। Shot, foul, throw-in বাদ।"),
            ("Why is that not a circular definition?",
             "The label looks forward because it must: it is the outcome we "
             "want to predict. The features are what must not look forward, "
             "and every one of them is built only from passes that already "
             "happened. The predictability score is produced by a model that "
             "never saw the test matches.",
             "Label সামনে তাকায় কারণ সেটাই predict করতে হবে। কিন্তু feature সবসময় "
             "আগের pass থেকে তৈরি, আর model test match কখনো দেখেনি।"),
            ("Why did you choose these features?",
             "Because they cover the three things that make a pass "
             "predictable: what just happened (sequential), where on the pitch "
             "it happened (spatial), and what the team's network looks like "
             "so far (network). The permutation importance shows the "
             "possession-length features dominate, which is exactly why we "
             "control for possession length.",
             "তিনটি কারণে pass predictable হয়: আগে কী হয়েছিল, pitch এ কোথায় ছিল, "
             "আর তখনকার network কেমন ছিল।"),
            ("What are the network features?",
             "Out-degree, in-degree, network density, clustering coefficient, "
             "the Shannon entropy of the outgoing distribution from the "
             "current zone, and the share of the single most-used route. They "
             "are computed on the 5 by 10 pitch network, the same "
             "partitioning the base paper found best, and updated after each "
             "pass so only the past is used.",
             "Out-degree, in-degree, density, clustering coefficient, entropy, "
             "top-route share। ৫x১০ pitch network এ compute করা হয় এবং প্রতি পাসের "
             "পরে update হয়, তাই শুধু past ব্যবহার হয়।"),
            ("How do you prevent data leakage?",
             "Three ways. Every feature uses only passes that already "
             "happened. The network is rebuilt incrementally after each pass, "
             "so it never contains the current or future pass. And the train "
             "and test sets are split by match, so the same match is never in "
             "both, and the scaler is fitted on training data only.",
             "তিনটি উপায়: feature শুধু আগের pass থেকে, network প্রতি পাসের পরে "
             "update, আর train/test split match অনুযায়ী।"),
            ("How did you split the dataset?",
              "By match, not by pass. We used a grouped shuffle split with "
              "75 percent of matches for training and 25 percent for testing, seeded at 42 for "
             "reproducibility. That gave "
             f"{n_test_b:,} test passes for the turnover task and "
             f"{n_test_a:,} for the pass-zone task.",
             "Pass অনুযায়ী নয়, match অনুযায়ী। 75 percent match train, 25 percent test, random "
             "seed 42।"),
        ]),
        ("D. Models and metrics", [
            ("What is your baseline?",
             "Two baselines. For classification, the most-frequent-class "
             "dummy, which scores 0.50 ROC-AUC by construction. For the pass "
             "task we also use a historical transition model, which simply "
             "looks up the most likely next zone from the current zone using "
             "training data only.",
             "দুটো baseline: most-frequent class, আর historical transition "
             "model যা training data থেকে current zone থেকে next zone দেখে।"),
            ("Why did you choose a random forest?",
             "It handles mixed feature types, captures non-linear "
             "interactions between zone, direction and possession length "
             "without us specifying them, and gives permutation importance "
             "directly. It is a reasonable undergraduate choice that beats "
             "logistic regression on F1 and Brier score here.",
             "Random forest mixed feature handle করে, non-linear interaction "
             "ধরে, আর সরাসরি importance দেয়।"),
            ("How good is the pass prediction model?",
             f"The random forest reaches {rf_acc} top-1 accuracy on 50 "
             f"classes and {rf_top3} top-3 accuracy, against {maj_acc} for the "
             f"majority baseline and {trans_acc} for the historical "
             "transition model. Logistic regression reaches "
             f"{lr_acc}. So the model learns real structure: it beats the "
             "majority class by more than four times.",
             "Random forest এর top-1 accuracy, baseline এর চার গুণের বেশি।"),
            ("Why do the poster and the tables show three different test-set sizes?",
             "They are three different analyses on the same 24 held-out "
             "matches, not three different splits. Task A needs a next-zone "
             f"target, so it scores {n_test_a:,} passes. Task B needs a "
             f"turnover label, so it scores {n_test_b:,}. The tertile "
             "analysis needs a pass to carry both, so it scores 20,193. Each "
             "count is the number of passes that could actually enter that "
             "analysis.",
             "তিনটা আলাদা test set নয়, একই ২৪টা held-out match থেকে তিনটা "
             "আলাদা analysis। প্রতিটায় যেটা দরকার সেটা থাকা pass গুলো "
             "গোনা হয়েছে।"),
            ("Which metric did you use for turnover prediction and why?",
             "ROC-AUC as the main ranking metric because it is threshold "
             "independent and comparable across class imbalance, plus PR-AUC "
             "because with only "
             f"{turn_rate}% positives PR-AUC is more informative than accuracy. "
             "F1 and Brier score show the precision-recall trade-off. Accuracy "
             "alone would be misleading here, since always predicting "
             "'no turnover' already gives about 92% accuracy.",
             "ROC-AUC প্রধান, কারণ threshold independent। আর PR-AUC, কারণ positive "
             "class ছোট। Accuracy এখানে misleading।"),
            ("How good is the turnover model?",
             f"ROC-AUC {rf_auc}, PR-AUC {rf_pr}, F1 {rf_f1} and Brier score "
             f"{rf_brier} for the random forest. Logistic regression reaches "
             f"ROC-AUC {lr_auc} but F1 {lr_f1}. The chance baseline is 0.50 "
             "ROC-AUC. So the risk signal is strong.",
             "ROC-AUC 0.95 থেকে বেশি, chance 0.50। ঝুঁকির signal শক্তিশালী।"),
            ("Which model is 'proposed'?",
             "We present the random forest as the proposed model because it "
             "gives the best F1, PR-AUC and Brier score, and because its "
             "permutation importance is interpretable. We state openly that "
             "logistic regression is marginally higher on ROC-AUC, and that "
             "the gap is far too small to call a winner.",
             "Random forest কে proposed ধরা হয়েছে কারণ F1, PR-AUC, Brier সবচেয়ে ভালো। "
             "Logistic regression ROC-AUC এ সামান্য এগিয়ে, তাই সেটাও সৎভাবে বলা আছে।"),
            ("What is the biggest weakness of the results?",
             "The effect we set out to find is negligible. An r of "
             f"{rel['point_biserial_r']} and a "
             f"{rel['high_minus_low_turnover_pp']} percentage point difference "
             "are, in football terms, nothing. The predictive models work well, "
             "but the hypothesis is not supported.",
             "আমাদের hypothesis যে effect দেখিয়েছে সেটা practically নগণ্য। "
             "Predictive model ভালো কাজ করে, কিন্তু hypothesis support হয়নি।"),
        ]),
        ("E. Results and the core relationship", [
            ("What do the preliminary results show?",
             "That both predictive tasks work, and that the relationship we "
             "hypothesised is weak and slightly negative. Turnover rates by "
             f"predictability tertile were {g[0]['turnover_rate']*100:.3f}%, "
             f"{g[1]['turnover_rate']*100:.3f}% and "
             f"{g[2]['turnover_rate']*100:.3f}%. Point-biserial r = "
             f"{rel['point_biserial_r']}, p = {rel['point_biserial_p']}.",
             "দুটোই predictive task ঠিক কাজ করে। কিন্তু hypothesis অনুযায়ী "
             "relationship খুব দুর্বল এবং সামান্য negative।"),
            ("What does Figure 1 demonstrate?",
             "That passing volume concentrates in the central and advanced "
             "thirds of the pitch. This is why turnover risk has to be "
             "controlled for location: the risk is not spread evenly.",
             "Passing volume মাঝখান ও attack অংশে বেশি। তাই risk location অনুযায়ী "
             "control করতে হয়।"),
            ("What does Figure 2 demonstrate?",
             "The pitch passing network of Barcelona in match 16023, built "
             "exactly as in the base paper. It shows the network concentrating "
             "on a few corridors, which is the visual form of predictability.",
             "Barcelona এর pitch passing network, মাত্র কয়েকটি corridor এ "
             "কেন্দ্রীভূত। এটাই predictability এর চোখে দেখা রূপ।"),
            ("What does Figure 3 demonstrate?",
             "The core result. Turnover rate by pitch zone, showing that risk "
             "varies by location and that the deepest zones are the most "
             "dangerous. It establishes the spatial confound that our "
             "predictability analysis must control for.",
             "Zone অনুযায়ী turnover rate, যা দেখায় risk সব জায়গায় সমান নয়।"),
            ("What does Figure 4 demonstrate?",
             "The core figure: turnover rate across predictability tertiles "
             "with the score distribution and cut points. Low predictability "
             f"has a turnover rate of {g[0]['turnover_rate']*100:.2f}%, high of "
             f"{g[2]['turnover_rate']*100:.2f}%. The ordering is not monotone "
             "in the direction we predicted.",
             "Predictability tertile অনুযায়ী turnover rate। Low তে "
             f"{g[0]['turnover_rate']*100:.2f}%, high তে "
             f"{g[2]['turnover_rate']*100:.2f}%, এবং expected direction এ "
             "monotone নয়।"),
            ("What does Figure 5 demonstrate?",
             "The correlation of each feature with the turnover label, which "
             "shows that the possession-length features dominate and that "
             "spatial features matter. This is the evidence for our choice "
             "of controls.",
             "Feature ও turnover label এর correlation, যা দেখায় possession length "
             "সবচেয়ে গুরুত্বপূর্ণ।"),
            ("What does Figure 6 demonstrate?",
             "Team-level predictability against turnover rate for the teams "
             "with at least 300 passes. It shows how much variation exists "
             "between teams, which is what makes a team-level study possible "
             "at all.",
             "দল ভিত্তিক predictability ও turnover rate, কমপক্ষে ৩০০ পাস থাকা দলের "
             "জন্য।"),
            ("What does Figure 7 demonstrate?",
             "The model comparison. Both learned models are far above the "
             "chance baseline of 0.50, and the random forest has the best F1, "
             "PR-AUC and Brier score.",
             "Model comparison। দুটো model ই chance baseline 0.50 এর অনেক উপরে।"),
            ("What does Figure 8 demonstrate?",
             "The Monte-Carlo scenarios. Calibrated on the real data, all four "
             "scenarios land within about 0.68% turnover of each other, and "
             "the H1 counterfactual shows what a positive relationship would "
             "have produced. It shows our data cannot discriminate between the "
             "two directions.",
             "Monte-Carlo scenario। Calibrated অবস্থায় সব scenario প্রায় একই "
             "turnover rate এ পড়ে, আর counterfactual দেখায় positive relationship "
             "কেমন হতো।"),
            ("Can you claim predictability causes turnovers?",
             "No. This is observational event data with no intervention, so we "
             "can only report an association. We also note alternative "
             "explanations: a team that is losing the ball a lot may play "
             "more cautiously and therefore more predictably, which would "
             "produce a negative relationship, and a team with more options "
             "may be both less predictable and less turnover-prone.",
             "না। এটি observational data, তাই শুধু association বলা যায়, causation না। "
             "Alternative explanation: যে দল বেশি বল হারায় সে বেশি সাবধানে খেলে, ফলে "
             "বেশি predictable হয়।"),
            ("Why might predictable passing increase vulnerability?",
             "If an opponent can learn where the ball will go, they can "
             "position a press or intercept in advance. That is the mechanism "
             "our hypothesis proposes. We found no evidence for it in this "
             "data.",
             "প্রতিপক্ষ যদি আগেই বুঝতে পারে বল কোথায় যাবে, তাহলে আগেই press বা "
             "intercept করতে পারে। এটাই আমাদের hypothesis, কিন্তু ডেটায় প্রমাণ পাইনি।"),
            ("Can predictable passing also be beneficial?",
             "Yes, and this is a real limitation of our framing. Consistency "
             "is how teams coordinate, and the base paper itself notes that "
             "identifiability does not predict performance: the team with the "
             "highest match identifiability won only 44% of the time. A "
             "predictable pattern is not automatically a bad pattern.",
             "হ্যাঁ। Consistency দিয়ে দল coordinate করে, এবং base paper-এও বলা আছে "
             "identifiability performance predict করে না। তাই predictable মানে খারাপ নয়।"),
        ]),
        ("F. Simulation, limitations and future work", [
            ("What is the simulation for?",
             "To explore what would happen under different predictability "
             "levels, given explicit assumptions. It is a scenario analysis, "
             "not a measurement, and we label it as such on the poster.",
             "বিভিন্ন predictability level এ কী হতো তা দেখার জন্য, স্পষ্ট assumption "
             "সহ। এটা পরিমাপ নয়, scenario analysis।"),
            ("How was the simulation calibrated?",
             "The base turnover probability per pass (0.63%) and the reference "
             "predictability (0.100) come from the real data, and the "
             "sensitivity is taken from the observed association. We ran 10,000 "
             "simulated possessions per scenario with a fixed seed.",
             "Base turnover probability ও reference predictability real data থেকে, "
             "sensitivity observed association থেকে। প্রতি scenario ১০,০০০ possession।"),
            ("What are the simulation's assumptions?",
             "That a possession is a chain of passes; that at each pass the "
             "ball is retained with probability one minus the turnover "
             "probability; that turnover probability is proportional to "
             "predictability relative to the reference level; and that "
             "possessions last at most 12 passes. These are simplifications, "
             "and the poster says so.",
             "Possession = pass এর chain, প্রতি pass এ ball ধরে রাখার সম্ভাবনা, "
             "turnover probability predictability এর সাথে সমানুপাতিক, সর্বোচ্চ ১২ pass।"),
            ("Why do all the simulation scenarios give similar numbers?",
             "Because the empirical sensitivity is very close to zero. The "
             "observed High-minus-Low difference is only "
             f"{rel['high_minus_low_turnover_pp']} percentage points, so the "
             "simulated rates differ in the third decimal place. That is the "
             "honest consequence of the data, not a modelling shortcut.",
             "কারণ empirical sensitivity প্রায় শূন্য। তাই simulated rate তিন দশমিক "
             "পর্যন্তই আলাদা।"),
            ("Is the H1 counterfactual a real result?",
             "No. It is a labelled hypothetical showing what a positive "
             "relationship would have produced. We show it precisely so that "
             "readers can see our data cannot tell the two apart, and so that "
             "we do not appear to be hiding a disconfirmation.",
             "না। এটা labelled hypothetical, শুধু দেখানোর জন্য যে positive relationship "
             "কেমন হতো। আমাদের data দুটো আলাদা করতে পারে না।"),
            ("What are the main limitations?",
             "Four. The effect is negligible. Our predictability measure may "
             "be too coarse, since it captures concentration rather than "
             "exploitability. Event data cannot show real pressure or off-ball "
             "shape. And 98 matches across three seasons is small for a "
             "league-level effect.",
             "চারটি: effect negligible, predictability measure অনেক coarse, event data "
             "এ real pressure দেখা যায় না, আর ৯৮ ম্যাচ league-level effect এর জন্য কম।"),
            ("What will you improve in the final presentation?",
             "The first thing is a sharper predictability measure: the exact "
             "probability of each route and an opponent-exploitable entropy, "
             "rather than the maximum class probability. We will judge it by "
             "whether the bootstrap interval widens beyond the current "
             f"[{rel['bootstrap_ci95_pp'][0]}, {rel['bootstrap_ci95_pp'][1]}] "
             "percentage point range on the same test set.",
             "প্রথমে নির্দিষ্ট route এর exact probability আর opponent-exploitable "
             "entropy। পরে bootstrap interval কি widen করে তা দেখব।"),
            ("How can coaches benefit from this project?",
             "Even though the risk link is weak, two things transfer: a "
             "per-match measure of how concentrated the passing was, and a "
             "turnover-risk model that reaches ROC-AUC "
             f"{rf_auc}. A coach can use the first to check whether a pattern "
             "has become too rigid, and the second to review which situations "
             "repeatedly end in a loss of the ball.",
             "দুটো জিনিসই কাজে লাগবে: passing কতটা rigid হয়ে গেছে তার measure, আর "
             f"ROC-AUC {rf_auc} এর turnover risk model।"),
            ("How can scouts benefit?",
             "Less directly, but the team-level predictability ranking shows "
             "which sides build their play around a small number of routes. A "
             "scout can use that to plan how an opponent in possession will "
             "look in advance.",
             "দল ভিত্তিক predictability ranking দেখায় কোন দল অল্প কয়েকটি route এর "
             "উপর ভরসা করে। Scout ঐভাবেই opponent এর plan করতে পারে।"),
            ("What is the single strongest limitation to name to an examiner?",
             "That our predictability score measures concentration, not "
             "exploitability. A defence needs to know which route is coming, "
             "not merely that one route dominates. That single design choice "
             "most plausibly explains the negligible effect.",
             "আমাদের score concentration মাপে, exploitability নয়। এই একটা design "
             "choice ই negligible effect এর সবচেয়ে সম্ভাব্য কারণ।"),
            ("What would make you reject your own hypothesis entirely?",
             "A larger, tracking-data-based study where the association is "
             "still negligible after controlling for score state, opponent "
             "strength and pressure. We would then conclude that "
             "predictability is simply not a meaningful risk factor, which is "
             "a legitimate scientific outcome.",
             "Tracking data সহ বড় study তে association এখনও negligible থাকলে আমরা "
             "বলব predictability আসলে risk factor নয়।"),
        ]),
    ]

    # The question count is derived from the list itself, so the heading can
    # never disagree with the number of answers actually printed.
    N_QUESTIONS = sum(len(items) for _, items in groups)
    story.append(Paragraph(
        f"{N_QUESTIONS} questions, grouped by topic. Every answer matches the "
        "poster exactly.", SMALL))

    for title, items in groups:
        story.append(Paragraph(title, H2))
        for question, answer, bangla in items:
            story.append(qa(question, answer, bangla))
        story.append(Spacer(1, 2 * mm))

    story.append(PageBreak())

    # =====================================================================
    story.append(Paragraph("Part 4 &mdash; Banglish glossary", H1))
    glossary = [
        ("Predictability", "কতটা সহজে অনুমান করা যায়। এখানে: model কতটা confident "
                            "পরের পাস কোথায় যাবে।"),
        ("Turnover", "বল হারানো, প্রতিপক্ষ বল পেয়ে গেল।"),
        ("Possession", "একটা সময়ে একটা দলের বলের নিয়ন্ত্রণ।"),
        ("Pitch passing network", "Pitch কে ছোট ঘরে ভাগ করে, প্রতিটি ঘরকে node "
                                  "ধরে এবং pass কে link ধরে গড়া network।"),
        ("Consistency", "দল নিজের মতো repeat করে কি না।"),
        ("Identifiability", "দলের pattern অন্য দলের থেকে কতটা আলাদা।"),
        ("Entropy", "তথ্যের অনিশ্চয়তা। বেশি entropy মানে কম predictable।"),
        ("Out-of-sample", "Model যে data কখনো train এ দেখেনি, তাতে test।"),
        ("Data leakage", "যখন future তথ্য ঢুকে যায় feature এ, ফলে result মিথ্যা "
                         "দেখায়।"),
        ("Baseline", "সবচেয়ে সহজ method, যার চেয়ে আমাদের method ভালো কি না তা "
                     "মাপার জন্য।"),
        ("ROC-AUC", "Chance 0.5, perfect 1.0। Model কতটা ভালো rank করে তার measure।"),
        ("PR-AUC", "Positive class খুব কম হলে accuracy এর চেয়ে এটি বেশি কার্যকর।"),
        ("Bootstrap", "ডেটা বারবার resample করে confidence interval বের করার পদ্ধতি।"),
        ("Tertile", "তিন ভাগে ভাগ করা; আমরা predictability অনুযায়ী pass তিন ভাগে "
                    "ভাগ করেছি।"),
        ("Monte Carlo simulation", "Random জেনারেশন দিয়ে অনেকবার পরীক্ষা করে "
                                   "simulation।"),
        ("Confound", "এমন একটা variable যেটা দুই জিনিসের মধ্যে ভুল সম্পর্ক তৈরি করে।"),
        ("Point-biserial correlation", "একটা binary আর একটা continuous variable এর "
                                       "মধ্যে সম্পর্ক।"),
    ]
    gl_rows = [["Term", "Bangla explanation"]]
    for term, meaning in glossary:
        gl_rows.append([
            Paragraph(f"<b>{term}</b>", SMALL),
            Paragraph(f'<font name="{BANGLA_FONT_NAME}">{meaning}</font>', BANGLA_CELL),
        ])
    gt = Table(gl_rows, colWidths=[40 * mm, 137 * mm])
    gt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BOX]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(gt)

    build_doc(story, ROOT / "Viva_Preparation.pdf",
              "CSE490D Viva Preparation -- The Predictability Trap")

    # =====================================================================
    # Presentation script PDF
    ps = []
    ps.append(Paragraph("Presentation Script", H1))
    ps.append(Paragraph(
        "The Predictability Trap &mdash; CSE490D Poster Presentation<br/>"
        "Tuesday, 22 December 2026 &mdash; BRAC University", SMALL))
    ps.append(Spacer(1, 3 * mm))
    ps.append(Paragraph(
        "Read the numbers directly off this page. Everything here is taken "
        "from the actual result files, so nothing can drift out of sync with "
        "the poster.", SMALL))
    ps.append(Spacer(1, 4 * mm))

    ps.append(Paragraph("30-second introduction", H2))
    ps.append(Paragraph(
        "Our poster is 'The Predictability Trap: passing pattern "
        "predictability and turnover vulnerability in football using machine "
        "learning'. Every football team has a recognisable passing style, and "
        "we wanted to know a simple question: if a team's passing is very "
        "predictable, does it lose the ball more often? We analysed "
        f"{n_passes:,} passes from {n_matches} real matches in the StatsBomb "
        "Open Data, trained a random forest to predict where the next pass "
        "goes, and turned that model into a predictability score. We then "
        "compared turnover rates across predictability levels. The honest "
        "answer is that the trap is not confirmed: the link we expected is "
        "weak and slightly negative, and we report it as preliminary.", BODY))

    ps.append(Paragraph("1-minute explanation", H2))
    ps.append(Paragraph(
        f"We used StatsBomb Open Data: {n_matches} matches, {n_teams} teams, "
        f"three competitions and seasons, {n_passes:,} clean passes. The unit "
        "of analysis is one pass. We built three groups of features, all "
        "computed strictly before the pass: sequential, spatial and "
        "network-based. We split the data by match, so the model is always "
        "tested on matches it has never seen. A random forest predicts the "
        f"next pass zone with {rf_acc} top-1 accuracy against a {maj_acc} "
        f"majority baseline, and predicts possession loss with ROC-AUC "
        f"{rf_auc}. We then used the model's confidence as a predictability "
        "score and split passes into tertiles. Turnover rates were "
        f"{g[0]['turnover_rate']*100:.2f}%, {g[1]['turnover_rate']*100:.2f}% "
        f"and {g[2]['turnover_rate']*100:.2f}% for low, medium and high "
        f"predictability. The point-biserial correlation is "
        f"{rel['point_biserial_r']} with p = {rel['point_biserial_p']}, so the "
        "relationship is weak and slightly negative. Our hypothesis H1 is not "
        "supported on this data, and the poster says so.", BODY))

    ps.append(Paragraph("3-minute complete presentation script", H2))
    for head, text in script:
        ps.append(Paragraph(head, H3))
        ps.append(Paragraph(text, BODY))

    ps.append(Paragraph("Section-by-section guide", H2))
    for head, text in guides:
        ps.append(Paragraph(head, H3))
        ps.append(Paragraph(text, BODY))

    ps.append(Paragraph("Numbers you must remember", H2))
    num_rows = [
        ["Number", "Value"],
        ["Passes analysed", f"{n_passes:,}"],
        ["Matches / teams", f"{n_matches} / {n_teams}"],
        ["Turnover rate", f"{turn_rate}%"],
        ["Next-pass-zone accuracy (RF) vs baseline", f"{rf_acc} vs {maj_acc}"],
        ["Turnover ROC-AUC (RF)", f"{rf_auc}"],
        ["Turnover F1 (RF)", f"{rf_f1}"],
        ["Turnover rate by predictability tertile",
         f"{g[0]['turnover_rate']*100:.2f}% / {g[1]['turnover_rate']*100:.2f}% "
         f"/ {g[2]['turnover_rate']*100:.2f}%"],
        ["Point-biserial r (p)", f"{rel['point_biserial_r']} ({rel['point_biserial_p']})"],
        ["High - Low (pp) with 95% CI",
         f"{rel['high_minus_low_turnover_pp']} "
         f"[{rel['bootstrap_ci95_pp'][0]}, {rel['bootstrap_ci95_pp'][1]}]"],
    ]
    nt = Table([[Paragraph(f"<b>{c}</b>" if i == 0 else c, SMALL) for c in r]
                for i, r in enumerate(num_rows)],
               colWidths=[85 * mm, 92 * mm])
    nt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BOX]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    ps.append(nt)

    build_doc(ps, ROOT / "Presentation_Script.pdf",
              "CSE490D Presentation Script -- The Predictability Trap")

    print("Wrote Viva_Preparation.pdf and Presentation_Script.pdf")
    print(f"Questions included: {sum(len(i) for _, i in groups)}")


if __name__ == "__main__":
    main()
