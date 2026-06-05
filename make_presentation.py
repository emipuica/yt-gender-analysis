"""Generate a PowerPoint summary of the YouTube gender engagement analysis.

Builds a 16:9 deck that walks through motivation, data, methodology, results
(embedding the actual figures from ``data/results/``), the business framework,
and the ethics/limitations. Re-run after regenerating plots to refresh the deck.

Usage:
    python make_presentation.py            # writes YouTube_Gender_Analysis.pptx

Requires ``python-pptx`` and ``Pillow`` (``pip install python-pptx pillow``).
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

import config

# --------------------------------------------------------------------------- #
# Theme
# --------------------------------------------------------------------------- #
NAVY = RGBColor(0x1F, 0x2D, 0x3D)
BLUE = RGBColor(0x1F, 0x77, 0xB4)
PINK = RGBColor(0xE3, 0x77, 0xC2)
GREY = RGBColor(0x55, 0x5A, 0x60)
LIGHT = RGBColor(0xF2, 0xF4, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
OUTPUT = config.PROJECT_ROOT / "YouTube_Gender_Analysis.pptx"
R = config.RESULTS_DIR
EDA = config.EDA_DIR


def _blank(prs: Presentation):
    """Add and return a blank slide.

    Args:
        prs: The presentation.

    Returns:
        The new slide.
    """
    return prs.slides.add_slide(prs.slide_layouts[6])


def _textbox(slide, left, top, width, height, anchor=MSO_ANCHOR.TOP):
    """Add an empty textbox and return its text frame.

    Args:
        slide: Target slide.
        left, top, width, height: Geometry (EMU/Inches).
        anchor: Vertical anchor for the frame.

    Returns:
        The textbox's text frame.
    """
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    return tf


def _set(run, size, color, bold=False, italic=False, font="Calibri"):
    """Apply font styling to a run.

    Args:
        run: The text run.
        size: Point size.
        color: RGBColor.
        bold, italic: Style flags.
        font: Font name.
    """
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = font


def _header_bar(slide, title: str):
    """Draw the top accent bar with a slide title.

    Args:
        slide: Target slide.
        title: Title text.
    """
    bar = slide.shapes.add_shape(1, 0, 0, SLIDE_W, Inches(1.05))  # rectangle
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    bar.shadow.inherit = False
    tf = bar.text_frame
    tf.margin_left = Inches(0.45)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = title
    _set(run, 28, WHITE, bold=True)


def add_title_slide(prs: Presentation) -> None:
    """Add the title slide."""
    slide = _blank(prs)
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY

    # Accent stripe.
    stripe = slide.shapes.add_shape(1, 0, Inches(3.05), SLIDE_W, Inches(0.08))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = PINK
    stripe.line.fill.background()
    stripe.shadow.inherit = False

    tf = _textbox(slide, Inches(0.9), Inches(1.5), Inches(11.5), Inches(1.6))
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "Gender-Based Differences in Audience Responses"
    _set(r, 40, WHITE, bold=True)
    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = "to Informative Short-Form Videos on YouTube"
    _set(r2, 40, WHITE, bold=True)

    sub = _textbox(slide, Inches(0.9), Inches(3.35), Inches(11.5), Inches(2.5))
    for i, (text, size, color) in enumerate([
        ("A reproducible data-science pipeline: collection → NLP → ML → interpretation", 20, LIGHT),
        ("Master's project — Social Media Analytics", 18, PINK),
        ("Note: gender is inferred from display names (binary proxy, not ground truth)", 14, GREY),
    ]):
        p = sub.paragraphs[0] if i == 0 else sub.add_paragraph()
        run = p.add_run()
        run.text = text
        _set(run, size, color, italic=(i == 2))
        p.space_after = Pt(10)


def add_bullets_slide(prs: Presentation, title: str, bullets: list, subtitle: str | None = None) -> None:
    """Add a title + bulleted-content slide.

    Args:
        prs: The presentation.
        title: Slide title.
        bullets: List of (level, text) tuples or plain strings (level 0).
        subtitle: Optional emphasized line above the bullets.
    """
    slide = _blank(prs)
    _header_bar(slide, title)
    top = Inches(1.4)
    if subtitle:
        st = _textbox(slide, Inches(0.6), Inches(1.2), Inches(12.1), Inches(0.5))
        run = st.paragraphs[0].add_run()
        run.text = subtitle
        _set(run, 18, BLUE, bold=True)
        top = Inches(1.85)

    tf = _textbox(slide, Inches(0.6), top, Inches(12.1), SLIDE_H - top - Inches(0.4))
    for i, item in enumerate(bullets):
        level, text = item if isinstance(item, tuple) else (0, item)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = level
        run = p.add_run()
        bullet = "•  " if level == 0 else "–  "
        run.text = bullet + text
        _set(run, 20 - 2 * level, NAVY if level == 0 else GREY, bold=(level == 0))
        p.space_after = Pt(10)


def add_image_slide(prs: Presentation, title: str, image_path: Path,
                    caption: str | None = None, note: str | None = None) -> None:
    """Add a slide with a centered, aspect-preserved image.

    Args:
        prs: The presentation.
        title: Slide title.
        image_path: Path to the PNG to embed.
        caption: Optional caption above the image.
        note: Optional small note below the image.
    """
    slide = _blank(prs)
    _header_bar(slide, title)

    top_area = Inches(1.25)
    if caption:
        cap = _textbox(slide, Inches(0.6), Inches(1.15), Inches(12.1), Inches(0.5))
        run = cap.paragraphs[0].add_run()
        run.text = caption
        _set(run, 16, BLUE, bold=True)
        top_area = Inches(1.7)

    bottom_reserve = Inches(0.6) if note else Inches(0.25)
    avail_w = SLIDE_W - Inches(1.0)
    avail_h = SLIDE_H - top_area - bottom_reserve

    if image_path.exists():
        with Image.open(image_path) as im:
            iw, ih = im.size
        scale = min(avail_w / iw, avail_h / ih)
        w = Emu(int(iw * scale))
        h = Emu(int(ih * scale))
        left = Emu(int((SLIDE_W - w) / 2))
        top = Emu(int(top_area + (avail_h - h) / 2))
        slide.shapes.add_picture(str(image_path), left, top, width=w, height=h)
    else:
        tf = _textbox(slide, Inches(1), Inches(3), Inches(11), Inches(1))
        run = tf.paragraphs[0].add_run()
        run.text = f"[missing figure: {image_path.name} — run the pipeline first]"
        _set(run, 18, GREY, italic=True)

    if note:
        nb = _textbox(slide, Inches(0.6), SLIDE_H - Inches(0.6), Inches(12.1), Inches(0.45))
        run = nb.paragraphs[0].add_run()
        run.text = note
        _set(run, 13, GREY, italic=True)


def add_section_slide(prs: Presentation, title: str, subtitle: str = "") -> None:
    """Add a section divider slide.

    Args:
        prs: The presentation.
        title: Section title.
        subtitle: Optional subtitle.
    """
    slide = _blank(prs)
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY
    tf = _textbox(slide, Inches(0.9), Inches(2.9), Inches(11.5), Inches(1.6), anchor=MSO_ANCHOR.MIDDLE)
    run = tf.paragraphs[0].add_run()
    run.text = title
    _set(run, 34, WHITE, bold=True)
    if subtitle:
        p = tf.add_paragraph()
        r = p.add_run()
        r.text = subtitle
        _set(r, 18, PINK)


def build() -> Path:
    """Build the full presentation and save it.

    Returns:
        The path to the saved .pptx.
    """
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # 1. Title
    add_title_slide(prs)

    # 2. Research question
    add_bullets_slide(
        prs, "Research Question & Motivation",
        subtitle="Do male and female audiences engage differently with informative short-form video?",
        bullets=[
            "Short-form educational content is exploding — but who responds, and how?",
            "If engagement differs by audience group, it matters for creators, brands, and platforms.",
            (1, "Creators: tone and topic strategy"),
            (1, "Brands: sentiment monitoring and community response"),
            (1, "Platforms: whether gender signals belong in recommendation systems"),
            "Approach: collect real YouTube data, infer commenter gender, and test for differences "
            "in sentiment, linguistic style, topic preference, and engagement.",
        ],
    )

    # 3. Data & pipeline
    add_bullets_slide(
        prs, "Data & Pipeline",
        subtitle="A reproducible, five-phase pipeline (one command: python run_pipeline.py)",
        bullets=[
            "Phase 1 — Collection: YouTube Data API v3, short-form informative videos + top comments",
            "Phase 2 — Preprocessing & EDA: clean text, merge, filter, balance",
            "Phase 3 — Feature engineering: sentiment, linguistic style, TF-IDF/LDA topics, engagement, temporal",
            "Phase 4 — Modeling: gender classifier, engagement regressor, clustering, statistical tests, SHAP",
            "Phase 5 — Results & business framework + ethics",
            (1, "Gender inferred from display names via gender-guesser + genderize.io (binary proxy)"),
        ],
    )

    # 4. Dataset summary
    add_bullets_slide(
        prs, "The Dataset",
        bullets=[
            "232 informative short-form videos across STEM, history, language, finance, and health",
            "8,549 top-level comments collected (≈1,241 of 10,000 daily API quota units)",
            "1,276 comments with a confident inferred gender — 728 male, 548 female",
            (1, "YouTube now shows @handles, not real names — only ~16% of comments resolve to a gender"),
            (1, "This coverage limit is a key constraint, revisited in the limitations"),
            "Unit of analysis: the individual comment (video metadata merged on)",
        ],
    )

    # 5-? Results section
    add_section_slide(prs, "Results", "What the data actually shows")

    add_image_slide(
        prs, "Exploratory View: Comments by Category & Gender",
        EDA / "video_category_dist.png",
        caption="Education and People & Blogs dominate; both genders track closely across categories.",
    )

    add_image_slide(
        prs, "Can We Predict Gender from Behavior?",
        R / "classifier_roc.png",
        caption="Three classifiers × four feature sets, 5-fold CV — all near chance.",
        note="Best AUC ≈ 0.55 (accuracy ≈ 0.53). Individual-level gender is essentially not predictable from comment behavior.",
    )

    add_image_slide(
        prs, "But Small Differences Are Statistically Real",
        R / "sentiment_comparison.png",
        caption="Inferred-female commenters: more positive sentiment and more exclamation marks.",
        note="VADER compound 0.305 vs 0.224 (p=0.0016); exclamations 0.29 vs 0.16 (p=0.0004); Cohen's d ≈ 0.2 (small).",
    )

    add_image_slide(
        prs, "What Drives Engagement (per Gender)?",
        R / "feature_importance_by_gender.png",
        caption="Reach features dominate for both groups — not wording.",
        note="log_views, days_since_publish, comment_rate, like_rate lead. Female model R²≈0.43, male R²≈0.37.",
    )

    add_image_slide(
        prs, "Do Behavioral Clusters Align with Gender?",
        R / "cluster_gender_breakdown.png",
        caption="KMeans (k=4) — clusters cut across gender rather than separating it.",
        note="Three of four clusters are ~44–46% female; behavior groups by how people engage, not by gender.",
    )

    add_image_slide(
        prs, "Model Interpretability (SHAP)",
        R / "shap_summary.png",
        caption="Which features move the gender classifier — and how little separation exists.",
    )

    # Key findings
    add_bullets_slide(
        prs, "Key Findings",
        bullets=[
            "Differences are real but SMALL: inferred-female comments are more positive and expressive "
            "(statistically significant, Cohen's d ≈ 0.2).",
            "Gender is NOT predictable from behavior (best AUC ≈ 0.55).",
            "Topic interest is shared, not split (chi-square p = 0.69).",
            "Engagement is driven by video reach, not comment wording — for both groups.",
            "Behavioral clusters cut across gender.",
            (1, "Bottom line: too small to justify gender-based targeting or ranking."),
        ],
    )

    # Business framework
    add_section_slide(prs, "Business Framework", "From findings to decisions")
    add_bullets_slide(
        prs, "Business Implications",
        bullets=[
            "For content creators: tone travels — warm, enthusiastic framing resonates with female-leaning "
            "audiences; topic interest is broadly shared, so don't over-segment topics.",
            "For brands: calibrate sentiment monitoring to group baselines (female comments skew positive); "
            "match community-reply tone; steer media spend by category, which dwarfs gender.",
            "For platforms: inferred gender is too weak and noisy for ranking; build on genuine behavioral "
            "signals instead — more effective and less ethically fraught.",
        ],
    )

    # Ethics & limitations
    add_bullets_slide(
        prs, "Ethics & Limitations",
        bullets=[
            "Gender is an inferred binary proxy from names — not ground truth; non-binary identities are invisible.",
            "Name tools carry cultural bias (most accurate on Western names).",
            "@handles mean only ~16% of comments resolve — a small, non-random sample.",
            "Commenters ≠ viewers; effect sizes are small; real-world noise exists (a crypto-spam cluster appeared).",
            "Any applied use must be validated against first-party, consented demographic data.",
        ],
    )

    # Conclusion
    add_bullets_slide(
        prs, "Conclusion",
        subtitle="Small, significant, shared — and not a basis for gendered systems.",
        bullets=[
            "Inferred-female and inferred-male commenters differ slightly but significantly in positivity "
            "and expressiveness.",
            "They share topic interests and engagement drivers, and the difference cannot predict gender.",
            "The practical and ethical conclusion is the same: build on real behavioral signals and validated "
            "first-party demographics — not name-inferred gender.",
            "Fully reproducible: github.com/emipuica/yt-gender-analysis (python run_pipeline.py).",
        ],
    )

    prs.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    path = build()
    print(f"Saved presentation -> {path}")
