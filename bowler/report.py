"""One-file PDF report."""
from datetime import date

from fpdf import FPDF


def clean(text):
    return str(text).encode("latin-1", "replace").decode("latin-1")


def build_pdf(res, images, bowler="", arm="Right"):
    """images: {caption: path to jpg}. Returns PDF bytes."""
    pdf = FPDF()
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()

    def line(text, size=10, bold=False, gap=6):
        pdf.set_font("Helvetica", "B" if bold else "", size)
        pdf.multi_cell(0, gap, clean(text), new_x="LMARGIN", new_y="NEXT")

    line("Fast Bowling Analysis Report", 18, True, 10)
    line(f"Bowler: {bowler or 'Not given'}    Arm: {arm}    Date: {date.today():%d %b %Y}")
    pdf.ln(3)
    line("Action type: " + res["action"]["type"], 13, True, 8)
    line(res["action"]["confidence"])
    pdf.ln(3)
    line("Measurements (2D estimates)", 13, True, 8)
    for name, value in res["metrics"].items():
        line(f"{name.replace('_', ' ')}: {value}")
    pdf.ln(3)
    line("Weak points and practice", 13, True, 8)
    for w in res["weak_points"]:
        line(f"{w['area']}: {w['seen']}", bold=True)
        line(w["work_on"])
    if not res["weak_points"]:
        line("None crossed the current thresholds.")
    for caption, path in images.items():
        pdf.add_page()
        line(caption, 13, True, 8)
        pdf.image(str(path), w=180, h=240, keep_aspect_ratio=True)
    pdf.add_page()
    line("Limits", 13, True, 8)
    line("Single side-view video. Not a legality test, injury diagnosis or ball speed measurement. "
         "Thresholds are illustrative. Discuss results with a qualified coach or physiotherapist.")
    return bytes(pdf.output())
