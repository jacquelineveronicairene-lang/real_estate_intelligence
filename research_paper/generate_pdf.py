"""
Academic Research Paper PDF Generator
=====================================
Compiles `research_paper/research_paper.md` and key figures from
`outputs/figures/` into a formatted, PDF-ready academic manuscript:
`research_paper/Real_Estate_Buyer_Segmentation_Research_Paper.pdf`.
"""

from __future__ import annotations

from pathlib import Path
from fpdf import FPDF


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = PROJECT_ROOT / "research_paper"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
MD_PATH = PAPER_DIR / "research_paper.md"
PDF_PATH = PAPER_DIR / "Real_Estate_Buyer_Segmentation_Research_Paper.pdf"


def _sanitize(text: str) -> str:
    """Replace Unicode punctuation with Latin-1 safe equivalents for standard PDF core fonts."""
    replacements = {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
        "\u00d7": "x",
        "\u2264": "<=",
        "\u2265": ">=",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", errors="replace").decode("latin-1")


class AcademicPDF(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Times", "I", 9)
            self.set_text_color(100, 100, 100)
            self.cell(0, 8, "Real Estate Buyer Segmentation & Investment Profiling", align="R", new_x="LMARGIN", new_y="NEXT")
            self.ln(1)

    def footer(self):
        self.set_y(-14)
        self.set_font("Times", "I", 9)
        self.set_text_color(100, 100, 100)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def build_pdf() -> Path:
    pdf = AcademicPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    pdf.set_margins(20, 18, 20)

    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    for raw_line in lines:
        line = _sanitize(raw_line.strip())
        if not line or line == "---":
            pdf.ln(2)
            continue

        if line.startswith("# "):
            pdf.set_font("Times", "B", 16)
            pdf.set_text_color(20, 40, 75)
            pdf.multi_cell(0, 8, line[2:].strip(), align="C")
            pdf.ln(3)
        elif line.startswith("## "):
            pdf.ln(3)
            pdf.set_font("Times", "B", 12.5)
            pdf.set_text_color(25, 55, 95)
            pdf.multi_cell(0, 7, line[3:].strip())
            pdf.ln(1)
        else:
            clean = line.replace("**", "").replace("*", "").replace("`", "")
            pdf.set_font("Times", "", 10.5)
            pdf.set_text_color(30, 30, 30)
            pdf.multi_cell(0, 5.5, clean)
            pdf.ln(1)

    # Append Figures Appendix
    figure_specs = [
        ("eda_price_distribution.png", "Figure 1: Distribution and Box Plot of Property Sale Prices by Unit Category."),
        ("eda_price_vs_area.png", "Figure 2: Floor Area vs. Sale Price (Pearson r = 0.9603)."),
        ("clustering_elbow_silhouette.png", "Figure 3: Elbow Method (Inertia) and Silhouette Score Across k = 2..8."),
        ("clustering_pca_2d.png", "Figure 4: Buyer Segments Projected onto 2D Principal Component Space (k = 3)."),
        ("model_silhouette_plot.png", "Figure 5: Sample-Level Silhouette Analysis for K-Means (k = 3, Mean = 0.4233)."),
        ("investment_segment_capital.png", "Figure 6: Realized Capital Share and Average Capital per Buyer by Segment."),
    ]
    existing_figs = [(FIGURES_DIR / fname, cap) for fname, cap in figure_specs if (FIGURES_DIR / fname).exists()]
    if existing_figs:
        pdf.add_page()
        pdf.set_font("Times", "B", 13)
        pdf.set_text_color(25, 55, 95)
        pdf.cell(0, 8, "Appendix: Analytical Figures", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        for img_path, caption in existing_figs:
            if pdf.get_y() > 195:
                pdf.add_page()
            pdf.image(str(img_path), w=165)
            pdf.ln(1)
            pdf.set_font("Times", "I", 9.5)
            pdf.set_text_color(70, 70, 70)
            pdf.multi_cell(0, 5, _sanitize(caption), align="C")
            pdf.ln(5)

    pdf.output(str(PDF_PATH))
    return PDF_PATH


if __name__ == "__main__":
    out = build_pdf()
    print(f"PDF generated successfully: {out} ({out.stat().st_size:,} bytes)")
