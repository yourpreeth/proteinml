"""PDF report for one or more predictions (built with reportlab, no system dependencies)."""
import io
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ACCENT = colors.HexColor("#1f4e79")
LIGHT = colors.HexColor("#eaf1f8")
WARN_BG = colors.HexColor("#fff4ce")
FAKE_BG = colors.HexColor("#fde7e9")
PAGE_W = A4[0] - 36 * mm          # usable width


def _styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], textColor=ACCENT, fontSize=20, spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], textColor=ACCENT, spaceBefore=10, spaceAfter=4),
        "body": ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13),
        "small": ParagraphStyle("s", parent=ss["BodyText"], fontSize=8, leading=10.5,
                                textColor=colors.HexColor("#555555")),
        "cell": ParagraphStyle("c", parent=ss["BodyText"], fontSize=8.5, leading=10.5),
        "cellb": ParagraphStyle("cb", parent=ss["BodyText"], fontSize=8.5, leading=10.5,
                                fontName="Helvetica-Bold", textColor=colors.white),
        "big": ParagraphStyle("big", parent=ss["Title"], fontSize=24, textColor=ACCENT, alignment=TA_CENTER),
        "center": ParagraphStyle("ce", parent=ss["BodyText"], alignment=TA_CENTER, fontSize=9),
        "mono": ParagraphStyle("m", fontName="Courier", fontSize=8, leading=10),
    }


def _p(text, style):
    return Paragraph(escape(str(text)), style)      # always escape: IDs/headers are user input


def _table(rows, widths, st, header=True, zebra=True):
    data = []
    for i, row in enumerate(rows):
        data.append([_p(c, st["cellb"] if (header and i == 0) else st["cell"]) for c in row])
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8d3df")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), ACCENT))
    if zebra:
        for r in range(1 if header else 0, len(rows)):
            if r % 2 == 0:
                style.append(("BACKGROUND", (0, r), (-1, r), LIGHT))
    t.setStyle(TableStyle(style))
    return t


def _banner(text, bg, st):
    t = Table([[_p(text, st["body"])]], colWidths=[PAGE_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("BOX", (0, 0), (-1, -1), 0.6, colors.grey),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def _score_chart(scores, predicted):
    names = list(scores)[::-1]                     # reportlab draws bottom-up
    vals = [round(scores[n] * 100, 1) for n in names]
    d = Drawing(PAGE_W, 150)
    ch = HorizontalBarChart()
    ch.x, ch.y, ch.width, ch.height = 90, 10, PAGE_W - 130, 130
    ch.data = [vals]
    ch.categoryAxis.categoryNames = names
    ch.categoryAxis.labels.fontSize = 8
    ch.valueAxis.valueMin, ch.valueAxis.valueMax = 0, 100
    ch.valueAxis.labels.fontSize = 7
    ch.valueAxis.valueStep = 20
    ch.bars.strokeColor = None
    ch.barLabelFormat = "%.1f%%"
    ch.barLabels.fontSize = 7
    ch.barLabels.nudge = 14
    ch.bars[0].fillColor = colors.HexColor("#9db7d1")
    for i, n in enumerate(names):
        if n == predicted:
            ch.bars[(0, i)].fillColor = ACCENT
    d.add(ch)
    return d


def _wrap_seq(seq, width=60):
    return "\n".join("%5d  %s" % (i + 1, seq[i:i + width]) for i in range(0, len(seq), width))


def _fmt(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return "%.3f" % v
    return str(v)


def _hit_text(r):
    h = r.get("homology")
    if not h:
        return "Closest known protein: none at >=30% identity (ML model only)"
    return "Closest known protein: %s (%s), %.0f%% identity over %.0f%% of the sequence" % (
        h["accession"], h["class"], h["identity"] * 100, h["coverage"] * 100)


def _record_story(r, info, st):
    s = []
    s.append(_p("Protein Function Prediction Report", st["title"]))
    s.append(_p("Sequence ID: %s   |   Length: %d aa   |   Generated: %s"
                % (r["id"], r["length"], datetime.now().strftime("%Y-%m-%d %H:%M")), st["small"]))
    s.append(Spacer(1, 6))
    if info.get("data_source") == "synthetic":
        s += [_banner("WARNING: this model was trained on fake synthetic data. Ignore this report.",
                      FAKE_BG, st), Spacer(1, 6)]

    box = Table([[_p("PREDICTED ENZYME CLASS", st["center"])], [_p(r["predicted_class"], st["big"])],
                 [_p("Model score: %.1f%%   |   Reliability: %s" % (r["confidence"] * 100, r.get("reliability", "-")),
                     st["center"])],
                [_p(_hit_text(r), st["center"])]], colWidths=[PAGE_W])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("BOX", (0, 0), (-1, -1), 1, ACCENT),
                             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    s += [box, Spacer(1, 6)]

    if r["warnings"]:
        s.append(_p("Warnings", st["h2"]))
        for w in r["warnings"]:
            s += [_banner(w, WARN_BG, st), Spacer(1, 3)]

    s.append(KeepTogether([_p("Class scores", st["h2"]), _score_chart(r["scores"], r["predicted_class"])]))

    props = [["Property", "Value"]] + [[k.replace("_", " "), _fmt(v)] for k, v in r["properties"].items()]
    s += [KeepTogether([_p("Sequence properties", st["h2"]),
                        _table(props, [PAGE_W * 0.55, PAGE_W * 0.45], st)])]

    ex = r["explanation"]
    pc = r["predicted_class"]
    head = ["Feature", "Value", pc + " mean", "All-protein mean", "z-score", "Closer to class?"]
    rows = [head] + [[x["feature"], _fmt(float(x["value"])), _fmt(float(x[pc + " mean"])),
                      _fmt(float(x["all-protein mean"])), "%+.2f" % x["z-score vs all"],
                      _fmt(bool(x["closer to predicted class"]))] for _, x in ex.iterrows()]
    w = PAGE_W
    s += [KeepTogether([
        _p("This sequence vs. training averages", st["h2"]),
        _p("Most important single features (dipeptide features are not listed one by one). "
           "This describes the sequence; it does not prove the prediction.", st["small"]),
        Spacer(1, 3),
        _table(rows, [w * .26, w * .13, w * .17, w * .17, w * .12, w * .15], st)])]

    m = info["metrics"]
    s.append(_p("Model used", st["h2"]))
    s.append(_p("%s, trained on %d sequences and tested on %d held-out sequences (%s split, data: %s). "
                "Strict test accuracy %.1f%%, macro F1 %.3f."
                % (info["model"], info["n_train"], info["n_test"], info["split"],
                   info.get("data_source", "uniprot"), m["accuracy"] * 100, m["f1_macro"]), st["body"]))
    if info["split"] == "kmer-heuristic":
        s.append(_p("The split used an approximate k-mer clustering, so these test figures are "
                    "probably optimistic.", st["small"]))
    s += [Spacer(1, 4), _banner(
        "This is a computational prediction, not experimental confirmation. The model only knows the "
        "six enzyme classes, so a non-enzyme protein is still forced into one of them. Scores are model "
        "outputs; see the performance tab of the app for how well they match real accuracy.", LIGHT, st)]

    s += [_p("Query sequence", st["h2"]), Preformatted(_wrap_seq(r["sequence"]), st["mono"])]
    return s


def _summary_story(results, info, st):
    s = [_p("Protein Function Prediction - Batch Report", st["title"]),
         _p("Generated: %s   |   %d sequences" % (datetime.now().strftime("%Y-%m-%d %H:%M"), len(results)),
            st["small"]), Spacer(1, 8)]
    if info.get("data_source") == "synthetic":
        s += [_banner("WARNING: this model was trained on fake synthetic data. Ignore this report.",
                      FAKE_BG, st), Spacer(1, 6)]
    rows = [["ID", "Length", "Predicted class", "Score", "Notes"]]
    for r in results:
        if "error" in r:
            rows.append([r["id"], "-", "ERROR", "-", r["error"]])
        else:
            rows.append([r["id"], str(r["length"]), r["predicted_class"],
                         "%.1f%% (%s)" % (r["confidence"] * 100, r.get("reliability", "-")),
                         "; ".join(r["warnings"]) or "-"])
    w = PAGE_W
    s.append(_table(rows, [w * .17, w * .08, w * .18, w * .09, w * .48], st))
    return s


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(18 * mm, 10 * mm, "Computational prediction - not experimental confirmation")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, "Page %d" % doc.page)
    canvas.restoreState()


def build_pdf_report(results, info):
    """results: one prediction dict or a list of them (error dicts allowed). Returns PDF bytes."""
    if isinstance(results, dict):
        results = [results]
    ok = [r for r in results if "error" not in r]
    if not results:
        raise ValueError("nothing to report")
    st = _styles()
    story = []
    if len(results) > 1:
        story += _summary_story(results, info, st)
        for r in ok:
            story.append(PageBreak())
            story += _record_story(r, info, st)
    elif ok:
        story += _record_story(ok[0], info, st)
    else:
        story += _summary_story(results, info, st)
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                      bottomMargin=18 * mm, title="Protein Function Prediction Report",
                      author="protein_fp").build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
