"""Assemble REPORT.md from report_template.md + res/tables.md and render the PDF (figures inline)."""
import datetime as dt, html, os, re, sys
O = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/work/kur_TrainData/finetune_pe/output/report/_tools")
import collect_reports as cr
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer
TITLE = "New PE ONNX and FT-PE INT8: review of the six notes and channel (CH) simulation"
NAME = "new_onnx_ftpe_int8_channels_2026-12-10"
tabs = dict(re.findall(r"<<(T_\w+)>>\n(.*?)(?=\n<<T_|\Z)", open(O + "/res/tables.md").read() + "\n" + open(O + "/res/headline.md").read(), flags=re.S))
md = open(O + "/report_template.md").read()
for k, v in tabs.items():
    md = md.replace(f"<<{k}>>", v.strip())
assert "<<T_" not in md
open(f"{O}/{NAME}.md", "w").write(f"# {TITLE}\n\n2026-12-10 · H100 80 GB · TensorRT 10.14.1 · model `mrg_b33f33a33` INT8\n\n" + md)
rel = f"finetune_pe/code/PE_onnx_export/int8_channels_2026-12-10/{NAME}.md"
doc = SimpleDocTemplate(f"{O}/{NAME}.pdf", pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=16 * mm, bottomMargin=16 * mm, title=TITLE)
avail = A4[0] - 30 * mm
story = [Paragraph(html.escape(TITLE), cr.ST["title"]),
         Paragraph("2026-12-10 · H100 80 GB · TensorRT 10.14.1 · model mrg_b33f33a33 INT8 · source: " + html.escape(rel), cr.ST["meta"]),
         HRFlowable(width="100%", thickness=0.6, color=colors.black, spaceAfter=6)]
buf = []
def flush():
    if buf:
        story.extend(cr.md_to_flowables("\n".join(buf), avail)); buf.clear()
for line in md.splitlines():
    m = re.match(r"!\[(.*)\]\((.*)\)\s*$", line)
    if m:
        flush(); w = avail * 0.92; iw, ih = __import__('PIL.Image').Image.open(os.path.join(O, m.group(2))).size; img = Image(os.path.join(O, m.group(2)), width=w, height=w * ih / iw)
        story.append(KeepTogether([img, Paragraph("Figure: " + html.escape(m.group(1)), cr.ST["meta"]), Spacer(1, 4)]))
    else:
        buf.append(line)
flush()
doc.build(story, onFirstPage=cr.header_footer(TITLE, rel), onLaterPages=cr.header_footer(TITLE, rel))
print("wrote", f"{O}/{NAME}.pdf")
