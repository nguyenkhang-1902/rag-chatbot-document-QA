"""
Sinh fixture test cho Case 6 vao tests/fixtures/case6/. Xem
known_issues.json trong thu muc do de biet tung file mo phong loi gi va
app/pdf_loader.py duoc ky vong xu ly nhu the nao.

Pham vi (thu hep 2026-07-23): CHI con 2 truong hop PDF nhieu cot va PDF scan
anh - da bo 2 truong hop "format lon xon" va "noi dung vo nghia" vi 2 case do
can nguoi that kiem chung/rule khong ro rang, chi phi LLM-as-judge cho viec
nay bi danh gia la khong dang so voi loi ich (xem quyet dinh trong
docs/engineering/reports/case-studies/case-06-dinh-dang-kem-cho-llm.md).

Chay lai: python scripts/quality_fixtures/generate_case6_fixtures.py

CAN CAI THEM (chi de SINH fixture, KHONG phai dependency production):
    pip install -r requirements/quality-test.txt
"""
import json
import os

from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "tests", "fixtures", "case6")
)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "ground_truth"), exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Multi-column PDF: 2 cot noi dung khac chu de, VE THEO THU TU XEN KE
#    tung dong (row-major qua ca 2 cot) de mo phong dung loi thuc te: nhieu
#    trinh render dat text-operator theo do cao dong tren toan trang, khien
#    extractor doc gop dong cua 2 cot thanh 1 cau vo nghia.
# ---------------------------------------------------------------------------
COL_A = [
    "CHINH SACH LAM VIEC TU XA 2026",
    "",
    "Muc dich: cho phep nhan vien lam viec tu xa toi da 3",
    "ngay/tuan nham tang linh hoat va giu chan nhan tai.",
    "Nhan vien can dang ky truoc voi quan ly truc tiep it",
    "nhat 1 ngay lam viec, va dam bao co mat online trong",
    "khung gio loi 9h-11h va 14h-16h de phoi hop nhom.",
    "Chinh sach ap dung cho toan bo nhan vien chinh thuc",
    "da qua thoi gian thu viec, khong ap dung cho vi tri",
    "yeu cau co mat truc tiep (le tan, van hanh kho).",
]
COL_B = [
    "QUY TRINH PHE DUYET",
    "",
    "Buoc 1: nhan vien gui yeu cau qua he thong HR portal",
    "toi thieu 2 ngay truoc ngay du dinh lam viec tu xa.",
    "Buoc 2: quan ly truc tiep duyet trong vong 1 ngay lam",
    "viec, co the tu choi neu anh huong tien do du an.",
    "Buoc 3: HR ghi nhan vao he thong cham cong, khong",
    "can nop don giay. Neu quan ly khong phan hoi sau 2",
    "ngay, yeu cau tu dong duoc chap thuan theo mac dinh.",
    "Lien he phong Nhan su neu can ho tro them.",
]

ground_truth_multi_column = "\n".join(COL_A) + "\n\n" + "\n".join(COL_B)
with open(os.path.join(OUT_DIR, "ground_truth", "multi_column.txt"), "w", encoding="utf-8") as f:
    f.write(ground_truth_multi_column)

pdf_path = os.path.join(OUT_DIR, "multi_column.pdf")
c = canvas.Canvas(pdf_path, pagesize=A4)
width, height = A4
c.setFont("Helvetica", 10)
line_height = 16
start_y = height - 60
x_col_a, x_col_b = 50, 320
for i in range(max(len(COL_A), len(COL_B))):
    y = start_y - i * line_height
    if i < len(COL_A) and COL_A[i]:
        c.drawString(x_col_a, y, COL_A[i])
    if i < len(COL_B) and COL_B[i]:
        c.drawString(x_col_b, y, COL_B[i])
c.showPage()
c.save()
print(f"[ok] multi_column.pdf -> {pdf_path}")

# ---------------------------------------------------------------------------
# 2. Scanned-image PDF: render text thanh anh bitmap, nhung vao PDF nhu 1
#    trang anh full-page, KHONG co text layer -> mo phong dung PDF scan that.
# ---------------------------------------------------------------------------
SCAN_TEXT_LINES = [
    "THONG BAO NGHI LE QUOC KHANH 2026",
    "",
    "Cong ty thong bao lich nghi le Quoc khanh 2/9/2026",
    "nhu sau: nhan vien duoc nghi 2 ngay, tu ngay 1/9 den",
    "het ngay 2/9/2026, di lam lai binh thuong tu 3/9.",
    "Luong ngay nghi le duoc tinh du 100% theo quy dinh",
    "Bo luat Lao dong. Nhan vien truc ca ngay le duoc",
    "huong them 300% luong ngay lam viec do theo quy che.",
    "Moi thac mac lien he phong Nhan su qua email noi bo.",
]
with open(os.path.join(OUT_DIR, "ground_truth", "scanned_image.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(SCAN_TEXT_LINES))

img_w, img_h = 1240, 1754  # xap xi A4 tai 150dpi
img = Image.new("RGB", (img_w, img_h), color="white")
draw = ImageDraw.Draw(img)
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 28)
except Exception:
    font = ImageFont.load_default()
y = 80
for line in SCAN_TEXT_LINES:
    draw.text((80, y), line, fill="black", font=font)
    y += 50
img_path = os.path.join(OUT_DIR, "_scanned_page.png")
img.save(img_path)

scan_pdf_path = os.path.join(OUT_DIR, "scanned_image.pdf")
c = canvas.Canvas(scan_pdf_path, pagesize=A4)
c.drawImage(img_path, 0, 0, width=width, height=height)
c.showPage()
c.save()
print(f"[ok] scanned_image.pdf -> {scan_pdf_path}")

# ---------------------------------------------------------------------------
# known_issues.json - test oracle: moi file kem loai loi ky vong + cach he
# thong duoc ky vong phat hien.
# ---------------------------------------------------------------------------
known_issues = {
    "case": 6,
    "description": "Test oracle cho Case 6 (thu hep 2026-07-23: chi con PDF nhieu cot + PDF scan anh)",
    "generated_by": "scripts/quality_fixtures/generate_case6_fixtures.py",
    "files": [
        {
            "path": "multi_column.pdf",
            "issue_type": "multi_column_layout",
            "ground_truth": "ground_truth/multi_column.txt",
            "expected_detection": "app.pdf_loader.load_pdf() phai detect layout 2 cot va tra ve extraction_method=multi_column_reordered, similarity voi ground truth > 0.9",
        },
        {
            "path": "scanned_image.pdf",
            "issue_type": "scanned_no_text_layer",
            "ground_truth": "ground_truth/scanned_image.txt",
            "expected_detection": "app.pdf_loader.load_pdf() phai detect khong co text layer va tra ve extraction_method=ocr, similarity voi ground truth > 0.9",
        },
    ],
}
with open(os.path.join(OUT_DIR, "known_issues.json"), "w", encoding="utf-8") as f:
    json.dump(known_issues, f, ensure_ascii=False, indent=2)
print("[ok] known_issues.json")

print("\nDone. Fixtures tai:", OUT_DIR)
