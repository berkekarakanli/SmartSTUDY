import re
import unicodedata

from pypdf import PdfReader


def extract_text_from_pdf(file_path):
    candidates = []

    pdfplumber_text = _extract_with_pdfplumber(file_path)
    if pdfplumber_text:
        candidates.append(pdfplumber_text)

    pypdf_text = _extract_with_pypdf(file_path)
    if pypdf_text:
        candidates.append(pypdf_text)

    if not candidates:
        return (
            "PDF metni okunamadı. Bu dosya taranmış görsel PDF olabilir; "
            "OCR uygulanmadan özet çıkarılamaz."
        )

    best_text = max(candidates, key=_quality_score)
    cleaned = normalize_pdf_text(best_text)
    if len(cleaned) < 80:
        return (
            "PDF içinde yeterli seçilebilir metin bulunamadı. Dosya taranmışsa "
            "önce OCR ile metne çevrilmesi gerekir."
        )
    return cleaned


def _extract_with_pdfplumber(file_path):
    try:
        import pdfplumber

        pages = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text(x_tolerance=1.5, y_tolerance=3, layout=False) or ""
                pages.append(text)
        return "\n".join(pages).strip()
    except Exception:
        return ""


def _extract_with_pypdf(file_path):
    try:
        reader = PdfReader(file_path)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    except Exception:
        return ""


def normalize_pdf_text(text):
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\u00ad", "")
    text = re.sub(r"([A-Za-zÇĞİÖŞÜçğıöşü])-[\r\n]+([A-Za-zÇĞİÖŞÜçğıöşü])", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            lines.append("")
            continue
        if _is_noise_line(line):
            continue
        lines.append(line)

    paragraphs = []
    current = ""
    for line in lines:
        if not line:
            if current:
                paragraphs.append(current.strip())
                current = ""
            continue
        if not current:
            current = line
        elif _should_join(current, line):
            current = f"{current} {line}"
        else:
            paragraphs.append(current.strip())
            current = line
    if current:
        paragraphs.append(current.strip())

    text = "\n".join(paragraphs)
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return text.strip()


def _quality_score(text):
    if not text:
        return 0
    letters = len(re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]", text))
    replacement_penalty = text.count("�") * 80
    spacing_penalty = len(re.findall(r"\b[A-Za-zÇĞİÖŞÜçğıöşü]\s+[A-Za-zÇĞİÖŞÜçğıöşü]\b", text)) * 4
    return letters - replacement_penalty - spacing_penalty


def _is_noise_line(line):
    lowered = line.lower()
    if re.fullmatch(r"\d+", line):
        return True
    if re.fullmatch(r"sayfa\s+\d+(\s*/\s*\d+)?", lowered):
        return True
    if len(line) <= 2:
        return True
    return False


def _should_join(previous, current):
    if previous.endswith((".", "!", "?", ":", ";")):
        return False
    if re.match(r"^(\d+\.|[-•])\s+", current):
        return False
    if len(previous) < 80 and _looks_like_heading(previous):
        return False
    return True


def _looks_like_heading(line):
    words = re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]+", line)
    if len(words) <= 7 and not re.search(r"[.!?]$", line):
        return True
    return False
