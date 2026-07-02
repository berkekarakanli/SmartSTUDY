import html
import math
import re
from collections import Counter


TURKISH_STOPWORDS = {
    "acaba", "ama", "ancak", "artık", "aslında", "az", "bazı", "belki", "biri",
    "bir", "birkaç", "birşey", "biz", "bu", "çok", "çünkü", "da", "daha",
    "de", "defa", "diye", "eğer", "en", "gibi", "hem", "hep", "hepsi",
    "her", "hiç", "için", "ile", "ise", "kez", "ki", "kim", "mı", "mu",
    "mü", "nasıl", "ne", "neden", "nerde", "nerede", "nereye", "niçin",
    "niye", "o", "sanki", "şey", "siz", "şu", "tüm", "ve", "veya", "ya",
    "yani", "olarak", "olan", "olur", "olması", "olduğu", "üzere", "sonra",
    "önce", "tarafından", "kadar", "karşı", "göre", "vardır", "yoktur",
    "arasındaki", "arasinda", "arasindaki", "arasında", "cumle", "cümle",
    "cumleler", "cümleler", "metin", "metni", "notu", "notlar", "ders",
    "test", "learnai", "kavram", "kavramı", "konu", "alan", "sistem", "sistemi",
    "alt", "üst", "ust",
    "sekilde", "şekilde", "bicimde", "biçimde",
    "text", "dataset", "pretrained", "encoder", "encoders", "çalışma", "calisma",
    "adı", "adi", "yıl", "yil", "yazar", "sonuç", "sonuc", "temel",
}

DOMAIN_TERMS = [
    ("doğal dil işleme", ("doğal", "dil", "işleme")),
    ("dogal dil isleme", ("dogal", "dil", "isleme")),
    ("veri ön işleme", ("veri", "ön", "işleme")),
    ("veri on isleme", ("veri", "on", "isleme")),
    ("makine öğrenmesi", ("makine", "öğrenmesi")),
    ("makine ogrenmesi", ("makine", "ogrenmesi")),
    ("sıkıştırma oranı", ("sıkıştırma", "oranı")),
    ("sikistirma orani", ("sikistirma", "orani")),
    ("self-attention", ("self", "attention")),
    ("textrank", ("textrank",)),
    ("transformer", ("transformer",)),
    ("bert", ("bert",)),
    ("t5", ("t5",)),
    ("rouge", ("rouge",)),
    ("tokenization", ("tokenization",)),
    ("facade tasarım kalıbı", ("facade", "tasarım", "kalıbı")),
    ("facade tasarim kalibi", ("facade", "tasarim", "kalibi")),
    ("junit testi", ("junit", "test")),
    ("library facade", ("libraryfacade",)),
    ("book repository", ("bookrepository",)),
    ("loan repository", ("loanrepository",)),
    ("user repository", ("userrepository",)),
]


def clean_text(text, preserve_newlines=False):
    text = html.unescape(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    if preserve_newlines:
        text = re.sub(r"[ \t\r\f\v]+", " ", text)
        text = re.sub(r"\n\s+", "\n", text)
        return text.strip()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text):
    text = clean_text(text, preserve_newlines=True)
    if not text:
        return []
    parts = []
    buffer = ""
    seen_sentence = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _looks_like_heading(line):
            if buffer and re.search(r"[.!?]$", buffer):
                parts.extend(re.split(r"(?<=[.!?])\s+", buffer))
                buffer = ""
                seen_sentence = True
            continue
        if buffer:
            buffer = f"{buffer} {line}"
        else:
            buffer = line
        if re.search(r"[.!?]$", line):
            parts.extend(re.split(r"(?<=[.!?])\s+", buffer))
            buffer = ""
            seen_sentence = True
    if buffer and not _looks_like_heading(buffer):
        parts.extend(re.split(r"(?<=[.!?])\s+", buffer))

    return [part.strip() for part in parts if _looks_like_sentence(part)]


def _looks_like_heading(text):
    stripped = text.strip()
    lowered = stripped.lower()
    if re.search(r"[.!?]$", stripped):
        return False
    if len(stripped) > 120:
        return False
    heading_words = ("raporu", "test raporu", "proje raporu", "ders notu", "özet", "ozet")
    if any(word in lowered for word in heading_words):
        return True
    words = content_words(stripped)
    if len(words) <= 5 and not any(word in lowered for word in ("nedir", "sağlar", "saglar", "kullanılır", "kullanilir")):
        return True
    return False


def _looks_like_sentence(text):
    stripped = text.strip()
    if len(stripped) > 420:
        return False
    if re.search(r"[─▸→]{2,}", stripped):
        return False
    if len(re.findall(r"\w+\(\)", stripped)) >= 3:
        return False
    words = content_words(stripped)
    if len(words) < 3:
        return False
    if not re.search(r"[.!?]$", stripped) and len(stripped) < 55:
        return False
    return True


def tokenize(text):
    return re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9]+", (text or "").lower())


def content_words(text):
    return [word for word in tokenize(text) if len(word) > 2 and word not in TURKISH_STOPWORDS]


def keyword_counter(text):
    return Counter(content_words(text))


def top_keywords(text, limit=8):
    lowered = (text or "").lower()
    terms = []
    used_words = set()
    for label, words in DOMAIN_TERMS:
        if all(word in lowered for word in words):
            terms.append(label)
            used_words.update(words)

    for word, _ in keyword_counter(text).most_common(limit * 2):
        if word in used_words:
            continue
        terms.append(word)
        if len(terms) >= limit:
            break
    return terms[:limit]


def domain_term_score(sentence):
    lowered = (sentence or "").lower()
    score = 0
    for _, words in DOMAIN_TERMS:
        if all(word in lowered for word in words):
            score += 1
    return score


def sentence_features(sentence, index, total, title, corpus_keywords):
    words = content_words(sentence)
    word_set = set(words)
    title_words = set(content_words(title))
    length = len(words)
    if total <= 1:
        position_score = 1.0
    else:
        position_score = 1.0 - (index / (total - 1))
    keyword_score = sum(corpus_keywords.get(word, 0) for word in word_set)
    max_keyword = max(corpus_keywords.values(), default=1)
    return {
        "bias": 1.0,
        "length": min(length / 28.0, 1.5),
        "position": position_score,
        "keyword_density": (keyword_score / max(length, 1)) / max_keyword,
        "title_overlap": len(word_set & title_words) / max(len(title_words), 1),
        "domain_term": min(domain_term_score(sentence) / 2.0, 1.0),
        "has_number": 1.0 if re.search(r"\d", sentence) else 0.0,
        "ends_strong": 1.0 if sentence.endswith((".", "!", "?")) else 0.0,
    }


def dot(weights, features):
    return sum(weights.get(name, 0.0) * value for name, value in features.items())


def sigmoid(value):
    if value < -30:
        return 0.0
    if value > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-value))
