import re
from html.parser import HTMLParser

from nlp_utils import content_words, top_keywords


class _HTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def text(self):
        return " ".join(self.parts)


def html_to_text(value):
    parser = _HTMLTextExtractor()
    parser.feed(value or "")
    return re.sub(r"\s+", " ", parser.text()).strip()


def rouge_n_f1(reference, candidate, n=1):
    ref_tokens = content_words(reference)
    cand_tokens = content_words(candidate)
    if len(ref_tokens) < n or len(cand_tokens) < n:
        return 0.0

    ref_grams = _ngrams(ref_tokens, n)
    cand_grams = _ngrams(cand_tokens, n)
    overlap = sum(min(ref_grams.get(gram, 0), cand_grams.get(gram, 0)) for gram in cand_grams)
    if overlap == 0:
        return 0.0
    precision = overlap / max(sum(cand_grams.values()), 1)
    recall = overlap / max(sum(ref_grams.values()), 1)
    return _f1(precision, recall)


def rouge_l_f1(reference, candidate):
    ref_tokens = content_words(reference)
    cand_tokens = content_words(candidate)
    if not ref_tokens or not cand_tokens:
        return 0.0
    lcs = _lcs_length(ref_tokens, cand_tokens)
    precision = lcs / len(cand_tokens)
    recall = lcs / len(ref_tokens)
    return _f1(precision, recall)


def keyword_coverage(source, candidate, limit=8):
    source_keywords = set(top_keywords(source, limit=limit))
    if not source_keywords:
        return 0.0
    candidate_text = candidate.lower()
    matched = sum(1 for keyword in source_keywords if keyword.lower() in candidate_text)
    return matched / len(source_keywords)


def quality_without_reference(source, summary_html):
    summary_text = html_to_text(summary_html)
    source_words = len(content_words(source))
    summary_words = len(content_words(summary_text))
    keywords = top_keywords(source, limit=8)
    return {
        "keyword_coverage": round(keyword_coverage(source, summary_text), 3),
        "summary_words": summary_words,
        "source_words": source_words,
        "keywords": keywords,
        "text_quality": text_quality_label(source, source_words),
    }


def text_quality_label(source, source_words=None):
    source_words = source_words if source_words is not None else len(content_words(source))
    if source_words < 80:
        return "Kısa"
    if "PDF metni okunamadı" in source or source.count("�") > 2:
        return "Sorunlu"
    noisy_lines = sum(1 for line in (source or "").splitlines() if len(line.strip()) <= 2)
    if noisy_lines > 8:
        return "Orta"
    return "İyi"


def evaluate_with_reference(source, reference, candidate):
    return {
        "rouge1_f1": round(rouge_n_f1(reference, candidate, n=1), 3),
        "rouge2_f1": round(rouge_n_f1(reference, candidate, n=2), 3),
        "rougeL_f1": round(rouge_l_f1(reference, candidate), 3),
        "keyword_coverage": round(keyword_coverage(source, candidate), 3),
    }


def _ngrams(tokens, n):
    counts = {}
    for index in range(0, len(tokens) - n + 1):
        gram = tuple(tokens[index : index + n])
        counts[gram] = counts.get(gram, 0) + 1
    return counts


def _lcs_length(left, right):
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def _f1(precision, recall):
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
