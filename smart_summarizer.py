import re

from nlp_utils import (
    clean_text,
    content_words,
    domain_term_score,
    keyword_counter,
    split_sentences,
    top_keywords,
)
from summarizer import format_summary


class SmartHybridSummarizer:
    def summarize(self, text, title="", sentence_count=None):
        text = clean_text(text, preserve_newlines=True)
        sentences = split_sentences(text)
        if not sentences:
            return "Özetlenecek yeterli metin bulunamadı."
        if sentence_count is None:
            sentence_count = self._target_sentence_count(text, sentences)

        keywords = keyword_counter(text)
        max_keyword = max(keywords.values(), default=1)
        title_words = set(content_words(title))
        scored = []

        for index, sentence in enumerate(sentences):
            if self._is_hard_noise(sentence):
                continue

            words = content_words(sentence)
            word_set = set(words)
            if not words:
                continue

            keyword_score = sum(keywords.get(word, 0) for word in word_set) / max(len(words), 1)
            keyword_score = keyword_score / max_keyword
            lead_score = 1 - (index / max(len(sentences) - 1, 1))
            title_score = len(word_set & title_words) / max(len(title_words), 1)
            domain_score = min(domain_term_score(sentence) / 2.0, 1.0)
            length_score = 1.0 if 9 <= len(words) <= 38 else 0.45
            section_score = self._section_score(sentence)
            penalty = self._penalty(sentence)

            score = (
                0.32 * keyword_score
                + 0.18 * lead_score
                + 0.2 * domain_score
                + 0.14 * title_score
                + 0.12 * length_score
                + 0.14 * section_score
                - penalty
            )
            scored.append((score, index, sentence))

        if not scored:
            selected = [(1, index, sentence) for index, sentence in enumerate(sentences[:sentence_count])]
        else:
            selected = self._select_diverse(scored, sentence_count)
        selected = [self._polish_sentence(sentence) for _, _, sentence in sorted(selected, key=lambda row: row[1])]
        return format_summary(selected, top_keywords(" ".join(selected) + " " + text, limit=8))

    def _target_sentence_count(self, text, sentences):
        word_count = len(content_words(text))
        if word_count >= 900:
            return 7
        if word_count >= 520:
            return 6
        if word_count >= 260:
            return 5
        return min(4, max(3, len(sentences)))

    def _select_diverse(self, scored, limit):
        selected = []
        selected_words = set()
        candidates = sorted(scored, reverse=True)
        while candidates and len(selected) < limit:
            best = None
            best_value = None
            for score, index, sentence in candidates:
                words = set(content_words(sentence))
                overlap = len(words & selected_words) / max(len(words), 1)
                value = score - (0.35 * overlap)
                if best is None or value > best_value:
                    best = (score, index, sentence)
                    best_value = value
            selected.append(best)
            selected_words.update(content_words(best[2]))
            candidates.remove(best)
        return selected

    def _penalty(self, sentence):
        lowered = sentence.lower()
        penalty = 0.0
        if re.match(r"^\s*(assert\w+|verify\w+)\b", sentence):
            penalty += 0.35
        if len(sentence) > 420:
            penalty += 0.35
        if len(content_words(sentence)) > 48:
            penalty += 0.28
        if re.match(r"^\s*\d+\s+", sentence):
            penalty += 0.18
        if any(mark in sentence for mark in ("──", "▸", "→")):
            penalty += 0.3
        if sentence.count("/") >= 2:
            penalty += 0.25
        if len(re.findall(r"\b[A-ZÇĞİÖŞÜ]{2,}\b", sentence)) >= 4:
            penalty += 0.22
        if lowered.count("repository") >= 4 and len(sentence) > 220:
            penalty += 0.25
        if any(term in lowered for term in ("rouge", "sıkıştırma oranı", "sikistirma orani")):
            penalty += 0.12
        if any(term in lowered for term in ("kaynakça", "references", "no çalışma adı", "çalışma adı")):
            penalty += 0.45
        if any(
            term in lowered
            for term in (
                "cnn/daily",
                "daily mail",
                "dataset",
                "veri seti",
                "sota",
                "pre-trained",
                "pretrained",
                "jmlr",
                "arxiv",
                "yazar veri",
            )
        ):
            penalty += 0.42
        return penalty

    def _is_hard_noise(self, sentence):
        lowered = sentence.lower()
        if any(term in lowered for term in ("kaynakça", "references", "no çalışma adı", "çalışma adı")):
            return True
        if any(term in lowered for term in ("cnn/daily mail", "xsum", "gigaword")) and len(content_words(sentence)) > 14:
            return True
        if re.match(r"^\s*\d+\s+[a-zçğıöşü]", lowered) and any(
            term in lowered for term in ("dataset", "veri seti", "sota", "pre-trained", "pretrained")
        ):
            return True
        if sentence.count("/") >= 3 and len(content_words(sentence)) > 18:
            return True
        return False

    def _polish_sentence(self, sentence):
        sentence = re.sub(r"^\s*(assert\w+|verify\w+)\s+", "", sentence).strip()
        sentence = re.sub(r"\s+", " ", sentence)
        return sentence

    def _section_score(self, sentence):
        lowered = sentence.lower()
        signals = (
            "amacı",
            "temel problem",
            "bu projede",
            "sistem çıktısı",
            "önerilen",
            "beklenen sonuç",
            "text rank",
            "textrank",
            "bert",
            "t5",
            "transformer",
            "veri ön işleme",
            "makine öğrenmesi",
        )
        return 1.0 if any(signal in lowered for signal in signals) else 0.0
