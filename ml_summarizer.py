import json
from pathlib import Path

from nlp_utils import clean_text, content_words, domain_term_score, dot, keyword_counter, sentence_features, sigmoid, split_sentences, top_keywords
from summarizer import TextRankSummarizer, format_summary


MODEL_PATH = Path("models/ml_sentence_ranker.json")


class MLExtractiveSummarizer:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = Path(model_path)
        self.fallback = TextRankSummarizer()
        self.weights = None
        if self.model_path.exists():
            with self.model_path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
            self.weights = payload.get("weights", {})

    @property
    def is_trained(self):
        return bool(self.weights)

    def summarize(self, text, title="", sentence_count=4):
        text = clean_text(text, preserve_newlines=True)
        sentences = split_sentences(text)
        if len(sentences) < 2 or not self.weights:
            return self.fallback.summarize(text, title, sentence_count)

        corpus_keywords = keyword_counter(text)
        scored = []
        for index, sentence in enumerate(sentences):
            features = sentence_features(sentence, index, len(sentences), title, corpus_keywords)
            model_score = sigmoid(dot(self.weights, features))
            domains = domain_term_score(sentence)
            term_bonus = min(domains * 0.2, 0.4)
            lead_bonus = 0.18 if index < max(2, len(sentences) // 5) else 0.0
            metric_penalty = 0.16 if self._is_metric_only_sentence(sentence) else 0.0
            code_penalty = 0.28 if self._is_code_or_diagram_sentence(sentence) else 0.0
            score = (model_score * 0.62) + term_bonus + lead_bonus
            score -= metric_penalty + code_penalty
            scored.append((score, index, sentence))

        selected = self._select_diverse(scored, sentence_count)
        selected = [sentence for _, _, sentence in sorted(selected, key=lambda row: row[1])]
        return format_summary(selected, top_keywords(text))

    def _select_diverse(self, scored, sentence_count):
        selected = []
        selected_words = set()
        candidates = sorted(scored, reverse=True)
        while candidates and len(selected) < sentence_count:
            best = None
            best_value = None
            for score, index, sentence in candidates:
                words = set(content_words(sentence))
                overlap = len(words & selected_words) / max(len(words), 1)
                value = score - (0.28 * overlap)
                if best is None or value > best_value:
                    best = (score, index, sentence)
                    best_value = value
            selected.append(best)
            selected_words.update(content_words(best[2]))
            candidates.remove(best)
        return selected

    def _is_metric_only_sentence(self, sentence):
        lowered = sentence.lower()
        metric_terms = ("rouge", "sıkıştırma", "sikistirma", "oranı", "orani")
        method_terms = ("textrank", "transformer", "bert", "t5", "tokenization", "doğal dil", "dogal dil")
        return any(term in lowered for term in metric_terms) and not any(term in lowered for term in method_terms)

    def _is_code_or_diagram_sentence(self, sentence):
        lowered = sentence.lower()
        if any(mark in sentence for mark in ("──", "▸", "→")):
            return True
        if lowered.count("repository") >= 4 and len(sentence) > 220:
            return True
        return False
