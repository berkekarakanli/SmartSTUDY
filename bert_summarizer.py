import os
from pathlib import Path

from nlp_utils import clean_text, content_words, split_sentences, top_keywords
from smart_summarizer import SmartHybridSummarizer
from summarizer import format_summary


class BERTSemanticSummarizer:
    def __init__(self):
        local_model = Path("models/bert_encoder")
        requested_model = os.environ.get("LEARNAI_BERT_MODEL")
        self.model_name = requested_model or str(local_model)
        self.remote_allowed = bool(requested_model)
        self.fallback = SmartHybridSummarizer()
        self.tokenizer = None
        self.model = None
        self.torch = None
        self.load_error = None
        self.used_fallback = False

    @property
    def is_ready(self):
        return self.model is not None and self.tokenizer is not None

    def _load(self):
        if self.is_ready or self.load_error:
            return
        if not self.remote_allowed and not Path(self.model_name).exists():
            self.load_error = "Yerel BERT modeli hazır değil; Smart Hybrid kullanıldı."
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self.torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.eval()
        except Exception as exc:
            self.load_error = str(exc)

    def summarize(self, text, title="", sentence_count=5):
        text = clean_text(text, preserve_newlines=True)
        sentences = split_sentences(text)
        self.used_fallback = False
        if len(sentences) < 2:
            return self.fallback.summarize(text, title=title, sentence_count=sentence_count)

        self._load()
        if not self.is_ready:
            self.used_fallback = True
            return self.fallback.summarize(text, title=title, sentence_count=sentence_count)

        try:
            embeddings = [self._embed(sentence) for sentence in sentences]
            centroid = self.torch.stack(embeddings).mean(dim=0)
            scored = []
            for index, (sentence, embedding) in enumerate(zip(sentences, embeddings)):
                semantic_score = self.torch.nn.functional.cosine_similarity(embedding, centroid, dim=0).item()
                lead_bonus = 0.15 if index < max(2, len(sentences) // 5) else 0.0
                length_penalty = 0.18 if len(content_words(sentence)) > 48 else 0.0
                scored.append((semantic_score + lead_bonus - length_penalty, index, sentence))
            selected = self._select_diverse(scored, sentence_count)
            selected = [sentence for _, _, sentence in sorted(selected, key=lambda row: row[1])]
            return format_summary(selected, top_keywords(text))
        except Exception:
            self.used_fallback = True
            return self.fallback.summarize(text, title=title, sentence_count=sentence_count)

    def _embed(self, text):
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
            padding=True,
        )
        with self.torch.no_grad():
            output = self.model(**inputs)
        return output.last_hidden_state.mean(dim=1).squeeze(0)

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
                value = score - (0.3 * overlap)
                if best is None or value > best_value:
                    best = (score, index, sentence)
                    best_value = value
            selected.append(best)
            selected_words.update(content_words(best[2]))
            candidates.remove(best)
        return selected
