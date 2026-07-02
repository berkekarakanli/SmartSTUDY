import os
from pathlib import Path

from ml_summarizer import MLExtractiveSummarizer
from nlp_utils import clean_text, split_sentences, top_keywords
from summarizer import format_summary


class TransformerSummarizer:
    def __init__(self):
        local_model = Path("models/transformer_finetuned")
        requested_model = os.environ.get("LEARNAI_TRANSFORMER_MODEL")
        if requested_model:
            self.model_name = requested_model
            self.remote_allowed = True
        else:
            self.model_name = str(local_model)
            self.remote_allowed = False
        self.fallback = MLExtractiveSummarizer()
        self.pipeline = None
        self.load_error = None
        self.used_fallback = False

    @property
    def is_ready(self):
        return self.pipeline is not None

    def _load(self):
        if self.pipeline or self.load_error:
            return
        if not self.remote_allowed and not Path(self.model_name).exists():
            self.load_error = "Yerel Transformer modeli hazır değil; hızlı hibrit ML kullanıldı."
            return
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self.pipeline = pipeline("summarization", model=model, tokenizer=tokenizer)
        except Exception as exc:
            self.load_error = str(exc)

    def summarize(self, text, title="", sentence_count=4):
        text = clean_text(text, preserve_newlines=True)
        self.used_fallback = False
        self._load()
        if not self.pipeline:
            self.used_fallback = True
            return self.fallback.summarize(text, title=title, sentence_count=sentence_count)

        try:
            chunks = self._chunk_text(text)
            generated = []
            for chunk in chunks[:3]:
                prompt = "summarize: " + clean_text(chunk)
                result = self.pipeline(
                    prompt,
                    max_length=160,
                    min_length=35,
                    do_sample=False,
                    truncation=True,
                )
                generated.append(result[0]["summary_text"].strip())

            summary_text = " ".join(generated)
            sentences = split_sentences(summary_text)
            if not sentences:
                sentences = [summary_text]
            return format_summary(sentences[:sentence_count], top_keywords(text))
        except Exception:
            self.used_fallback = True
            return self.fallback.summarize(text, title=title, sentence_count=sentence_count)

    def _chunk_text(self, text, max_chars=1800):
        sentences = split_sentences(text)
        chunks = []
        current = ""
        for sentence in sentences:
            if len(current) + len(sentence) + 1 > max_chars and current:
                chunks.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            chunks.append(current)
        return chunks or [text[:max_chars]]
