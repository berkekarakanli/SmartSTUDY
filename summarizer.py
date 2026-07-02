from nlp_utils import keyword_counter, split_sentences, top_keywords


class TextRankSummarizer:
    def summarize(self, text, title="", sentence_count=4):
        sentences = split_sentences(text)
        if not sentences:
            return "Özetlenecek yeterli metin bulunamadı."

        frequencies = keyword_counter(text)
        scored = []
        for index, sentence in enumerate(sentences):
            words = keyword_counter(sentence)
            score = sum(frequencies[word] for word in words)
            score = score / max(len(words), 1)
            score += 0.35 * (1 - index / max(len(sentences), 1))
            scored.append((score, index, sentence))

        selected = sorted(scored, reverse=True)[:sentence_count]
        selected = [sentence for _, _, sentence in sorted(selected, key=lambda row: row[1])]
        return format_summary(selected, top_keywords(text))


def format_summary(sentences, keywords):
    items = "".join(f"<li>{sentence}</li>" for sentence in sentences)
    tags = "".join(f"<span class='tag'>#{keyword.replace(' ', '-')}</span>" for keyword in keywords)
    return f"<ul>{items}</ul><div class='tags'>{tags}</div>"
