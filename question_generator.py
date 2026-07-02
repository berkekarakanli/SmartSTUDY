from evaluation_metrics import html_to_text
from nlp_utils import split_sentences, top_keywords


def generate_study_questions(text, summary_html="", limit=5):
    summary_text = html_to_text(summary_html)
    keywords = top_keywords((summary_text + " " + text).strip(), limit=limit)
    sentences = split_sentences(text)
    questions = []

    for keyword in keywords[:3]:
        questions.append(f"{keyword.title()} kavramı metnin ana fikrini nasıl destekler?")

    if sentences:
        questions.append("Metnin ana fikrini kendi cümlelerinle nasıl açıklarsın?")

    if len(keywords) >= 2:
        questions.append(f"{keywords[0].title()} ile {keywords[1]} arasındaki ilişki nedir?")

    return questions[:limit]
