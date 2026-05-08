
import re
import math
from collections import Counter

import streamlit as st
import pandas as pd
import requests
from bs4 import BeautifulSoup

try:
    import trafilatura
except Exception:
    trafilatura = None


COMMON_WORDS = set("""
a about above after again against all am an and any are aren't as at be because been before being below between both but by
can't cannot could couldn't did didn't do does doesn't doing don't down during each few for from further had hadn't has hasn't have
haven't having he he'd he'll he's her here here's hers herself him himself his how how's i i'd i'll i'm i've if in into is
isn't it it's its itself let's me more most mustn't my myself no nor not of off on once only or other ought our ours ourselves
out over own same shan't she she'd she'll she's should shouldn't so some such than that that's the their theirs them themselves
then there there's these they they'd they'll they're they've this those through to too under until up very was wasn't we we'd
we'll we're we've were weren't what what's when when's where where's which while who who's whom why why's with won't would
wouldn't you you'd you'll you're you've your yours yourself yourselves
people time year way day man thing woman life child world school state family student group country problem hand part place case
week company system program question work government number night point home water room mother area money story fact month lot right
study book eye job word business issue side kind head house service friend father power hour game line end member law car city
community name president team minute idea kid body information back parent face others level office door health person art war history party
result change morning reason research girl guy moment air teacher force education foot boy age policy process music market sense nation plan
college interest death experience effect use class control care field development role effort rate heart drug show leader light voice wife police
mind price report decision son view relationship town road arm difference value building action model season society tax director position player record
paper space ground form event official matter center couple site project activity star table need court produce eat sit stand speak read write
good new first last long great little own other old right big high different small large next early young important few public bad same
able
""".split())


def fetch_article_text(url: str) -> tuple[str, str]:
    """URLから記事タイトルと本文を取得する。trafilaturaが使えない場合はBeautifulSoupで代替する。"""
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; EnglishDifficultyStudyApp/1.0; educational use)"
    }
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()
    html = response.text

    title = ""
    soup = BeautifulSoup(html, "html.parser")
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    if trafilatura is not None:
        extracted = trafilatura.extract(html, include_comments=False, include_tables=False)
        if extracted and len(extracted.split()) > 50:
            return title, extracted.strip()

    # fallback: article/main/paragraphsから本文っぽい部分を抽出
    candidates = []
    for selector in ["article p", "main p", "p"]:
        paragraphs = [p.get_text(" ", strip=True) for p in soup.select(selector)]
        paragraphs = [p for p in paragraphs if len(p.split()) >= 5]
        text = "\n".join(paragraphs)
        if len(text.split()) > len(" ".join(candidates).split()):
            candidates = paragraphs

    text = "\n".join(candidates)
    return title, text.strip()


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 0]


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())


def count_syllables(word: str) -> int:
    word = word.lower()
    word = re.sub(r"[^a-z]", "", word)
    if not word:
        return 0

    vowels = "aeiouy"
    count = 0
    prev_vowel = False

    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel

    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def flesch_reading_ease(words: list[str], sentences: list[str]) -> float:
    if not words or not sentences:
        return 0.0
    syllables = sum(count_syllables(w) for w in words)
    return 206.835 - 1.015 * (len(words) / len(sentences)) - 84.6 * (syllables / len(words))


def analyze_text(text: str) -> dict:
    sentences = split_sentences(text)
    words = tokenize_words(text)

    word_count = len(words)
    sentence_count = len(sentences)
    unique_words = len(set(words))

    avg_sentence_length = word_count / sentence_count if sentence_count else 0
    avg_word_length = sum(len(w) for w in words) / word_count if word_count else 0
    long_word_ratio = sum(1 for w in words if len(w) >= 8) / word_count * 100 if word_count else 0
    difficult_words = [w for w in words if w not in COMMON_WORDS and len(w) >= 6]
    difficult_word_ratio = len(difficult_words) / word_count * 100 if word_count else 0
    lexical_diversity = unique_words / word_count * 100 if word_count else 0
    flesch = flesch_reading_ease(words, sentences)

    # 0〜100で「難しさ」を表す独自スコア
    score = 0
    score += min(avg_sentence_length * 1.6, 35)
    score += min(difficult_word_ratio * 1.2, 30)
    score += min(long_word_ratio * 0.7, 15)
    score += min(lexical_diversity * 0.25, 15)
    score += max(0, min((60 - flesch) * 0.25, 15))
    score = round(min(score, 100), 1)

    if score < 35:
        level = "初級"
        toeic = "TOEIC 〜500点程度"
        comment = "短めの文や基本語彙が多く、英語学習の入口として使いやすい文章です。"
    elif score < 60:
        level = "中級"
        toeic = "TOEIC 500〜750点程度"
        comment = "ある程度の語彙力が必要ですが、学習教材として扱いやすい文章です。"
    elif score < 80:
        level = "上級"
        toeic = "TOEIC 750〜900点程度"
        comment = "文が長めで、抽象的・専門的な語彙も含まれるため、上級者向けです。"
    else:
        level = "かなり上級"
        toeic = "TOEIC 900点以上程度"
        comment = "語彙・文構造ともに難度が高く、精読や語彙学習に向いています。"

    most_common = Counter([w for w in words if w not in COMMON_WORDS and len(w) >= 4]).most_common(15)

    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "unique_words": unique_words,
        "avg_sentence_length": round(avg_sentence_length, 1),
        "avg_word_length": round(avg_word_length, 1),
        "long_word_ratio": round(long_word_ratio, 1),
        "difficult_word_ratio": round(difficult_word_ratio, 1),
        "lexical_diversity": round(lexical_diversity, 1),
        "flesch": round(flesch, 1),
        "difficulty_score": score,
        "level": level,
        "toeic": toeic,
        "comment": comment,
        "keywords": most_common,
    }



def display_result(result: dict):
    st.subheader("分析結果")

    col1, col2, col3 = st.columns(3)
    col1.metric("難易度スコア", f"{result['difficulty_score']} / 100")
    col2.metric("判定", result["level"])
    col3.metric("目安", result["toeic"])

    st.write(f"**コメント:** {result['comment']}")

    metrics = pd.DataFrame({
        "項目": [
            "単語数",
            "文数",
            "異なり語数",
            "平均文長",
            "平均単語長",
            "長い単語の割合",
            "難しめの単語の割合",
            "語彙の多様性",
            "Flesch Reading Ease"
        ],
        "結果": [
            result["word_count"],
            result["sentence_count"],
            result["unique_words"],
            f"{result['avg_sentence_length']} 語/文",
            f"{result['avg_word_length']} 文字",
            f"{result['long_word_ratio']}%",
            f"{result['difficult_word_ratio']}%",
            f"{result['lexical_diversity']}%",
            result["flesch"]
        ]
    })

    st.dataframe(metrics, use_container_width=True, hide_index=True)

    if result["keywords"]:
        st.subheader("頻出キーワード候補")
        kw_df = pd.DataFrame(result["keywords"], columns=["単語", "出現回数"])
        st.dataframe(kw_df, use_container_width=True, hide_index=True)

    st.caption("注：TOEIC目安は独自の簡易判定です。公式な換算ではありません。")


st.set_page_config(page_title="英文ニュース難易度判定ツール", page_icon="📘", layout="wide")

st.title("📘 英文ニュース難易度判定ツール")
st.write("BBCなどの英文記事URL、または英文テキストを入力すると、語彙・文の長さ・読みやすさから難易度を判定します。")

tab_url, tab_text = st.tabs(["URLから分析", "英文を直接入力"])

with tab_url:
    url = st.text_input("記事URLを入力してください", placeholder="https://www.bbc.com/news/...")
    analyze_url = st.button("URLを分析する", type="primary")

    if analyze_url:
        if not url.strip():
            st.warning("URLを入力してください。")
        else:
            try:
                with st.spinner("記事本文を取得しています..."):
                    title, text = fetch_article_text(url.strip())

                if len(text.split()) < 50:
                    st.error("本文を十分に取得できませんでした。記事本文をコピーして「英文を直接入力」タブで試してください。")
                else:
                    st.subheader("取得した記事")
                    if title:
                        st.write(f"**タイトル:** {title}")
                    with st.expander("取得した本文を確認する"):
                        st.write(text[:5000] + ("..." if len(text) > 5000 else ""))

                    result = analyze_text(text)
                    display_result(result)

            except Exception as e:
                st.error(f"記事の取得に失敗しました: {e}")
                st.info("サイト側の制限やページ構造によって取得できない場合があります。その場合は本文を直接貼り付けてください。")


with tab_text:
    sample = """The global economy is facing uncertainty as inflation remains high and central banks continue to adjust interest rates. Many households are trying to reduce spending, while companies are reviewing their investment plans."""
    text_input = st.text_area("英文を貼り付けてください", value=sample, height=220)
    analyze_text_button = st.button("英文を分析する", type="primary")

    if analyze_text_button:
        if len(text_input.split()) < 10:
            st.warning("もう少し長い英文を入力してください。")
        else:
            result = analyze_text(text_input)
            display_result(result)
