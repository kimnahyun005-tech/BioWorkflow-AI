
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "annotations_pilot80.xlsx"
OUTPUT_FILE = BASE_DIR / "results" / "similarity_review_top30.xlsx"

df = pd.read_excel(DATA_FILE, dtype=str).fillna("")

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 4)
)

X = vectorizer.fit_transform(df["text"])
similarity = cosine_similarity(X)

candidates = []

for i in range(len(df)):
    for j in range(i + 1, len(df)):
        score = float(similarity[i, j])

        candidates.append({
            "id_1": df.iloc[i]["id"],
            "text_1": df.iloc[i]["text"],
            "labels_1": df.iloc[i]["intent_labels"],
            "group_1": df.iloc[i]["scenario_group"],

            "id_2": df.iloc[j]["id"],
            "text_2": df.iloc[j]["text"],
            "labels_2": df.iloc[j]["intent_labels"],
            "group_2": df.iloc[j]["scenario_group"],

            "similarity": round(score, 4),

            "same_group": (
                df.iloc[i]["scenario_group"]
                == df.iloc[j]["scenario_group"]
            )
        })

result = pd.DataFrame(candidates)
result = result.sort_values(
    "similarity", ascending=False
)

top30 = result.head(30).copy()
top30["review_decision"] = ""
top30["review_note"] = ""

if OUTPUT_FILE.exists():
    raise SystemExit(
        f"검토 파일이 이미 존재해: {OUTPUT_FILE}"
    )

top30.to_excel(OUTPUT_FILE, index=False)

print("\n========== 유사 문장 분석 ==========")
print(f"전체 문장 수: {len(df)}")
print(f"전체 문장 쌍: {len(result)}")
print(f"최고 유사도: {result['similarity'].max():.4f}")

print("\n[유사도 구간별 문장 쌍]")
for threshold in [0.2, 0.3, 0.4, 0.45]:
    count = (result["similarity"] >= threshold).sum()
    print(f"{threshold:.2f} 이상: {count}개")

print("\n[유사도 상위 15개]")
print(
    top30[
        ["id_1", "id_2", "similarity", "same_group"]
    ].head(15).to_string(index=False)
)

print(f"\n검토 파일 저장: {OUTPUT_FILE}")
print("===================================")
