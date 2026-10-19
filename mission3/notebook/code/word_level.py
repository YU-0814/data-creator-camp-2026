"""TF-IDF + LR: 증상별 상위 조각, Val 증상별 결과, 양성 가중치(없음, neg÷pos, √(neg÷pos)) 비교."""
import os
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from finetune_encoder_cls import BASE, CLASSES, load

R = f"{BASE}/results/tfidf"
os.makedirs(R, exist_ok=True)
tr, Yt = load("train"); va, Yv = load("val")

# 증상별 양성 가중치 w = neg÷pos, √(neg÷pos) (판정은 P>=0.5 그대로)
pos = Yt.sum(0)
w = (len(Yt) - pos) / pos
pd.DataFrame({"pos_rate": pos / len(Yt), "w_negpos": w, "th_negpos": 1 / (1 + w), "w_sqrt": np.sqrt(w), "th_sqrt": 1 / (1 + np.sqrt(w))},
             index=CLASSES).to_csv(f"{BASE}/results/positive_weights.csv", encoding="utf-8-sig")
Yt, Yv = Yt.astype(int), Yv.astype(int)

# TF-IDF (공식 train_tfidf.py와 같은 설정)
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True)
Xtr, Xva = vec.fit_transform(tr.text), vec.transform(va.text)
for M in (Xtr, Xva):
    M.sum_duplicates()
vocab = np.array([v.strip() for v in vec.get_feature_names_out()])

# 라벨 있는/없는 통화의 평균 TF-IDF 차이 상위 조각
B = (Xtr > 0).astype(np.float32)  # 등장 여부
rows = []
for i, c in enumerate(CLASSES):
    pos, neg = Yt[:, i] == 1, Yt[:, i] == 0
    d = np.asarray(Xtr[pos].mean(0)).ravel() - np.asarray(Xtr[neg].mean(0)).ravel()
    seen, k = [], 0
    for j in np.argsort(-d):
        g = vocab[j]
        if any(g in s or s in g for s in seen):  # 더 높은 순위 조각을 포함하거나 그 안에 들어가는 조각은 뺀다
            seen.append(g); continue
        seen.append(g); k += 1
        rows.append(dict(symptom=c, rank=k, ngram=g, tfidf_diff=d[j],
                         pos_rate=float(B[pos][:, j].mean()) * 100, neg_rate=float(B[neg][:, j].mean()) * 100))
        if k == 10:
            break
pd.DataFrame(rows).to_csv(f"{R}/top_fragments.csv", index=False, encoding="utf-8-sig")

# Baseline: 양성 가중치 없음, P>=0.5
clf = OneVsRestClassifier(LogisticRegression(C=0.5, solver="liblinear", max_iter=2000), n_jobs=9).fit(Xtr, Yt)
pr = (clf.predict_proba(Xva) >= 0.5).astype(int)
df = pd.DataFrame({"p": precision_score(Yv, pr, average=None), "r": recall_score(Yv, pr, average=None),
                   "f1": f1_score(Yv, pr, average=None), "ratio": pr.sum(0) / Yv.sum(0)}, index=CLASSES).sort_values("f1", ascending=False)
df.to_csv(f"{R}/by_symptom.csv", encoding="utf-8-sig")
print(df.round(3).to_string(), "macro", round(f1_score(Yv, pr, average="macro"), 4))

# 양성 가중치만 바꾼 비교
pi = Yt.mean(0)
RULES = {"없음": np.ones(9), "음성÷양성": (1 - pi) / pi, "√(음성÷양성)": np.sqrt((1 - pi) / pi)}


def fit(j, w):
    lr = LogisticRegression(C=0.5, class_weight={0: 1.0, 1: float(w)}, solver="liblinear", max_iter=2000)
    return lr.fit(Xtr, Yt[:, j]).predict_proba(Xva)[:, 1]


rows = []
for name, W in RULES.items():
    P = np.column_stack(Parallel(n_jobs=9)(delayed(fit)(j, W[j]) for j in range(9)))
    pr = (P >= 0.5).astype(int)
    for j, c in enumerate(CLASSES):
        rows.append(dict(weight=name, symptom=c, pi=pi[j], w=W[j], cut=1 / (1 + W[j]),
                         precision=precision_score(Yv[:, j], pr[:, j], zero_division=0), recall=recall_score(Yv[:, j], pr[:, j]),
                         f1=f1_score(Yv[:, j], pr[:, j], zero_division=0), pred_over_true=pr[:, j].sum() / Yv[:, j].sum()))
    rows.append(dict(weight=name, symptom="macro", f1=f1_score(Yv, pr, average="macro", zero_division=0), pred_over_true=pr.sum() / Yv.sum()))
pd.DataFrame(rows).to_csv(f"{R}/by_weight.csv", index=False, encoding="utf-8-sig")
