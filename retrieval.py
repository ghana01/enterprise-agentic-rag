import math
import re
from collections import Counter

def tokens(text):
    return re.findall(r"\w+", text.lower())

def bm25(query, documents):
    corpus = [tokens(d) for d in documents]
    if not corpus:
        return []
    avg = sum(map(len, corpus)) / len(corpus) or 1
    scores = []
    for i, doc in enumerate(corpus):
        counts = Counter(doc)
        score = 0.0
        for term in set(tokens(query)):
            df = sum(term in d for d in corpus)
            idf = math.log(1 + (len(corpus)-df+0.5)/(df+0.5))
            tf = counts[term]
            score += idf * tf * 2.5 / (tf + 1.5*(0.25+0.75*len(doc)/avg))
        scores.append((i, score))
    return sorted(scores, key=lambda x: (-x[1], x[0]))

def fuse(rankings, k=60):
    scores = Counter()
    for ranking in rankings:
        for rank, doc_id in enumerate(dict.fromkeys(ranking), 1):
            scores[doc_id] += 1/(k+rank)
    return sorted(scores, key=lambda i: (-scores[i], i))

def metrics(rankings, relevant, k=5):
    if len(rankings) != len(relevant) or not rankings:
        raise ValueError("Expected aligned nonempty evaluation cases")
    recall, rr = [], []
    for ranking, gold in zip(rankings, relevant):
        gold = set(gold)
        if not gold:
            raise ValueError("Expected relevant document labels")
        recall.append(len(set(ranking[:k]) & gold)/len(gold))
        rr.append(next((1/i for i, doc in enumerate(ranking[:k], 1) if doc in gold), 0))
    return {"recall": sum(recall)/len(recall), "mrr": sum(rr)/len(rr)}
