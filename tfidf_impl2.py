#!/usr/bin/env python3
"""TF-IDF vectorizer and cosine similarity search."""
import sys, math
from collections import Counter

class TfIdf:
    def __init__(self): self.idf = {}; self.vocab = []
    def fit(self, docs):
        self.docs = docs; n = len(docs); df = Counter()
        for doc in docs:
            for w in set(doc.lower().split()): df[w] += 1
        self.vocab = sorted(df.keys())
        self.w2i = {w:i for i,w in enumerate(self.vocab)}
        self.idf = {w: math.log(n/(df[w]+1))+1 for w in self.vocab}
        self.vectors = [self._tfidf(doc) for doc in docs]
    def _tfidf(self, doc):
        tf = Counter(doc.lower().split()); n = len(doc.split())
        vec = [0]*len(self.vocab)
        for w, c in tf.items():
            if w in self.w2i: vec[self.w2i[w]] = (c/n) * self.idf.get(w, 0)
        return vec
    def search(self, query, top=3):
        qv = self._tfidf(query); scores = []
        for i, dv in enumerate(self.vectors):
            cos = self._cosine(qv, dv); scores.append((cos, i))
        return sorted(scores, reverse=True)[:top]
    def _cosine(self, a, b):
        dot = sum(x*y for x,y in zip(a,b))
        na = math.sqrt(sum(x**2 for x in a))+1e-10
        nb = math.sqrt(sum(x**2 for x in b))+1e-10
        return dot/(na*nb)

def main():
    docs = ["the cat sat on the mat","the dog played in the park","cats and dogs are common pets","the bird flew over the house","a fish swam in the pond"]
    tfidf = TfIdf(); tfidf.fit(docs)
    results = tfidf.search("cat dog pet")
    print("Query: 'cat dog pet'")
    for score, idx in results: print(f"  {score:.3f}: {docs[idx]}")

if __name__ == "__main__": main()
