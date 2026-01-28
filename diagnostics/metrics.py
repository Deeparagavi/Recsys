
import numpy as np
from collections import Counter

def recall_at_k(pred, gt, k):
    hit = 0
    for p,g in zip(pred,gt):
        hit += int(g in p[:k])
    return hit / len(gt)

def coverage_at_k(recs, n_items):
    return len(set(i for r in recs for i in r)) / n_items

def entropy(recs):
    flat = [i for r in recs for i in r]
    c = Counter(flat)
    p = np.array(list(c.values())) / len(flat)
    return float(-(p * np.log(p + 1e-9)).sum())

def long_tail_recall(recs, popularity):
    tail = set(np.argsort(popularity)[:int(0.2*len(popularity))])
    return sum(1 for r in recs for i in r if i in tail) / (len(recs)*len(recs[0]))

def popularity_bias(recs, popularity):
    return float(np.mean([popularity[i] for r in recs for i in r]))
