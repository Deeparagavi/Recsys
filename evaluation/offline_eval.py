
import numpy as np
from retrieval.faiss_hnsw import FaissHNSW
from diagnostics.metrics import *

users = np.random.randn(500,64).astype("float32")
items = np.random.randn(3000,64).astype("float32")
gt = np.random.randint(0,3000,500)
pop = np.random.zipf(1.3,3000)

ann = FaissHNSW(64)
ann.build(items)
recs = ann.search(users, 10)

print("Recall@10:", recall_at_k(recs, gt, 10))
print("Coverage@10:", coverage_at_k(recs, len(items)))
print("Entropy:", entropy(recs))
print("LongTailRecall:", long_tail_recall(recs, pop))
print("PopularityBias:", popularity_bias(recs, pop))
