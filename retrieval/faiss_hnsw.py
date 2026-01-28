
import faiss
import numpy as np

class FaissHNSW:
    def __init__(self, dim, M=32):
        self.index = faiss.IndexHNSWFlat(dim, M)

    def build(self, item_embs):
        faiss.normalize_L2(item_embs)
        self.index.add(item_embs)

    def search(self, user_embs, k):
        faiss.normalize_L2(user_embs)
        _, I = self.index.search(user_embs, k)
        return I
