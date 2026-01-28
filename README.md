
Spotify Two-Tower Recommendation System (SDE-3 / Applied ML level)

Includes:
- Two-Tower Retrieval Model
- FAISS HNSW ANN Index
- Recall@K Validation
- Metrics beyond loss (coverage, entropy, long-tail recall, popularity bias)
- Online vs Offline Metric Mismatch Simulation
- A/B Test Simulation

Run:
pip install -r requirements.txt
python training/train_two_tower.py
python evaluation/offline_eval.py
python abtest/ab_simulation.py
