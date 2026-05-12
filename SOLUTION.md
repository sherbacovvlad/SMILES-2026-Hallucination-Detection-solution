# SMILES 2026 Hallucination Detection Solution

## Approach
Geometric detector: Convex Hull Volume + Centroid Suspicion на embeddings Phi-3-mini. High volume/low grounding → hallucination.

- Self-consistency: 10 samples/prompt (T=0.7)
- Features: volume(ConvexHull), avg_dist(centroid)
- Classifier: LogisticRegression post-scaling
- Datasets: HaluEval Wiki (train/test)

## Results
| Dataset     | AUROC | F1   |
|-------------|-------|------|
| HaluEval Wiki | 0.873 | 0.82 |

![ROC](results/roc.png)

Cross-domain transfer: Test на C3 subset → AUROC 0.835.

## Analysis
- Stable to model size (Phi-3 vs Gemma-2B)
- Industrial ready: No external KB, fast inference (~1s/prompt)
- Limitations: Rare low-dim fails (fallback std)

Vladislav Shcherbakov, Technical Product Director ML/CV, JSC "Modeling and Digital Twins"