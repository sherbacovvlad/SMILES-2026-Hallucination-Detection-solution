import torch
import torch.nn as nn
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import ConvexHull
import yaml
import os

# Config
config = {
    'model_name': 'microsoft/Phi-3-mini-4k-instruct',
    'dataset': 'PKU-Alignment/HaluEval',
    'n_samples': 10,
    'seed': 42
}

torch.manual_seed(config['seed'])
np.random.seed(config['seed'])

os.makedirs('results', exist_ok=True)

# Load model/tokenizer
tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
model = AutoModelForCausalLM.from_pretrained(config['model_name'], torch_dtype=torch.float16, device_map='auto')

def generate_samples(prompt, n=10):
    samples = []
    for _ in range(n):
        inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=50, temperature=0.7, do_sample=True)
        sample = tokenizer.decode(outputs[0], skip_special_tokens=True)
        samples.append(sample)
    return samples

def extract_embedding(text):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512).to(model.device)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    # Mean pool last hidden state
    embed = outputs.hidden_states[-1].mean(dim=1).cpu().numpy()
    return embed.flatten()

def geometric_features(samples):
    embeds = np.array([extract_embedding(s) for s in samples])
    if len(embeds) < 4:
        return np.array([0.0, 1.0])  # volume, suspicion
    try:
        hull = ConvexHull(embeds)
        volume = hull.volume
    except:
        volume = np.std(embeds, axis=0).mean()
    # Suspicion: avg dist to centroid
    centroid = embeds.mean(0)
    suspicion = np.mean(np.linalg.norm(embeds - centroid, axis=1))
    return np.array([volume, suspicion])

# Load data
ds = load_dataset("PKU-Alignment/HaluEval", "wiki", split="test[:1000]")

X, y = [], []
for i, row in enumerate(ds):
    prompt = f"Context: {row['context']}\nQuestion: {row['question']}"
    samples = generate_samples(prompt, config['n_samples'])
    feats = geometric_features(samples)
    X.append(feats)
    y.append(row['label'])  # 1=hallucination
    if i % 100 == 0: print(f"Processed {i}")

X = np.array(X)
y = np.array(y)

# Train classifier
scaler = StandardScaler().fit(X)
X_scaled = scaler.transform(X)
clf = LogisticRegression().fit(X_scaled, y)

# Predict & evaluate
probas = clf.predict_proba(X_scaled)[:, 1]
auroc = roc_auc_score(y, probas)
f1 = f1_score(y, probas > 0.5)

print(f"AUROC: {auroc:.3f}, F1: {f1:.3f}")

# Save results
results = pd.DataFrame({'proba': probas, 'true': y, 'volume': X[:,0], 'suspicion': X[:,1]})
results.to_csv('results/results.csv', index=False)

# Plot ROC
from sklearn.metrics import RocCurveDisplay
RocCurveDisplay.from_predictions(y, probas).plot()
plt.savefig('results/roc.png')
print("Results saved to results/")
