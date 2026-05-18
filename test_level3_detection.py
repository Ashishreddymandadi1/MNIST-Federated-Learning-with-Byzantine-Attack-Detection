"""Quick test of the detection logic"""
import torch
from collections import OrderedDict

# Simulate the detection function
def flatten_params(p):
    return torch.cat([v.flatten() for v in p.values()])

def cosine_similarity(a, b):
    fa, fb = flatten_params(a), flatten_params(b)
    denom = (fa.norm() * fb.norm()).item()
    if denom == 0:
        return 0.0
    return float(torch.dot(fa, fb).item() / denom)

def detect_malicious(updates, sim_threshold=0.3):
    all_cids = list(updates.keys())
    if len(all_cids) < 3:
        return []
    
    pairwise_sims = {cid: [] for cid in all_cids}
    for i, cid1 in enumerate(all_cids):
        for cid2 in all_cids[i+1:]:
            sim = cosine_similarity(updates[cid1], updates[cid2])
            pairwise_sims[cid1].append(sim)
            pairwise_sims[cid2].append(sim)
    
    avg_sims = {}
    for cid in all_cids:
        avg_sims[cid] = sum(pairwise_sims[cid]) / len(pairwise_sims[cid]) if pairwise_sims[cid] else 0.0
    
    sorted_by_avg_sim = sorted(avg_sims.items(), key=lambda x: x[1])
    min_avg_sim = sorted_by_avg_sim[0][1]
    max_avg_sim = sorted_by_avg_sim[-1][1]
    
    print(f"Average similarities: {avg_sims}")
    print(f"Min: {min_avg_sim:.4f}, Max: {max_avg_sim:.4f}, Gap: {max_avg_sim - min_avg_sim:.4f}")
    
    if min_avg_sim < sim_threshold and (max_avg_sim - min_avg_sim) > 0.3:
        threshold = min(sim_threshold, min_avg_sim + 0.1)
        suspects = [cid for cid, avg_sim in avg_sims.items() if avg_sim <= threshold]
        if len(suspects) <= len(all_cids) // 3:
            return suspects
        else:
            return [sorted_by_avg_sim[0][0]]
    
    return []

# Test: 9 normal updates + 1 random noise
print("Testing detection with 9 normal updates + 1 random noise:")
updates = {}
for i in range(9):
    updates[i] = OrderedDict([('w', torch.randn(10, 10) * 0.1 + torch.ones(10, 10) * 0.5)])
updates[7] = OrderedDict([('w', torch.randn(10, 10) * 10)])  # Random noise

suspects = detect_malicious(updates)
print(f"Detected suspects: {suspects}")
print(f"Expected: [7] (malicious client)")
print(f"Success: {suspects == [7]}")

