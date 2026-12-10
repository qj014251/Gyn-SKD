"""Rank the fixed model candidates evaluated in the manuscript."""
from typing import Dict, Sequence

def select_best(summaries: Sequence[Dict], split: str) -> Dict:
    if not summaries:
        raise ValueError("No candidate summaries were supplied.")
    def key(item):
        return (-round(float(item.get(f"{split}_auc_mean", float("-inf"))), 3),
                float(item.get(f"{split}_auc_std", float("inf"))),
                -float(item.get(f"{split}_pr_auc_mean", float("-inf"))),
                str(item.get("code", "")))
    return sorted(summaries, key=key)[0]
