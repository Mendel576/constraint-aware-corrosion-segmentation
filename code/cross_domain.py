import itertools
import pandas as pd


def generate_cross_domain_pairs(datasets):
    experiments = []
    for source, target in itertools.permutations(datasets, 2):
        experiments.append({
            "source_dataset": source,
            "target_dataset": target,
            "experiment_type": "cross_domain",
        })
    return pd.DataFrame(experiments)
