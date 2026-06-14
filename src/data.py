"""Data loading and preprocessing."""

import os
import pandas as pd
from ucimlrepo import fetch_ucirepo


def get_real_data():
    cache_dir = "./data"  # relative to the python kernel
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, "real_dataset.csv")

    if os.path.exists(cache_file):
        print("Loading dataset from cache...")
        data = pd.read_csv(cache_file)
        print("Dataset loaded from cache")
    else:
        print("Fetching dataset...")
        # https://archive-beta.ics.uci.edu/dataset/2/adult
        data = fetch_ucirepo(id=2)
        print("Dataset fetch completed")

        print("Caching dataset to file...")
        data.data.original.to_csv(cache_file, index=False)
        print("Dataset cached")

    return data
