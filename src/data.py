"""Data loading and preprocessing."""

from ucimlrepo import fetch_ucirepo


def get_real_data():
    print("Fetching dataset...")

    # https://archive-beta.ics.uci.edu/dataset/2/adult
    data = fetch_ucirepo(id=2)

    print("Dataset fetch completed")

    print(data.variables)
    return data
