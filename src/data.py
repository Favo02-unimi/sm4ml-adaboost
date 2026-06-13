"""Data loading and preprocessing."""

from ucimlrepo import fetch_ucirepo

print("Fetching dataset...")

# https://archive-beta.ics.uci.edu/dataset/2/adult
adult = fetch_ucirepo(id=2)

print("Dataset fetch completed")

print(adult.variables)
