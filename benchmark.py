"""The speed table in the README: python benchmark.py"""

import math
import re
import time

import numpy as np
import pandas as pd

from pandarallel2 import pandarallel

RANDOM = np.random.default_rng(0)
NUMBERS = pd.DataFrame({"a": RANDOM.random(500_000), "b": RANDOM.random(500_000)})
TEXT = pd.Series([f"Order {i}: call +91-{i:010d}, mail user{i}@example.com" for i in range(400_000)])
SALES = pd.DataFrame({"shop": RANDOM.integers(0, 5000, 250_000), "price": RANDOM.random(250_000), "sold": 1.0})


def formula(row):
    return math.sin(row.a**2) + math.sin(row.b**2)


def summary(row):
    return pd.Series({"sum": row.a + row.b, "difference": row.a - row.b})


def tidy(text):
    return " ".join(sorted(set(re.findall(r"[a-z]+", text.lower()))))


def best_five(shop):
    best = shop.nlargest(5, "price")
    return (best.price * best.sold).sum() / shop.price.sum()


def spread(window):
    return max(window) - sorted(window)[len(window) // 2]


def wait(x):
    time.sleep(0.01)  # like a small web request
    return x


def add_one(x):
    return x + 1


JOBS = {
    "Formula on 500,000 rows": lambda name: getattr(NUMBERS, name)(formula, axis=1),
    "20,000 rows, each gives a Series": lambda name: getattr(NUMBERS[:20_000], name)(summary, axis=1),
    "Clean up 400,000 texts": lambda name: getattr(TEXT, name)(tidy),
    "5,000 groups": lambda name: getattr(SALES.groupby("shop"), name)(best_five),
    "200,000 rolling windows": lambda name: getattr(NUMBERS.a[:200_000].rolling(20), name)(spread),
    "500 waits of 10 ms": lambda name: getattr(NUMBERS.a[:500], name)(wait),
    "`x + 1` on 500,000 numbers": lambda name: getattr(NUMBERS.a, name)(add_one),
}


def measure(job, name):
    """The time of the faster of two runs in seconds, and the result."""
    times = []
    for _ in range(2):
        start = time.perf_counter()
        result = job(name)
        times.append(time.perf_counter() - start)
    return min(times), result


pandarallel.initialize()
start = time.perf_counter()
NUMBERS.a[:100].parallel_apply(add_one)
print(f"The first call, which starts the workers: {time.perf_counter() - start:.1f} s")
print("| Job | pandas | Pandarallel 2 | Faster |\n|---|---|---|---|")
for title, job in JOBS.items():
    plain, expected = measure(job, "apply")
    parallel, result = measure(job, "parallel_apply")
    assert result.equals(expected)
    print(f"| {title} | {plain:.2f} s | {parallel:.2f} s | {plain / parallel:.1f}x |")
