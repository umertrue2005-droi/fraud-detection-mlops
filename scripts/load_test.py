"""Send a stream of random transactions to the API so Grafana dashboards show live data.

    python scripts/load_test.py --url http://localhost:8000 --rps 10 --seconds 120
    python scripts/load_test.py --url http://$(minikube ip):30080
"""
import argparse
import random
import time
from collections import Counter

import requests


def random_tx():
    fraud = random.random() < 0.1
    if fraud:
        return {
            "distance_from_home": round(random.lognormvariate(3.4, 1.2), 2),
            "distance_from_last_transaction": round(random.lognormvariate(1.8, 1.2), 2),
            "ratio_to_median_purchase_price": round(random.lognormvariate(1.5, 0.7), 2),
            "repeat_retailer": int(random.random() < 0.85),
            "used_chip": int(random.random() < 0.25),
            "used_pin_number": int(random.random() < 0.03),
            "online_order": int(random.random() < 0.93),
        }
    return {
        "distance_from_home": round(random.lognormvariate(2.3, 1.1), 2),
        "distance_from_last_transaction": round(random.lognormvariate(0.5, 1.2), 2),
        "ratio_to_median_purchase_price": round(random.lognormvariate(-0.1, 0.7), 2),
        "repeat_retailer": int(random.random() < 0.88),
        "used_chip": int(random.random() < 0.36),
        "used_pin_number": int(random.random() < 0.11),
        "online_order": int(random.random() < 0.62),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--rps", type=float, default=10)
    p.add_argument("--seconds", type=int, default=120)
    a = p.parse_args()

    results, pods = Counter(), Counter()
    end = time.time() + a.seconds
    while time.time() < end:
        try:
            r = requests.post(  # new connection each time -> spread across pods
                f"{a.url}/predict", json=random_tx(), timeout=5).json()
            results[r["prediction"]] += 1
            pods[r["served_by"]] += 1
        except Exception as e:  # keep going during rollouts
            results["error"] += 1
            print("error:", e)
        time.sleep(1 / a.rps)
    print("Predictions:", dict(results))
    print("Served by pods:", dict(pods))


if __name__ == "__main__":
    main()
