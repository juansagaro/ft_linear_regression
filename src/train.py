import csv
import json
import sys

DATA_FILE = "data/data.csv"
THETAS_FILE = "data/thetas.json"

def load_data(path: str = DATA_FILE):
    km = []
    price = []

    try:
        with open(path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not row.get("km") or not row.get("price"):
                    continue
                km.append(float(row["km"]))
                price.append(float(row["price"]))
    except (FileNotFoundError, ValueError) as e:
        print(f"Error reading {path}: {e}")
        sys.exit(1)

    if not km:
        print("Dataset is empty.")
        sys.exit(1)

    return km, price

def normalize(values):
    v_min = min(values)
    v_max = max(values)
    v_range = v_max - v_min

    if v_range == 0:
        print("Cannot normalize: all values are identical.")
        sys.exit(1)

    scaled = [(x - v_min) / v_range for x in values]
    return scaled, v_min, v_max

def gradient_descent(km, price, learning_rate=0.1, iterations=1000):
    m = len(km)
    theta0 = 0.0
    theta1 = 0.0

    for _ in range(iterations):
        sum_error = 0.0
        sum_error_km = 0.0

        for i in range(m):
            estimate = theta0 + (theta1 * km[i])
            error = estimate - price[i]
            sum_error += error
            sum_error_km += error * km[i]

        tmp_theta0 = learning_rate * (sum_error / m)
        tmp_theta1 = learning_rate * (sum_error_km / m)

        theta0 -= tmp_theta0
        theta1 -= tmp_theta1

    return theta0, theta1

def denormalize(theta0, theta1, km_min, km_max):
    km_range = km_max - km_min
    theta1_real = theta1 / km_range
    theta0_real = theta0 - (theta1_real * km_min)
    return theta0_real, theta1_real

def save_thetas(theta0, theta1, path: str = THETAS_FILE):
    with open(path, "w") as f:
        json.dump({"theta0": theta0, "theta1": theta1}, f, indent=2)

def main():
    km, price = load_data()
    km_norm, km_min, km_max = normalize(km)

    theta0_norm, theta1_norm = gradient_descent(km_norm, price)
    theta0, theta1 = denormalize(theta0_norm, theta1_norm, km_min, km_max)

    save_thetas(theta0, theta1)
    print(f"Training complete. Saved: theta0 = {theta0:.4f}, theta1 = {theta1:.6f}")

if __name__ == "__main__":
    main()
