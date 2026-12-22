from predict import estimate_price, load_thetas
from train import load_data

def r2_score(actual, predicted):
    mean_y = sum(actual) / len(actual)
    ss_res = sum((y - y_hat) ** 2 for y, y_hat in zip(actual, predicted))
    ss_tot = sum((y - mean_y) ** 2 for y in actual)

    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return 1.0 - (ss_res / ss_tot)

def mae(actual, predicted):
    return sum(abs(y - y_hat) for y, y_hat in zip(actual, predicted)) / len(actual)

def main():
    km, price = load_data()
    theta0, theta1 = load_thetas()
    predicted = [estimate_price(x, theta0, theta1) for x in km]

    r2 = r2_score(price, predicted)
    error = mae(price, predicted)

    print(f"R² score: {r2:.4f} ({r2 * 100:.2f}%)")
    print(f"MAE:      {error:.2f}")

if __name__ == "__main__":
    main()
