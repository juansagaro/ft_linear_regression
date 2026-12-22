import matplotlib.pyplot as plt
from predict import estimate_price, load_thetas
from train import load_data

def plot_regression(km, price, theta0, theta1):
    plt.scatter(km, price, color="steelblue", label="Real data")

    x_min, x_max = min(km), max(km)
    line_x = [x_min, x_max]
    line_y = [estimate_price(x, theta0, theta1) for x in line_x]
    plt.plot(line_x, line_y, color="tomato", linewidth=2, label="Regression line")

    plt.title("Car Price vs Mileage")
    plt.xlabel("Mileage (km)")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.savefig("regression.png", dpi=150)
    plt.show()

def main():
    km, price = load_data()
    theta0, theta1 = load_thetas()
    plot_regression(km, price, theta0, theta1)

if __name__ == "__main__":
    main()
