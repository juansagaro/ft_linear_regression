import json
import sys

THETAS_FILE = "data/thetas.json"

def load_thetas(filename: str = THETAS_FILE) -> tuple[float, float]:
    """Load theta0 and theta1 from a JSON file. Defaults to (0.0, 0.0)."""
    try:
        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)
            theta0 = float(data.get("theta0", 0.0))
            theta1 = float(data.get("theta1", 0.0))
            return theta0, theta1
    except (FileNotFoundError, json.JSONDecodeError, ValueError, TypeError):
        return 0.0, 0.0

def estimate_price(mileage: float, theta0: float, theta1: float) -> float:
    """Linear regression hypothesis: theta0 + (theta1 * mileage)."""
    return theta0 + (theta1 * mileage)

def main() -> None:
    theta0, theta1 = load_thetas()

    try:
        raw_input = input("Enter a mileage (km): ").strip()
        mileage = float(raw_input)
    except ValueError:
        print("Error: please enter a valid numeric value.", file=sys.stderr)
        sys.exit(1)
    except (EOFError, KeyboardInterrupt):
        print("\nAborted.")
        sys.exit(0)

    if mileage < 0:
        print("Error: mileage cannot be negative.", file=sys.stderr)
        sys.exit(1)

    price = estimate_price(mileage, theta0, theta1)

    if price < 0:
        print(
            f"Estimated price for {mileage:,.2f} km: 0.00 "
            f"(raw linear estimate was {price:,.2f}, clamped to 0)."
        )
    else:
        print(f"Estimated price for {mileage:,.2f} km: {price:,.2f}")

if __name__ == "__main__":
    main()
