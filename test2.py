def get_discount(user):
    # Bug 1: 'discount' key does not exist in the dictionary
    return user["discount"]

def get_average_price(prices):
    # Bug 2: Dividing by zero when the list is empty
    return sum(prices) / len(prices)

if __name__ == "__main__":
    print("Starting checkout...")
    customer = {"name": "Rahul"}
    cart = []

    d = get_discount(customer)
    avg = get_average_price(cart)
    print("Checkout complete!", d, avg)