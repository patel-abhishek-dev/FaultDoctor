def calculate_average(records):
    return sum(records) / len(records)

if __name__ == "__main__":
    print("Calculating the average of an empty record set...")
    result = calculate_average([])
    print(f"Average: {result}")