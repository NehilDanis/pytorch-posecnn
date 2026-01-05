from network import PoseCNN


if __name__ == "__main__":
    model = PoseCNN(num_classes=10)
    print(model)