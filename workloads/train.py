"""CPU smoke workload. Fit y = 3x on synthetic data."""
import time

weight = 0.0
xs = [i / 1000 for i in range(-1000, 1001)]
for epoch in range(10):
    loss = sum((weight*x - 3*x)**2 for x in xs) / len(xs)
    print(f'epoch={epoch} mse={loss:.6f}')
    weight -= sum((weight*x - 3*x)*x for x in xs) / len(xs)
    time.sleep(0.2)  # Make live log delivery observable.
