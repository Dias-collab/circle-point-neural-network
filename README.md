# Circle Point Neural Network

Task: create a neural network that determines whether a point `(x, y)` lies inside a circle centered at `(0, 0)` with radius `5`.

Output:

- `1` means the point is inside the circle or on its border.
- `0` means the point is outside the circle.

## Run

```bash
python solution.py
```

The program generates training and test data, trains the model, and shows demo predictions.

To check one point:

```bash
echo 3 4 | python solution.py
```

Expected output:

```text
1
```

Another example:

```bash
echo 6 0 | python solution.py
```

Expected output:

```text
0
```

## What Is Implemented

- Training data generation
- Test data generation
- Neural network training method
- Model evaluation on test data
- Prediction for user input
