import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# STEP 1: GENERATE DATASET
# ============================================================

np.random.seed(42)

m = 200  # total examples

# Class 0 — cluster around (2, 2)
X0 = np.random.randn(100, 2) + np.array([2, 2])

# Class 1 — cluster around (-2, -2)
X1 = np.random.randn(100, 2) + np.array([-2, -2])

# Stack and transpose → shape (2, 200)
X = np.vstack([X0, X1]).T
Y = np.array([0]*100 + [1]*100).reshape(1, 200)

print("X shape:", X.shape)  # (2, 200)
print("Y shape:", Y.shape)  # (1, 200)

# Visualize dataset
plt.figure(figsize=(6, 4))
plt.scatter(X[0, :100], X[1, :100], color='red',  label='Class 0')
plt.scatter(X[0, 100:], X[1, 100:], color='blue', label='Class 1')
plt.legend()
plt.title("Dataset")
plt.show()


# ============================================================
# STEP 2: SIGMOID FUNCTION
# ============================================================

def sigmoid(z):
    """
    Formula: 1 / (1 + e^(-z))
    Converts any number to range (0, 1)
    """
    return 1 / (1 + np.exp(-z))


# ============================================================
# STEP 3: INITIALIZE PARAMETERS
# ============================================================

def initialize_parameters():
    """
    Network: 2 inputs → 4 hidden neurons → 1 output

    W1: (4, 2) — 4 neurons, each takes 2 inputs
    b1: (4, 1) — one bias per neuron
    W2: (1, 4) — 1 output neuron, takes 4 inputs
    b2: (1, 1) — one bias for output
    """
    W1 = np.random.randn(4, 2) * 0.01  # small random values
    b1 = np.zeros((4, 1))

    W2 = np.random.randn(1, 4) * 0.01
    b2 = np.zeros((1, 1))

    return W1, b1, W2, b2


# ============================================================
# STEP 4: FORWARD PROPAGATION
# ============================================================

def forward_propagation(X, W1, b1, W2, b2):
    """
    Hidden layer:
        Z1 = W1 · X + b1    shape: (4, 200)
        A1 = sigmoid(Z1)    shape: (4, 200)

    Output layer:
        Z2 = W2 · A1 + b2   shape: (1, 200)
        A2 = sigmoid(Z2)    shape: (1, 200)  ← final predictions (probabilities)
    """
    Z1 = np.dot(W1, X) + b1   # (4,2)·(2,200) = (4,200)
    A1 = sigmoid(Z1)           # (4,200)

    Z2 = np.dot(W2, A1) + b2  # (1,4)·(4,200) = (1,200)
    A2 = sigmoid(Z2)           # (1,200)

    return Z1, A1, Z2, A2


# ============================================================
# STEP 5: COMPUTE COST
# ============================================================

def compute_cost(A2, Y):
    """
    Binary Cross Entropy:
    J = -(1/m) * sum( Y*log(A2) + (1-Y)*log(1-A2) )

    Small epsilon added to avoid log(0)
    """
    m = Y.shape[1]
    epsilon = 1e-8

    cost = -(1/m) * np.sum(
        Y * np.log(A2 + epsilon) + (1 - Y) * np.log(1 - A2 + epsilon)
    )

    return float(cost)


# ============================================================
# STEP 6: BACKWARD PROPAGATION
# ============================================================

def backward_propagation(X, Y, W1, W2, Z1, A1, A2):
    """
    We go BACKWARDS through the network using chain rule.

    Output layer:
        dZ2 = A2 - Y                         shape: (1, 200)
        dW2 = (1/m) * dZ2 · A1.T            shape: (1, 4)
        db2 = (1/m) * sum(dZ2)              shape: (1, 1)

    Hidden layer:
        dZ1 = W2.T · dZ2  *  A1*(1-A1)      shape: (4, 200)
              ↑ error flowing back   ↑ sigmoid derivative
        dW1 = (1/m) * dZ1 · X.T             shape: (4, 2)
        db1 = (1/m) * sum(dZ1)              shape: (4, 1)
    """
    m = Y.shape[1]

    # --- Output layer ---
    dZ2 = A2 - Y                                    # (1, 200)
    dW2 = (1/m) * np.dot(dZ2, A1.T)                # (1, 4)
    db2 = (1/m) * np.sum(dZ2, axis=1, keepdims=True)  # (1, 1)

    # --- Hidden layer ---
    sigmoid_derivative = A1 * (1 - A1)             # (4, 200)
    dZ1 = np.dot(W2.T, dZ2) * sigmoid_derivative   # (4, 200)
    dW1 = (1/m) * np.dot(dZ1, X.T)                 # (4, 2)
    db1 = (1/m) * np.sum(dZ1, axis=1, keepdims=True)  # (4, 1)

    return dW1, db1, dW2, db2


# ============================================================
# STEP 7: UPDATE PARAMETERS (GRADIENT DESCENT)
# ============================================================

def update_parameters(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    """
    Gradient Descent update rule:
    W = W - alpha * dW
    b = b - alpha * db

    alpha = learning rate
    """
    W1 = W1 - alpha * dW1
    b1 = b1 - alpha * db1
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2

    return W1, b1, W2, b2


# ============================================================
# STEP 8: PREDICT
# ============================================================

def predict(X, W1, b1, W2, b2):
    """
    Run forward prop, then:
    If probability >= 0.5 → class 1
    If probability <  0.5 → class 0
    """
    _, _, _, A2 = forward_propagation(X, W1, b1, W2, b2)
    predictions = (A2 >= 0.5).astype(int)
    return predictions


# ============================================================
# STEP 9: TRAINING LOOP
# ============================================================

def train(X, Y, iterations=10000, alpha=0.1):
    """
    Full training loop:
    1. Initialize parameters
    2. For each iteration:
       a. Forward propagation
       b. Compute cost
       c. Backward propagation
       d. Update parameters
    3. Return trained parameters
    """
    W1, b1, W2, b2 = initialize_parameters()
    costs = []

    for i in range(iterations):

        # Forward prop
        Z1, A1, Z2, A2 = forward_propagation(X, W1, b1, W2, b2)

        # Compute cost
        cost = compute_cost(A2, Y)

        # Backward prop
        dW1, db1, dW2, db2 = backward_propagation(X, Y, W1, W2, Z1, A1, A2)

        # Update parameters
        W1, b1, W2, b2 = update_parameters(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)

        # Print cost every 1000 iterations
        if i % 1000 == 0:
            costs.append(cost)
            print(f"Iteration {i:5d} | Cost: {cost:.6f}")

    # Plot cost curve
    plt.figure(figsize=(7, 4))
    plt.plot(costs)
    plt.xlabel("Iterations (x1000)")
    plt.ylabel("Cost")
    plt.title("Cost decreasing over time — model is learning!")
    plt.grid(True)
    plt.show()

    return W1, b1, W2, b2


# ============================================================
# STEP 10: RUN EVERYTHING
# ============================================================

# Train the model
W1, b1, W2, b2 = train(X, Y, iterations=10000, alpha=0.1)

# Check accuracy
predictions = predict(X, W1, b1, W2, b2)
accuracy = np.mean(predictions == Y) * 100
print(f"\nFinal Accuracy: {accuracy:.2f}%")