"""AI007: matrices, matrix times vector, matrix times matrix, a tiny layer."""
import numpy as np

# 1. A matrix is a table of numbers: rows x columns
A = np.array([[2, 0],
              [0, 1]])
print("Shape of A:", A.shape)

# 2. Matrix times vector: each row makes a dot product with the vector
v = np.array([3, 4])
print("A @ v =", A @ v)          # [2*3 + 0*4, 0*3 + 1*4] = [6, 4]

# 3. Matrices move space
rotate = np.array([[0, -1],
                   [1, 0]])      # turn 90 degrees to the left
shear = np.array([[1, 1],
                  [0, 1]])       # push the top to the right
print("rotate @ v =", rotate @ v)
print("shear @ v  =", shear @ v)

# 4. Matrix times matrix: two moves in one matrix (order matters)
print("rotate @ shear =\n", rotate @ shear)
print("shear @ rotate =\n", shear @ rotate)

# 5. A tiny neural network layer: 3 inputs -> 2 outputs
x = np.array([1.0, 2.0, 3.0])
W = np.array([[0.5, -1.0, 0.2],
              [0.1, 0.3, 0.4]])
b = np.array([0.1, -0.2])
print("W shape:", W.shape, " x shape:", x.shape)
print("layer output W @ x + b =", W @ x + b)
