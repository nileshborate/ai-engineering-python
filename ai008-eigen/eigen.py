"""AI008: eigenvalues and eigenvectors with several examples."""
import numpy as np

np.set_printoptions(precision=3, suppress=True)

# 1. Check one arrow by hand: does A @ v stay on the same line?
A = np.array([[2, 1],
              [1, 2]])
for v in ([1, 1], [1, -1], [1, 0]):
    print(v, "->", A @ np.array(v))

# 2. Let NumPy find all eigenvalues and eigenvectors
values, vectors = np.linalg.eig(A)
values, vectors = np.real_if_close(values), np.real_if_close(vectors)  # drop +0j
print("eigenvalues :", values)
print("eigenvectors (columns):\n", vectors)

# 3. Proof: A @ v equals lambda * v for each pair
for i in range(2):
    v = vectors[:, i]
    print("A @ v =", A @ v, "  lambda * v =", values[i] * v)

# 4. More examples
examples = {
    "stretch": [[2, 0], [0, 1]],
    "mirror": [[1, 0], [0, -1]],
    "shear": [[1, 1], [0, 1]],
    "rotate 90": [[0, -1], [1, 0]],
}
for name, M in examples.items():
    print(f"{name:10} eigenvalues:", np.real_if_close(np.linalg.eig(np.array(M))[0]))

# 5. Trace and determinant checks
print("sum of eigenvalues:", values.sum(), " trace:", np.trace(A))
print("product of eigenvalues:", values.prod(), " det:", round(np.linalg.det(A), 3))

# 6. Two cities: every year 10% of Pune moves to Mumbai, 20% of Mumbai moves to Pune
move = np.array([[0.9, 0.2],
                 [0.1, 0.8]])
people = np.array([100.0, 0.0])   # start: all 100 people in Pune
for year in range(50):
    people = move @ people
print("after 50 years:", people)

vals, vecs = np.linalg.eig(move)
vals, vecs = np.real_if_close(vals), np.real_if_close(vecs)
steady = vecs[:, np.argmax(vals)]
print("eigenvalues:", vals, " steady state:", steady / steady.sum() * 100)
