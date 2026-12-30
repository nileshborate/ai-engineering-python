"""AI009: SVD with several examples: geometry, ratings, image compression."""
import numpy as np

np.set_printoptions(precision=3, suppress=True)

# 1. Any matrix = U @ S @ Vt  (rotate, stretch, rotate)
A = np.array([[3.0, 0.0],
              [4.0, 5.0]])
U, s, Vt = np.linalg.svd(A)
print("singular values:", s)
print("U:\n", U)
print("Vt:\n", Vt)
print("rebuilt A:\n", U @ np.diag(s) @ Vt)

# 2. A circle becomes an ellipse: longest stretch = biggest singular value
angles = np.linspace(0, 2 * np.pi, 360)
circle = np.stack([np.cos(angles), np.sin(angles)])
lengths = np.linalg.norm(A @ circle, axis=0)
print("longest:", lengths.max().round(3), " shortest:", lengths.min().round(3))

# 3. Works for any shape, even non-square: 5 users x 4 movies (ratings 1-5)
ratings = np.array([[5, 5, 1, 1],    # Ravi: action fan
                    [4, 5, 1, 2],    # Priya: action fan
                    [1, 1, 5, 5],    # Amit: romance fan
                    [2, 1, 4, 5],    # Neha: romance fan
                    [5, 4, 4, 5]])   # Sam: likes everything
U2, s2, Vt2 = np.linalg.svd(ratings)
print("ratings singular values:", s2)
print("taste 2 for each movie:", Vt2[1])

# 4. Keep only the top k parts: a low-rank approximation
k = 2
approx = U2[:, :k] @ np.diag(s2[:k]) @ Vt2[:k]
print("rank-2 ratings:\n", approx.round(1))

# 5. Image compression: a 200 x 200 grayscale picture
y, x = np.mgrid[0:200, 0:200]
img = 0.3 + 0.4 * (x / 200)                                  # soft background
img[(x - 100) ** 2 + (y - 90) ** 2 < 60 ** 2] = 0.9            # face
img[(x - 78) ** 2 + (y - 75) ** 2 < 8 ** 2] = 0.1              # left eye
img[(x - 122) ** 2 + (y - 75) ** 2 < 8 ** 2] = 0.1             # right eye
img[(abs(x - 100) < 25) & (abs(y - 115) < 4)] = 0.1          # mouth
img[150:190, 60:140] = 0.6                                     # body
rng = np.random.default_rng(7)                                 # soft texture, like a real photo
for _ in range(40):
    cx, cy, r = rng.uniform(0, 200, 2).tolist() + [rng.uniform(5, 25)]
    img += 0.08 * rng.uniform(-1, 1) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / r ** 2)

U3, s3, Vt3 = np.linalg.svd(img)
for k in (1, 5, 20, 50):
    approx = U3[:, :k] @ np.diag(s3[:k]) @ Vt3[:k]
    error = np.linalg.norm(img - approx) / np.linalg.norm(img) * 100
    numbers = k * (200 + 200 + 1)
    print(f"k={k:2}: error {error:5.1f}%   numbers {numbers:6}  vs 40000  ({numbers / 400:.0f}%)")
