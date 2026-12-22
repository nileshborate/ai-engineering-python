"""AI006: vectors, norms, dot product and cosine similarity."""
import numpy as np

# Movie taste: [action, comedy, romance], score 0 to 5
ravi = np.array([5, 1, 0])
priya = np.array([4, 2, 0])
amit = np.array([0, 1, 5])

# 1. Norm = length of the vector
print("Length of ravi :", round(np.linalg.norm(ravi), 3))

# 2. Unit vector = same direction, length 1
unit = ravi / np.linalg.norm(ravi)
print("Unit vector    :", unit.round(3), "length", round(np.linalg.norm(unit), 3))

# 3. Dot product = multiply matching numbers, then add
print("ravi . priya   :", ravi @ priya)
print("ravi . amit    :", ravi @ amit)


# 4. Cosine similarity = dot product / (length * length)
def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


print("cos(ravi, priya):", round(cosine(ravi, priya), 3))
print("cos(ravi, amit) :", round(cosine(ravi, amit), 3))

# 5. Length does not change the cosine
short_doc = np.array([2, 1])
long_doc = np.array([20, 10])
print("cos(short, long):", round(cosine(short_doc, long_doc), 3))
