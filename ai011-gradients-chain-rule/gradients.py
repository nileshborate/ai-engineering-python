"""AI011: gradients and the chain rule, with several examples."""
import math

import sympy as sp


def grad(f, point, h=1e-6):
    """Numerical gradient: nudge one input at a time, keep the others frozen."""
    g = []
    for i in range(len(point)):
        up = list(point)
        up[i] += h
        g.append((f(*up) - f(*point)) / h)
    return g


# 1. The gradient of a bowl, f = x^2 + 3y^2, at the point (1, 2)
bowl = lambda x, y: x ** 2 + 3 * y ** 2
print("numerical gradient at (1, 2):", [round(v, 3) for v in grad(bowl, (1, 2))])

x, y = sp.symbols("x y")
f = x ** 2 + 3 * y ** 2
g = [sp.diff(f, v) for v in (x, y)]
print("exact gradient:", g, " at (1, 2):", [d.subs({x: 1, y: 2}) for d in g])
print("steepness (length):", round(math.hypot(2, 12), 2))

# 2. Gradient descent on the bowl: step against the gradient
px, py, lr = 1.0, 2.0, 0.1
for step in range(1, 4):
    gx, gy = 2 * px, 6 * py
    px, py = px - lr * gx, py - lr * gy
    print(f"step {step}: ({px:.3f}, {py:.3f})  height = {bowl(px, py):.3f}")

# 3. Learning rate: too small, just right, too big (f = x^2, start at 4)
for lr in (0.1, 0.5, 1.1):
    v, path = 4.0, []
    for _ in range(3):
        v = v - lr * 2 * v
        path.append(round(v, 2))
    print(f"lr = {lr}: {path}")

# 4. Chain rule: y = (3x + 1)^2
print("d/dx (3x+1)^2 =", sp.factor(sp.diff((3 * x + 1) ** 2, x)), " at x = 1:", sp.diff((3 * x + 1) ** 2, x).subs(x, 1))

# 5. A tiny neuron: p = w*x + b, loss = (p - y)^2. Data x = 2, y = 6
w, b, xd, yd = 1.0, 0.0, 2.0, 6.0
p = w * xd + b
dL_dp = 2 * (p - yd)
dL_dw, dL_db = dL_dp * xd, dL_dp * 1
print("dL/dw =", dL_dw, " dL/db =", dL_db)
w, b = w - 0.05 * dL_dw, b - 0.05 * dL_db
print("after one step: w =", round(w, 2), " b =", round(b, 2))

# 6. Two layers: h = w1*x, p = w2*h, loss = (p - y)^2. Backward pass by hand
w1, w2, xd, yd = 2.0, 3.0, 1.0, 10.0
h = w1 * xd
p = w2 * h
loss = (p - yd) ** 2
dL_dp = 2 * (p - yd)
dL_dw2 = dL_dp * h
dL_dh = dL_dp * w2
dL_dw1 = dL_dh * xd
print("forward: h =", h, " p =", p, " loss =", loss)
print("backward: dL/dw2 =", dL_dw2, " dL/dw1 =", dL_dw1)

# Check the chain rule with the numerical gradient
two = lambda a, c: (c * a * xd - yd) ** 2
print("numerical check:", [round(v, 2) for v in grad(two, (w1, w2))])
w1, w2 = w1 - 0.01 * dL_dw1, w2 - 0.01 * dL_dw2
print("after one step: loss =", round((w2 * w1 * xd - yd) ** 2, 2))

# 7. Vanishing gradient: multiply the biggest sigmoid slope, 0.25, through 10 layers
print("0.25 ** 10 =", 0.25 ** 10)
