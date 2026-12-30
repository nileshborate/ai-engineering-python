"""AI010: derivatives and partial derivatives, with several examples."""
import sympy as sp


def slope(f, x, h=0.001):
    """Numerical derivative: rise over a tiny run."""
    return (f(x + h) - f(x)) / h


# 1. Slope of x squared at x = 3, with smaller and smaller steps
f = lambda x: x ** 2
for h in (1, 0.1, 0.01, 0.001):
    print(f"h = {h:<6} slope = {slope(f, 3, h):.4f}")

# 2. The exact answer with SymPy
x, y, w = sp.symbols("x y w")
print("d/dx x^2         =", sp.diff(x ** 2, x))
print("d/dx 3x^2 + 5x + 2 =", sp.diff(3 * x ** 2 + 5 * x + 2, x))

# 3. Find the minimum: where the slope is zero
g = (x - 3) ** 2 + 1
print("g'(x) =", sp.diff(g, x), "  zero at x =", sp.solve(sp.diff(g, x), x))

# 4. Shop profit: best price
profit = -2 * x ** 2 + 80 * x - 300
best = sp.solve(sp.diff(profit, x), x)[0]
print("best price:", best, "  profit:", profit.subs(x, best))

# 5. A tiny model y = w * x. Data: x = 2, y = 6. Loss = (2w - 6)^2
loss = (2 * w - 6) ** 2
dloss = sp.diff(loss, w)
print("dL/dw =", sp.expand(dloss))
for value in (1, 3, 4):
    print(f"w = {value}: slope = {dloss.subs(w, value)}")

# 6. One learning step: move against the slope
w_now, lr = 1.0, 0.05
w_next = w_now - lr * float(dloss.subs(w, w_now))
print("w after one step:", w_next)

# 7. Partial derivatives: f(x, y) = x^2 + 3y^2
h2 = x ** 2 + 3 * y ** 2
print("df/dx =", sp.diff(h2, x), "  df/dy =", sp.diff(h2, y))
print("at (1, 2):", sp.diff(h2, x).subs({x: 1, y: 2}), sp.diff(h2, y).subs({x: 1, y: 2}))

# 8. Rectangle area = width * height
area = x * y
print("d(area)/d(width) =", sp.diff(area, x), "  d(area)/d(height) =", sp.diff(area, y))

# 9. Sigmoid: its slope is biggest at 0
s = 1 / (1 + sp.exp(-x))
ds = sp.simplify(sp.diff(s, x))
print("sigmoid slope at 0:", ds.subs(x, 0), "  at 5:", round(float(ds.subs(x, 5)), 4))
