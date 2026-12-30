"""AI012: a tiny autograd engine. Values flow forward, gradients flow back."""
import math


class Value:
    """A number that remembers how it was made, so it can find its own gradient."""

    def __init__(self, data, parents=(), op=""):
        self.data = data
        self.grad = 0.0
        self.parents = parents
        self.op = op
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.4g}, grad={self.grad:.4g})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # Addition passes the gradient through unchanged
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            # Each input gets the other input, times the gradient from above
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, n):
        out = Value(self.data ** n, (self,), f"**{n}")

        def _backward():
            # Power rule, times the gradient from above (the chain rule)
            self.grad += n * self.data ** (n - 1) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), "relu")

        def _backward():
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.data))
        out = Value(s, (self,), "sigmoid")

        def _backward():
            self.grad += s * (1 - s) * out.grad

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def backward(self):
        # 1. Put every value in order, so each one comes after its parents
        order, seen = [], set()

        def visit(v):
            if v not in seen:
                seen.add(v)
                for p in v.parents:
                    visit(p)
                order.append(v)

        visit(self)
        # 2. The output's gradient with respect to itself is 1
        self.grad = 1.0
        # 3. Walk backward, and let each value pass its gradient to its parents
        for v in reversed(order):
            v._backward()


# Example 1: c = a * b + a. "a" is used twice, so its gradients add up
a, b = Value(2.0), Value(3.0)
c = a * b + a
c.backward()
print("c =", c.data, " dc/da =", a.grad, " dc/db =", b.grad)

# Example 2: the chain rule from AI011, y = (3x + 1)^2 at x = 1
x = Value(1.0)
y = (3 * x + 1) ** 2
y.backward()
print("y =", y.data, " dy/dx =", x.grad)

# Example 3: the tiny neuron from AI011
w, bias = Value(1.0), Value(0.0)
p = w * 2 + bias
loss = (p - 6) ** 2
loss.backward()
print("loss =", loss.data, " dL/dw =", w.grad, " dL/db =", bias.grad)

# Example 4: the two-layer network from AI011
w1, w2 = Value(2.0), Value(3.0)
h = w1 * 1
p = w2 * h
loss = (p - 10) ** 2
loss.backward()
print("loss =", loss.data, " dL/dw1 =", w1.grad, " dL/dw2 =", w2.grad)

# Example 5: train a model to learn y = 2x + 1
xs, ys = [1, 2, 3, 4], [3, 5, 7, 9]
w, bias, lr = Value(0.0), Value(0.0), 0.02
for step in range(1, 501):
    loss = sum(((w * x_ + bias) - y_) ** 2 for x_, y_ in zip(xs, ys))
    w.grad, bias.grad = 0.0, 0.0  # reset, or the gradients keep adding up
    loss.backward()
    w.data -= lr * w.grad
    bias.data -= lr * bias.grad
    if step in (1, 10, 100, 500):
        print(f"step {step:3d}: loss = {loss.data:8.4f}  w = {w.data:.3f}  b = {bias.data:.3f}")

# Example 6: sigmoid and ReLU slopes
z = Value(0.0)
z.sigmoid().backward()
print("sigmoid slope at 0 =", z.grad)
r = Value(-3.0)
r.relu().backward()
print("ReLU slope at -3 =", r.grad)
