import math

# Building micrograd
class Value:
    def __init__(self, data, _children=(), _op="", label="") -> None:
        self.data = data
        self._prev: tuple = set(_children) # Empty set values
        self._op = _op
        self._backward = lambda: None
        self.label = label
        self.grad: float = 0.0
        
    def __repr__(self) -> str:
        return f"Value(data={self.data})"
        
    def __add__(self, other) -> "Value":
        # If other equals to int,float, or non object value then wrap it into Value object
        other = other if isinstance(other, Value) else Value(other)
        output = Value(self.data + other.data, (self, other), "+")
        # Implement backward pass method to perform backpropagation
        def _backward():
            self.grad += 1.0 * output.grad
            other.grad += 1.0 * output.grad
        output._backward = _backward
        return output
        
    def __mul__(self, other) -> "Value":
        # If other equals to int,float, or non object value then wrap it into Value object
        other = other if isinstance(other, Value) else Value(other)
        output = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * output.grad
            other.grad += self.data * output.grad
        output._backward = _backward
        return output

    def __neg__(self) -> "Value": # -self
        return self * -1
        
    def __sub__(self, other): # self - other
        return self + (-other)

    def __rsub__(self, other): # other - self
        return other + (-self)
    
    def __rmul__(self, other):
        return self * other

    def __radd__(self, other):
        return self + other

    def __truediv__(self, other):
        return self * other**-1

    def __pow__(self, other):
        assert isinstance(other, (int, float))
        output = Value(self.data**other, (self, ), f"**{other}")

        def _backward():
            self.grad += other * (self.data**(other - 1)) * output.grad
        output._backward = _backward
        return output

    def backward(self) -> None:
        topo = []
        visited = set()
        def build_topo(v) -> None:
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        # Go one variable at a time and apply the chain rule to get its gradient
        self.grad = 1
        for v in reversed(topo):
            v._backward()
        
    def tanh(self): # Activation function of tanh
        x = self.data
        t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1)
        output = Value(t, (self, ), "tanh")
        
        def _backward():
            self.grad += (1 - t**2) * output.grad
        output._backward = _backward
        return output

    def exp(self):
        x = self.data
        output = Value(math.exp(x), (self, ), "exp")

        def _backward():
            self.grad += output.data * output.grad
        output._backward = _backward
        return output