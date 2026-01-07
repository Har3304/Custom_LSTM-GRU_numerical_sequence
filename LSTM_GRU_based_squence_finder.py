import math
import random

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def dsigmoid(y):
    return y * (1 - y)

def tanh(x):
    return math.tanh(x)

def dtanh(y):
    return 1 - y * y
  
class CustomGRU:
    def __init__(self, lr=0.01):
        self.lr = lr
        self.clip = 1.0        
        self.Wz = random.uniform(-0.1, 0.1)
        self.Uz = random.uniform(-0.1, 0.1)
        self.bz = 0.0
        self.Wr = random.uniform(-0.1, 0.1)
        self.Ur = random.uniform(-0.1, 0.1)
        self.br = 0.0
        self.Wh = random.uniform(-0.1, 0.1)
        self.Uh = random.uniform(-0.1, 0.1)
        self.bh = 0.0        
        self.Wy = random.uniform(-0.1, 0.1)
        self.by = 0.0

    def forward(self, seq):
        h = 0.0
        self.cache = []
        for i in range(len(seq) - 1):
            x = seq[i+1] - seq[i]  
            z = sigmoid(self.Wz * x + self.Uz * h + self.bz)
            r = sigmoid(self.Wr * x + self.Ur * h + self.br)
            h_tilde = tanh(self.Wh * x + self.Uh * (r * h) + self.bh)
            h_new = (1 - z) * h + z * h_tilde
            y = self.Wy * h_new + self.by
            self.cache.append((x, h, z, r, h_tilde, h_new, y))
            h = h_new
        return y

    def backward(self, target):
        dWz=dUz=dbz=dWr=dUr=dbr=dWh=dUh=dbh=dWy=dby=0.0
        dh_next = 0.0

        for x, h_prev, z, r, h_tilde, h, y in reversed(self.cache):
            dy = y - target
            dWy += dy * h
            dby += dy
            dh = dy * self.Wy + dh_next

            dz = dh * (h_tilde - h_prev)
            dh_tilde = dh * z
            dh_prev = dh * (1 - z)

            dz_raw = dz * dsigmoid(z)
            dWz += dz_raw * x
            dUz += dz_raw * h_prev
            dbz += dz_raw

            dh_tilde_raw = dh_tilde * dtanh(h_tilde)
            dWh += dh_tilde_raw * x
            dUh += dh_tilde_raw * (r * h_prev)
            dbh += dh_tilde_raw
            dr = dh_tilde_raw * self.Uh * h_prev
            dr_raw = dr * dsigmoid(r)
            dWr += dr_raw * x
            dUr += dr_raw * h_prev
            dbr += dr_raw
            dh_next = dh_prev + dh_tilde_raw * self.Uh * r        
        for v in [dWz,dUz,dbz,dWr,dUr,dbr,dWh,dUh,dbh,dWy,dby]:
            v = max(-self.clip, min(self.clip, v))
        self.Wz -= self.lr * dWz
        self.Uz -= self.lr * dUz
        self.bz -= self.lr * dbz

        self.Wr -= self.lr * dWr
        self.Ur -= self.lr * dUr
        self.br -= self.lr * dbr

        self.Wh -= self.lr * dWh
        self.Uh -= self.lr * dUh
        self.bh -= self.lr * dbh

        self.Wy -= self.lr * dWy
        self.by -= self.lr * dby

    def train(self, data, epochs=1000):
        for ep in range(epochs):
            loss = 0.0
            for seq, target in data:
                pred = self.forward(seq)
                loss += (pred - target) ** 2
                self.backward(target)

            if ep % 100 == 0:
                print(f"Epoch {ep}, Loss: {loss:.4f}")

    def predict(self, seed, steps=3):
        seq = seed[:]
        preds = []

        for _ in range(steps):
            delta = self.forward(seq)
            next_val = seq[-1] + delta
            preds.append(next_val)
            seq.append(next_val)
            seq.pop(0)

        return preds

data = []

for d in [1, 2, 3]:
    seq = [2 + i*d for i in range(5)]
    data.append((seq, d))

gru = CustomGRU(lr=0.01)
gru.train(data, epochs=800)

print(gru.predict([2, 4, 6, 8], steps=3))
