## Based on tutorial: https://blog.stackademic.com/learn-to-build-a-neural-network-from-scratch-yes-really-cac4ca457efc 

## IMPORT LIBRARIES
from linecache import cache
import numpy as np


## SETUP

# data parameters
inputs = 2 # num input features
outputs = 1 # num output features

# network parameters
L = 5 # num layers
npl = 10 # nodes per layer
n = [inputs]
for i in range(L-2):
    n.append(npl)
n.append(outputs) 


# randomly initialise weights and biases
W = []
for i in range(L-1):
    W.append(np.random.randn(n[i+1], n[i]))

b = []
for i in range(L-1):
    b.append(np.random.randn(n[i+1], 1))



W1 = np.random.randn(n[1], n[0])
W2 = np.random.randn(n[2], n[1])
W3 = np.random.randn(n[3], n[2])
weights = [W1, W2, W3]
b1 = np.random.randn(n[1], 1)
b2 = np.random.randn(n[2], 1)
b3 = np.random.randn(n[3], 1)
biases = [b1, b2, b3]


# initialise training data
def prepare_data():
    X = np.array([
        [150, 70], # it's our boy Jimmy again! 150 pounds, 70 inches tall. 
        [254, 73],
        [312, 68],
        [120, 60],
        [154, 61],
        [212, 65],
        [216, 67],
        [145, 67],
        [184, 64],
        [130, 69]
    ])

    y = np.array([0, 1, 1, 0, 0, 1, 1, 0, 1, 0])
    m = 10 # num data points
    A0 = X.T # input layer
    Y = y.reshape(n[3], m) # reshape to match output layer


    """
    A0 is a m x n[0] matrix
    Y is a m x n[L] matrix
    """

    return A0, Y, m

# define activation function

def sigmoid(arr):
    return 1 / (1 + np.exp(-1 * arr))


# define feed forward proces
def feed_forward(A0):

    Z1 = W1 @ A0 + b1
    A1 = sigmoid(Z1)

    Z2 = W2 @ A1 + b2
    A2 = sigmoid(Z2)

    Z3 = W3 @ A2 + b3
    A3 = sigmoid(Z3)

    cache = {
      "A0": A0,
      "A1": A1,
      "A2": A2
    }

    return A3, cache

# define cost function (mean squared error)
# def compute_cost(y_hat, Y):
#     m = Y.shape[1]
#     cost = 1/m * np.sum(np.square(y_hat - Y))
#     return cost

# tutorial's cost function: cross-entropy loss
def cost(y_hat, y):
    """
    y_hat should be a n[L] x m matrix (predicts outputs)
    y should be a n[L] x m matrix (actual outputs)
    """

    # 1. compute losses
    losses = - ( ( y * np.log(y_hat) ) + ( (1 - y) * np.log(1 - y_hat) ) ) # cross-entropy loss
    m = y_hat.reshape(-1).shape[0] # gives number of cols of y_hat, which is the number of data points

    # 2. compute cost
    cost = 1/m * np.sum(losses, axis=1)

    return np.sum(cost) # sum again in case multiple nodes in output layer (n[L] > 1)


# define backpropagation
def backprop_toplayer(y_hat, Y, m, A2, W3):
    A3 = y_hat

    # 1. compute dC/dZ3
    dC_dZ3 = 1 / m * (A3 - Y)
    assert dC_dZ3.shape == (n[L], m)

    # 2. compute dC/dW3
    dZ3_dW3 = A2
    assert dZ3_dW3.shape == (n[L-1], m)

    dC_dW3 = dC_dZ3 @ dZ3_dW3.T
    assert dC_dW3.shape == (n[L], n[L-1])

    # 3. compute dC/db3
    dC_db3 = np.sum(dC_dZ3, axis=1, keepdims=True)
    assert dC_db3.shape == (n[L], 1)

    # 4. calculate propagator dC/dA2
    dZ3_dA2 = W3
    dC_dA2 = W3.T @ dC_dZ3
    assert dC_dA2.shape == (n[L-1], m)

    return dC_dW3, dC_db3, dC_dA2

# define backpropagation
def backprop(propagator, Anext, Alast, Wlast, layer, m):

    # 1. compute dC/dZ using propagator
    dA_dZ = Alast * (1 - Alast)
    dC_dZ = propagator * dA_dZ

    assert dC_dZ.shape == (n[layer], m)

    # 2. compute dC/dW
    dZ_dW = Anext
    assert dZ_dW.shape == (n[layer-1], m)

    dC_dW = dC_dZ @ dZ_dW.T
    assert dC_dW.shape == (n[layer], n[layer-1])

    # 3. compute dC/db
    dC_db = np.sum(dC_dZ, axis=1, keepdims=True)
    assert dC_db.shape == (n[layer], 1)

    # 4. calculate propagator dC/dA
    dZ_dA = Wlast
    dC_dA = dZ_dA.T @ dC_dZ
    assert dC_dA.shape == (n[layer], m)

    return dC_dW, dC_db, dC_dA

def backprop_bottomlayer(propagator, A1, A0, W1, m):

    # 1. compute dC/dZ using propagator
    dA_dZ = A1 * (1 - A1)
    dC_dZ = propagator * dA_dZ

    assert dC_dZ.shape == (n[1], m)

    # 2. compute dC/dW
    dZ_dW = A0
    assert dZ_dW.shape == (n[0], m)

    dC_dW = dC_dZ @ dZ_dW.T
    assert dC_dW.shape == (n[1], n[0])

    # 3. compute dC/db
    dC_db = np.sum(dC_dZ, axis=1, keepdims=True)
    assert dC_db.shape == (n[1], 1)

    return dC_dW, dC_db



## TRAINING

def train():
    global W1, W2, W3, b1, b2, b3
    epochs = 10000
    alpha = 0.1
    costs = []

    A0, Y, m = prepare_data()

    for e in range(epochs):

        # 1. feedforward

        y_hat, cache = feed_forward(A0)

        # 2. compute cost

        error = cost(y_hat, Y)
        costs.append(error)

        # 3. backpropagation

        dC_dW3, dC_db3, propagator = backprop_toplayer(y_hat, Y, m, cache["A2"], W3)
        dC_dW2, dC_db2, propagator = backprop(propagator, cache["A2"], cache["A1"], W2, 2, m)
        dC_dW1, dC_db1 = backprop_bottomlayer(propagator, cache["A1"], cache["A0"], W1, m)

        # 4. update weights and biases
        W3 -= alpha * dC_dW3
        W2 -= alpha * dC_dW2
        W1 -= alpha * dC_dW1

        b3 -= alpha * dC_db3
        b2 -= alpha * dC_db2
        b1 -= alpha * dC_db1

        if e % 20 == 0:
            print(f"Epoch {e}: Cost = {error}")

    return costs

costs=train()