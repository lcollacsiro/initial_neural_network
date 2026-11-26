## Based on tutorial: https://blog.stackademic.com/learn-to-build-a-neural-network-from-scratch-yes-really-cac4ca457efc 

## IMPORT LIBRARIES
from linecache import cache
import numpy as np

## VARIABLE DEFINIIONS
"""
W: (num neuron) x (num neuron in previous layer) x (num layers) 
    weights of the network, a list of matrices where W[i] is the weight matrix for layer i
b: (num neuron) x (1) x (num layers) 
    biases of the network, a list of matrices where b[i] is the bias vector for layer i
A: (num neuron) x (num data points) x (num layers) 
    activations of the network, a list of matrices where A[i] is the activation matrix for layer i (i.e. neuron value after activation)
Z: (num neuron) x (num data points) x (num layers) 
    linear combinations of the network, a list of matrices where Z[i] is the linear combination matrix for layer i (i.e. neuron value before activation)
"""


## SETUP

# data parameters
inputs = 2 # num input features
outputs = 1 # num output features

# network parameters
L = 100 # num layers (excluding input layer)
npl = 10 # nodes per layer
n = [inputs]
for i in range(L-1):
    n.append(npl)
n.append(outputs) 


# randomly initialise weights and biases
W = [None] # W[0] is None because there is no weight matrix for the input layer
for i in range(L):
    W.append(np.random.randn(n[i+1], n[i]))

b = [None] # b[0] is None because there is no bias vector for the input layer
for i in range(L):
    b.append(np.random.randn(n[i+1], 1))


# W1 = np.random.randn(n[1], n[0])
# W2 = np.random.randn(n[2], n[1])
# W3 = np.random.randn(n[3], n[2])
# weights = [W1, W2, W3]
# b1 = np.random.randn(n[1], 1)
# b2 = np.random.randn(n[2], 1)
# b3 = np.random.randn(n[3], 1)
# biases = [b1, b2, b3]


# initialise training data
def prepare_data():
    X = np.array([
        [150, 70], 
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
    Y = y.reshape(n[L], m) # reshape to match output layer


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

    A = [A0]
    Z = [None] # Z[0] is None because there is no linear combination for the input layer
    for i in range(1, L+1):
        Z.append(W[i] @ A[i-1] + b[i])
        A.append(sigmoid(Z[i]))

    return A

# tutorial's cost function: cross-entropy loss
def cost(y_hat, y):
    """
    y_hat should be a n[L] x m matrix (predicts outputs)
    y should be a n[L] x m matrix (actual outputs)
    """

    # 1. compute losses
    y_hat = np.clip(y_hat, 1e-15, 1 - 1e-15) # clip to avoid log(0)
    losses = - ( ( y * np.log(y_hat) ) + ( (1 - y) * np.log(1 - y_hat) ) ) # cross-entropy loss
    m = y_hat.reshape(-1).shape[0] # gives number of cols of y_hat, which is the number of data points

    # 2. compute cost
    cost = 1/m * np.sum(losses, axis=1)

    return np.sum(cost) # sum again in case multiple nodes in output layer (n[L] > 1)


# define backpropagation
def backprop_toplayer(Atop, Y, m, Anext, Wtop):

    # 1. compute dC/dZ
    dC_dZ = 1 / m * (Atop - Y)
    assert dC_dZ.shape == (n[L], m)

    # 2. compute dC/dW
    dZ_dW = Anext
    assert dZ_dW.shape == (n[L-1], m)

    dC_dW = dC_dZ @ dZ_dW.T
    assert dC_dW.shape == (n[L], n[L-1])

    # 3. compute dC/db
    dC_db = np.sum(dC_dZ, axis=1, keepdims=True)
    assert dC_db.shape == (n[L], 1)

    # 4. calculate propagator dC/dA
    dZ_dA = Wtop
    dC_dA = Wtop.T @ dC_dZ
    assert dC_dA.shape == (n[L-1], m)

    return dC_dW, dC_db, dC_dA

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

def backprop_bottomlayer(propagator, A1, A0, m):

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
    global W, b
    epochs = 1000
    alpha = 0.1
    costs = []

    A0, Y, m = prepare_data()

    for e in range(epochs):

        # 1. feedforward

        A = feed_forward(A0)

        # 2. compute cost

        error = cost(A[-1], Y)
        costs.append(error)

        # 3. backpropagation

        dC_dWL, dC_dbL, propagator = backprop_toplayer(A[-1], Y, m, A[-2], W[-1])
        dC_dW = [dC_dWL]
        dC_db = [dC_dbL]
        for i in range(L-1, 1, -1):
            dC_dWi, dC_dbi, propagator = backprop(propagator, A[i], A[i-1], W[i], i, m)
            dC_dW.insert(0, dC_dWi)
            dC_db.insert(0, dC_dbi)
        dC_dW0, dC_db0 = backprop_bottomlayer(propagator, A[1], A[0], m)
        dC_dW.insert(0, dC_dW0)
        dC_db.insert(0, dC_db0)
        dC_dW.insert(0, None) # dC/dW[0] is None because there is no weight matrix for the input layer
        dC_db.insert(0, None) # dC/db[0] is None because there is no bias vector for the input layer

        # 4. update weights and biases
        for i in range(L, 0, -1):
            W[i] -= alpha * dC_dW[i]
            b[i] -= alpha * dC_db[i]

        if e % 20 == 0:
            print(f"Epoch {e}: Cost = {error}")

    return costs

costs=train()