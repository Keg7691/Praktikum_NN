import numpy as np

def neuron(x, weights, bias):
    """
    Berechnet die gewichtete Summe eines Neurons.

    Parameters
    ----------
    x : numpy.ndarray
        Eingangsvektor.

    weights : numpy.ndarray
        Gewichtsvektor.

    bias : float
        Bias.

    Returns
    -------
    float
        Ausgabe des Neurons vor der Aktivierungsfunktion.
    """

    z = np.dot(x, weights) + bias

    return z


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(z):
    """
    Ableitung der Sigmoid-Funktion.
    """
    
    s = sigmoid(z)
    return s * (1 - s)


def layer(x, weights, biases):
    """
    Berechnet die Ausgaben eines Layers.

    x       : Eingangsvektor
    weights : Gewichtsmatrix
    biases  : Bias-Vektor
    """

    z = np.dot(x, weights.T) + biases

    return z


def network(x, weights, biases, return_intermediate=False):
    """
    Führt einen Forward Pass durch ein zweischichtiges Netzwerk aus.
    """

    # Hidden Layer
    z_hidden = layer(x, weights[0], biases[0])
    a_hidden = sigmoid(z_hidden)

    # Output Layer
    z_output = layer(a_hidden, weights[1], biases[1])
    a_output = sigmoid(z_output)

    if return_intermediate:
        return {
            "z_hidden": z_hidden,
            "a_hidden": a_hidden,
            "z_output": z_output,
            "a_output": a_output
        }

    return a_output


# Loss function: Binary Cross Entropy 

def binary_cross_entropy(y_true, y_pred):
    """
    Berechnet die Binary Cross Entropy.
    The lower the binary cross-entropy value, the better the models predictions align with the true labels.
    y_pred: predicted probability of the obversation
    y_true: is the actial binary label (0 or 1)
    """

    epsilon = 1e-7

    y_pred = np.clip(
        y_pred,
        epsilon,
        1 - epsilon
    )

    loss = -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )

    return loss