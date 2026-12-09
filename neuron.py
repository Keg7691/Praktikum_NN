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