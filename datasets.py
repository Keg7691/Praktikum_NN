import numpy as np

def create_circle_dataset(
    n_samples=500,
    noise=0.05,
    seed=None
):
    """
    Erzeugt einen binären Klassifikationsdatensatz
    mit zwei konzentrischen Kreisen.

    Parameters
    ----------
    n_samples : int
        Anzahl der erzeugten Datenpunkte.

    noise : float
        Stärke des Gaußschen Rauschens.

    seed : int or None
        Zufalls-Seed für reproduzierbare Ergebnisse.

    Returns
    -------
    X : numpy.ndarray
        Eingabedaten mit Shape (n_samples, 2).

    y : numpy.ndarray
        Klassenlabels mit Shape (n_samples,).
    """

    #  pseudo-random number generators
    rng = np.random.default_rng(seed)

    # Anzahl der Punkte pro Klasse
    n_inner = n_samples // 2
    n_outer = n_samples - n_inner

    # Zufällige Winkel
    theta_inner = rng.uniform(0, 2 * np.pi, n_inner)
    theta_outer = rng.uniform(0, 2 * np.pi, n_outer)

    # Radien der beiden Kreise
    radius_inner = 1.0
    radius_outer = 2.0

    # Innerer Kreis
    x_inner = np.column_stack([
        radius_inner * np.cos(theta_inner),
        radius_inner * np.sin(theta_inner)
    ])

    # Äußerer Kreis
    x_outer = np.column_stack([
        radius_outer * np.cos(theta_outer),
        radius_outer * np.sin(theta_outer)
    ])

    # Daten zusammenführen
    X = np.vstack([x_inner, x_outer])

    # Klassenlabels
    y = np.concatenate([
        np.zeros(n_inner, dtype=int),
        np.ones(n_outer, dtype=int)
    ])

    # Gaußsches Rauschen hinzufügen
    if noise > 0:
        X += rng.normal(
            loc=0.0,
            scale=noise,
            size=X.shape
        )

    # Daten zufällig mischen
    indices = rng.permutation(n_samples)

    X = X[indices]
    y = y[indices]

    return X, y


def create_gaussian_dataset(
    n_samples=500,
    noise=0.05,
    seed=None
):
    """
    Erzeugt einen binären Klassifikationsdatensatz
    mit zwei Gauß-Verteilungen.

    Parameters
    ----------
    n_samples : int
        Anzahl der erzeugten Datenpunkte.

    noise : float
        Stärke des Gaußschen Rauschens.

    seed : int or None
        Zufalls-Seed für reproduzierbare Ergebnisse.

    Returns
    -------
    X : numpy.ndarray
        Eingabedaten mit Shape (n_samples, 2).

    y : numpy.ndarray
        Klassenlabels mit Shape (n_samples,).
    """

    rng = np.random.default_rng(seed)

    n_class0 = n_samples // 2
    n_class1 = n_samples - n_class0

    # Zwei Gauß-Verteilungen mit unterschiedlichen Zentren
    X_class0 = rng.normal(
        loc=[-1.5, -1.5],
        scale=0.5,
        size=(n_class0, 2)
    )

    X_class1 = rng.normal(
        loc=[1.5, 1.5],
        scale=0.5,
        size=(n_class1, 2)
    )

    # Daten zusammenführen
    X = np.vstack([X_class0, X_class1])

    # Klassenlabels
    y = np.concatenate([
        np.zeros(n_class0, dtype=int),
        np.ones(n_class1, dtype=int)
    ])

    # Gaußsches Rauschen hinzufügen
    if noise > 0:
        X += rng.normal(
            loc=0.0,
            scale=noise,
            size=X.shape
        )

    # Daten zufällig mischen
    indices = rng.permutation(n_samples)
    X = X[indices]
    y = y[indices]

    return X, y


def create_xor_dataset(
    n_samples=500,
    noise=0.05,
    seed=None
):
    """
    Erzeugt einen binären Klassifikationsdatensatz
    mit vier Punktwolken im XOR-Muster.

    Parameters
    ----------
    n_samples : int
        Anzahl der erzeugten Datenpunkte.

    noise : float
        Stärke des Gaußschen Rauschens.

    seed : int or None
        Zufalls-Seed für reproduzierbare Ergebnisse.

    Returns
    -------
    X : numpy.ndarray
        Eingabedaten mit Shape (n_samples, 2).

    y : numpy.ndarray
        Klassenlabels mit Shape (n_samples,).
    """

    rng = np.random.default_rng(seed)

    # Vier Quadranten mit alternierenden Klassen
    n_quarter = n_samples // 4

    # Quadrant 1: oben-rechts (Klasse 0)
    X1 = rng.normal(loc=[1.0, 1.0], scale=0.3, size=(n_quarter, 2))
    y1 = np.zeros(n_quarter, dtype=int)

    # Quadrant 2: oben-links (Klasse 1)
    X2 = rng.normal(loc=[-1.0, 1.0], scale=0.3, size=(n_quarter, 2))
    y2 = np.ones(n_quarter, dtype=int)

    # Quadrant 3: unten-links (Klasse 0)
    X3 = rng.normal(loc=[-1.0, -1.0], scale=0.3, size=(n_quarter, 2))
    y3 = np.zeros(n_quarter, dtype=int)

    # Quadrant 4: unten-rechts (Klasse 1)
    remaining = n_samples - 3 * n_quarter
    X4 = rng.normal(loc=[1.0, -1.0], scale=0.3, size=(remaining, 2))
    y4 = np.ones(remaining, dtype=int)

    # Daten zusammenführen
    X = np.vstack([X1, X2, X3, X4])
    y = np.concatenate([y1, y2, y3, y4])

    # Gaußsches Rauschen hinzufügen
    if noise > 0:
        X += rng.normal(
            loc=0.0,
            scale=noise,
            size=X.shape
        )

    # Daten zufällig mischen
    indices = rng.permutation(n_samples)
    X = X[indices]
    y = y[indices]

    return X, y


def create_spiral_dataset(
    n_samples=500,
    noise=0.05,
    seed=None
):
    """
    Erzeugt einen binären Klassifikationsdatensatz
    mit zwei ineinander verschlungenen Spiralen.

    Parameters
    ----------
    n_samples : int
        Anzahl der erzeugten Datenpunkte.

    noise : float
        Stärke des Gaußschen Rauschens.

    seed : int or None
        Zufalls-Seed für reproduzierbare Ergebnisse.

    Returns
    -------
    X : numpy.ndarray
        Eingabedaten mit Shape (n_samples, 2).

    y : numpy.ndarray
        Klassenlabels mit Shape (n_samples,).
    """

    rng = np.random.default_rng(seed)

    n_per_class = n_samples // 2

    # Parameter für Spiralen
    t = np.linspace(0, 4 * np.pi, n_per_class)

    # Erste Spirale (Klasse 0)
    r1 = t / (4 * np.pi)
    x1 = r1 * np.cos(t)
    y1 = r1 * np.sin(t)
    X_class0 = np.column_stack([x1, y1])

    # Zweite Spirale (Klasse 1) - um π verschoben
    r2 = t / (4 * np.pi)
    x2 = r2 * np.cos(t + np.pi)
    y2 = r2 * np.sin(t + np.pi)
    X_class1 = np.column_stack([x2, y2])

    # Daten zusammenführen
    X = np.vstack([X_class0, X_class1])

    # Klassenlabels
    y = np.concatenate([
        np.zeros(n_per_class, dtype=int),
        np.ones(n_samples - n_per_class, dtype=int)
    ])

    # Gaußsches Rauschen hinzufügen
    if noise > 0:
        X += rng.normal(
            loc=0.0,
            scale=noise,
            size=X.shape
        )

    # Daten zufällig mischen
    indices = rng.permutation(n_samples)
    X = X[indices]
    y = y[indices]

    return X, y


def create_dataset(
    name,
    n_samples=500,
    noise=0.05,
    seed=None
):
    """
    Erzeugt einen Datensatz anhand seines Namens.

    Parameters
    ----------
    name : str
        Name des Datensatzes: "circle", "gaussian", "xor", oder "spiral".

    n_samples : int
        Anzahl der Datenpunkte.

    noise : float
        Stärke des Rauschens.

    seed : int or None
        Zufalls-Seed.

    Returns
    -------
    X : numpy.ndarray
        Eingabedaten mit Shape (n_samples, 2).

    y : numpy.ndarray
        Klassenlabels mit Shape (n_samples,).

    Raises
    ------
    ValueError
        Wenn der Datensatzname nicht erkannt wird.
    """

    if name == "circle":
        return create_circle_dataset(
            n_samples=n_samples,
            noise=noise,
            seed=seed
        )
    elif name == "gaussian":
        return create_gaussian_dataset(
            n_samples=n_samples,
            noise=noise,
            seed=seed
        )
    elif name == "xor":
        return create_xor_dataset(
            n_samples=n_samples,
            noise=noise,
            seed=seed
        )
    elif name == "spiral":
        return create_spiral_dataset(
            n_samples=n_samples,
            noise=noise,
            seed=seed
        )

    raise ValueError(
        f"Unbekannter Datensatz: {name}. "
        f"Verfügbare Datensätze: 'circle', 'gaussian', 'xor', 'spiral'."
    )