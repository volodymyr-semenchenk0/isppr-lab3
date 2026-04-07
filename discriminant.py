import numpy as np

np.set_printoptions(precision=6, suppress=True)


def calc_means(X, Y):
    """Крок 1: Середні вектори класів."""
    return X.mean(axis=0), Y.mean(axis=0)


def calc_cov_matrices(X, Y, X_mean, Y_mean):
    """Крок 2: Коваріаційні матриці Sx та Sy."""
    n1, n2 = X.shape[0], Y.shape[0]
    dX = X - X_mean
    dY = Y - Y_mean
    Sx = (dX.T @ dX) / n1
    Sy = (dY.T @ dY) / n2
    return Sx, Sy


def calc_pooled_cov(Sx, Sy, n1, n2):
    """Крок 3: Об'єднана коваріаційна матриця S."""
    return (n1 * Sx + n2 * Sy) / (n1 + n2 - 2)


def calc_discrim_coeffs(S, X_mean, Y_mean):
    """Кроки 4-5: Обернена матриця S⁻¹ та вектор коефіцієнтів A."""
    S_inv = np.linalg.inv(S)
    A = S_inv @ (X_mean - Y_mean)
    return S_inv, A


def calc_discrim_values(X, Y, A):
    """Кроки 6-8: Оцінки дискримінантних функцій та константа C."""
    Ux = X @ A
    Uy = Y @ A
    Ux_mean = Ux.mean()
    Uy_mean = Uy.mean()
    C = (Ux_mean + Uy_mean) / 2
    return Ux, Uy, Ux_mean, Uy_mean, C


def classify(Z, A, C, Ux_mean, Uy_mean):
    """Класифікація нового спостереження Z."""
    Uz = float(Z @ A)
    if Ux_mean >= Uy_mean:
        cls = "X" if Uz >= C else "Y"
    else:
        cls = "X" if Uz <= C else "Y"
    return cls, Uz


def run_analysis(X_raw, Y_raw, Z_list):
    """
    Головна функція дискримінантного аналізу.
    Приймає списки (або np.array), повертає словник результатів.
    Використовується як app.py, так і цим модулем напряму.
    """
    X = np.array(X_raw, dtype=float)
    Y = np.array(Y_raw, dtype=float)
    n1, p = X.shape
    n2 = Y.shape[0]

    X_mean, Y_mean = calc_means(X, Y)
    Sx, Sy = calc_cov_matrices(X, Y, X_mean, Y_mean)
    S = calc_pooled_cov(Sx, Sy, n1, n2)
    S_inv, A = calc_discrim_coeffs(S, X_mean, Y_mean)
    Ux, Uy, Ux_mean, Uy_mean, C = calc_discrim_values(X, Y, A)

    classifications = []
    for i, Z_raw in enumerate(Z_list):
        Z = np.array(Z_raw, dtype=float)
        cls, Uz = classify(Z, A, C, Ux_mean, Uy_mean)
        classifications.append({
            "name": f"Z{i+1}",
            "Z": Z.tolist(),
            "Uz": round(Uz, 6),
            "class": cls,
        })

    return {
        "X_mean": X_mean, "Y_mean": Y_mean,
        "Sx": Sx, "Sy": Sy,
        "n1_Sx": n1 * Sx, "n2_Sy": n2 * Sy,
        "S": S, "S_inv": S_inv,
        "diff": X_mean - Y_mean,
        "A": A,
        "Ux": Ux, "Uy": Uy,
        "Ux_mean": Ux_mean, "Uy_mean": Uy_mean,
        "C": C,
        "n1": n1, "n2": n2, "p": p,
        "classifications": classifications,
    }



def print_analysis(X_raw, Y_raw, Z_list, label=""):
    r = run_analysis(X_raw, Y_raw, Z_list)
    sep = "=" * 60
    print(f"\n{sep}\n  {label}\n{sep}")

    print(f"\nКрок 1. Середні значення:")
    print(f"  X_mean = {r['X_mean']}")
    print(f"  Y_mean = {r['Y_mean']}")

    print(f"\nКрок 2. Коваріаційні матриці:")
    print("  Sx =")
    for row in r['Sx']: print(f"    {row}")
    print("  Sy =")
    for row in r['Sy']: print(f"    {row}")

    print(f"\nКрок 3. Об'єднана коваріаційна матриця S:")
    print("  n1*Sx =")
    for row in r['n1_Sx']: print(f"    {row}")
    print("  n2*Sy =")
    for row in r['n2_Sy']: print(f"    {row}")
    print(f"  S = 1/{r['n1']+r['n2']-2} * (n1*Sx + n2*Sy) =")
    for row in r['S']: print(f"    {row}")

    print(f"\nКрок 4. S^(-1) =")
    for row in r['S_inv']: print(f"    {row}")

    print(f"\nКрок 5. A = S^(-1) * (X_mean - Y_mean):")
    print(f"  X_mean - Y_mean = {r['diff']}")
    print(f"  A = {r['A']}")

    print(f"\nКрок 6. Оцінки дискримінантних функцій:")
    print(f"  Ux = {r['Ux']}")
    print(f"  Uy = {r['Uy']}")

    print(f"\nКрок 7. Середні оцінки:")
    print(f"  Ux_mean = {r['Ux_mean']:.6f}")
    print(f"  Uy_mean = {r['Uy_mean']:.6f}")

    print(f"\nКрок 8. Дискримінантна константа:")
    print(f"  C = ({r['Ux_mean']:.6f} + {r['Uy_mean']:.6f}) / 2 = {r['C']:.6f}")

    print(f"\nКласифікація нових спостережень:")
    for c in r['classifications']:
        Uz = c['Uz']
        C = r['C']
        if r['Ux_mean'] >= r['Uy_mean']:
            cmp = ">=" if Uz >= C else "<"
        else:
            cmp = "<=" if Uz <= C else ">"
        print(f"  {c['name']} = {c['Z']}")
        print(f"  U{c['name']} = {Uz:.6f}  {cmp}  C={C:.4f}  => клас {c['class']}")
    return r


EXAMPLE_DATA = {
    "X": [[22.4,17.1,22],[224.2,17.1,23],[151.8,14.9,21.5],
          [147.3,13.6,28.7],[152.3,10.5,10.2]],
    "Y": [[46.8,4.4,11.1],[29,5.5,6.1],[52.1,4.2,11.8],
          [37.1,5.5,11.9],[64,4.2,12.9]],
    "Z": [[75,9.6,18.5],[95,12.5,16.1]],
}

VARIANT3_DATA = {
    "X": [[8.1,13.4,2.25,8.5],[6.9,14.1,3.55,7.2],[6.2,10.7,1.75,7.8],
          [8.3,12.8,2.22,10.5],[9.4,11.3,1.45,13.1],
          [9.2,14.1,1.85,9.4],[8.5,11.5,2.15,11.3]],
    "Y": [[4.7,13.8,1.2,10.72],[6.1,14.0,1.7,10.54],[4.3,11.8,1.4,12.83],
          [5.8,12.0,1.9,13.55],[6.3,14.3,1.2,14.67],
          [5.0,15.0,1.4,15.64],[5.5,12.9,1.8,14.78]],
    "Z": [[7.5,10.23,2.31,10.45],[6.5,12.02,1.36,14.41]],
}


if __name__ == "__main__":
    print_analysis(EXAMPLE_DATA["X"], EXAMPLE_DATA["Y"], EXAMPLE_DATA["Z"],
                   "ПРИКЛАД З МЕТОДИЧКИ")
    print_analysis(VARIANT3_DATA["X"], VARIANT3_DATA["Y"], VARIANT3_DATA["Z"],
                   "ВАРІАНТ №3")
