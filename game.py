import math

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

VARIABLES = ["weight", "horsepower", "cylinders"]
TARGET = "conso_l100km"


def train_ai(path="cars.csv"):
    """Lit le fichier, entraîne l'IA et retourne (modele, test)."""
    cars = pd.read_csv(path)

    X = cars[VARIABLES]
    y = cars[TARGET]

    # 80 % pour apprendre, 20 % pour tester (mêmes voitures que mercredi)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    modele = LinearRegression()
    modele.fit(X_train, y_train)

    # On récupère les voitures de test avec toutes leurs colonnes (dont le nom)
    test = cars.loc[X_test.index]
    return modele, test


def read_propositions(text):
    """Transforme la saisie en float, ou None si elle n'est pas valide."""
    # On accepte la virgule française : "8,5" -> "8.5"
    text = text.strip().replace(",", ".")
    try:
        value = float(text)
    except ValueError:
        return None  # ce n'est pas un nombre

    # Le nombre doit être strictement positif (et pas nan / inf)
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def compare(proposition_player, proposition_ai, real_value):
    """Retourne 'player', 'ai' ou 'draw' selon qui est le plus proche."""
    error_player = abs(proposition_player - real_value)
    error_ai = abs(proposition_ai - real_value)

    if error_player < error_ai:
        return "player"
    if error_ai < error_player:
        return "ai"
    return "draw"


def play_game(modele, test, nb_rounds=5):
    """Joue une partie complète (seule fonction qui affiche et demande)."""
    # On tire des voitures de test au hasard (jamais vues par l'IA)
    cars = test.sample(nb_rounds)

    score_player = 0
    score_ai = 0
    errors_player = []
    errors_ai = []

    for round_number, (_, car) in enumerate(cars.iterrows(), start=1):
        # Affichage de la voiture
        print(f"\nManche {round_number} : {car['name']} ({int(car['year'])}) - "
              f"{car['weight']:.0f} kg, {car['horsepower']:.0f} ch, "
              f"{car['cylinders']:.0f} cm3")

        # On redemande tant que la saisie n'est pas valide
        proposition_player = None
        while proposition_player is None:
            text = input("Votre estimation (L/100 km) : ")
            proposition_player = read_propositions(text)
            if proposition_player is None:
                print("  Saisie invalide : entrez un nombre positif (ex : 9,5).")

        # Prédiction de l'IA (les 3 variables, dans l'ordre de VARIABLES)
        proposition_ai = modele.predict(pd.DataFrame([car[VARIABLES]]))[0]
        real_value = car[TARGET]

        # Qui gagne la manche ?
        winner = compare(proposition_player, proposition_ai, real_value)
        if winner == "player":
            score_player += 1
        elif winner == "ai":
            score_ai += 1

        # On garde les écarts pour les moyennes de fin de partie
        errors_player.append(abs(proposition_player - real_value))
        errors_ai.append(abs(proposition_ai - real_value))

        print(f"  Vraie conso : {real_value:.1f} | Vous : {proposition_player:.1f} "
              f"| IA : {proposition_ai:.1f} -> gagnant : {winner}")
        print(f"  Score : vous {score_player} - {score_ai} IA")

    # Bilan : moyenne = somme / nombre d'éléments
    print("\nPartie terminée !")
    print(f"Votre erreur moyenne : {sum(errors_player) / len(errors_player):.2f} L/100 km")
    print(f"Erreur moyenne de l'IA : {sum(errors_ai) / len(errors_ai):.2f} L/100 km")


if __name__ == "__main__":
    modele, test = train_ai()
    play_game(modele, test)