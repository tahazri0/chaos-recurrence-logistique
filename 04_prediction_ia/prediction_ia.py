"""
Projet « Chaos et modélisation » — Prévoir la suite logistique avec une IA (MLP)
On compte les valeurs prédites correctement et on compare à l'estimation de Lyapunov.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor

valeurs_r = [3.9, 4.0]
n_entrainement = 2000   # premières valeurs 
n_transitoire = 100
n_pred = 30             # nombre d'itérations prédites
nb_departs = 200        # points de départ testés pour chaque r
seuil = 1e-2
graine = 0


def trajectoire(r, x0, n):
    x = x0
    for k in range(n_transitoire):
        x = r * x * (1 - x)
    traj = np.zeros(n)
    for k in range(n):
        traj[k] = x
        x = r * x * (1 - x)
    return traj


def predire(modele, x):
    """Une itération calculée par le modèle (x est ramené dans [-1, 1], adapté à tanh)."""
    return (modele.predict(2 * x.reshape(-1, 1) - 1) + 1) / 2


resultats = {}
for r in valeurs_r:
    # Apprentissage sur une trajectoire partant de x0 = 0.3 
    donnees = trajectoire(r, 0.3, n_entrainement + 1)
    modele = MLPRegressor(hidden_layer_sizes=(20, 20), activation="tanh", solver="lbfgs",
                          max_iter=500, tol=1e-12, random_state=graine)
    modele.fit(2 * donnees[:-1].reshape(-1, 1) - 1, 2 * donnees[1:] - 1)

    # Test sur une autre trajectoire (x0 = 0.7) :
    test = trajectoire(r, 0.7, 10 * nb_departs)
    delta = np.median(np.abs(predire(modele, test) - r * test * (1 - test)))

    orbite = trajectoire(r, 0.2, 100000)
    lam = np.mean(np.log(np.abs(r * (1 - 2 * orbite))))
    # Prédiction libre : 
    vrais = np.zeros((n_pred + 1, nb_departs))
    ia = np.zeros((n_pred + 1, nb_departs))
    vrais[0] = test[::10]
    ia[0] = test[::10]
    for n in range(n_pred):
        vrais[n + 1] = r * vrais[n] * (1 - vrais[n])
        ia[n + 1] = predire(modele, ia[n])
    erreurs = np.abs(ia - vrais)
    # Valeurs correctes 
    depasse = erreurs[1:] > seuil
    nb_correctes = np.where(depasse.any(axis=0), depasse.argmax(axis=0), n_pred)
    # Estimation indicative : n tel que delta * exp(lambda * (n - 1)) = seuil
    estimation = 1 + np.log(seuil / delta) / lam

    print(f"r = {r} : lambda = {lam:.4f}, erreur à un pas (médiane) delta = {delta:.1e}")
    print(f"   valeurs correctes : médiane {np.median(nb_correctes):.0f}, de {nb_correctes.min()} à "
          f"{nb_correctes.max()} ; estimation 1 + ln(seuil/delta)/lambda = {estimation:.1f}")
    resultats[r] = (vrais, ia, erreurs, nb_correctes, delta, lam)

# Graphique 1 : trajectoire réelle et prédictions de l'IA pour un même point de départ
n = np.arange(n_pred + 1)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for i in range(2):
    vrais, ia, erreurs, nb_correctes, delta, lam = resultats[valeurs_r[i]]
    axes[i].plot(n, vrais[:, 0], "o-", color="black", markersize=3, label="trajectoire réelle")
    axes[i].plot(n, ia[:, 0], "s--", color="tab:red", markersize=3, label="prédiction de l'IA")
    if nb_correctes[0] < n_pred:
        axes[i].axvline(nb_correctes[0] + 0.5, color="grey", linestyle=":", label="erreur > seuil")
    axes[i].set_ylim(-0.05, 1.3)
    axes[i].set_title(f"r = {valeurs_r[i]} : {nb_correctes[0]} valeurs correctes")
    axes[i].set_xlabel("itération n")
    axes[i].set_ylabel("$x_n$")
    axes[i].legend(loc="upper center", ncol=3, fontsize=9)
plt.tight_layout()
plt.savefig("fig3_trajectoires_ia.png", dpi=150)

# Graphique 2 : erreur médiane sur les départs, comparée à l'estimation de Lyapunov
plt.figure(figsize=(9, 5.5))
couleurs = ["tab:blue", "tab:orange"]
for i in range(2):
    vrais, ia, erreurs, nb_correctes, delta, lam = resultats[valeurs_r[i]]
    plt.semilogy(n[1:], np.median(erreurs[1:], axis=1), color=couleurs[i], linewidth=2,
                 label=f"r = {valeurs_r[i]} : erreur médiane de l'IA")
    plt.fill_between(n[1:], np.percentile(erreurs[1:], 10, axis=1),
                     np.percentile(erreurs[1:], 90, axis=1), color=couleurs[i], alpha=0.2)
    plt.semilogy(n[1:], delta * np.exp(lam * (n[1:] - 1)), "--", color=couleurs[i],
                 label=rf"r = {valeurs_r[i]} : estimation $\delta\, e^{{\lambda (n-1)}}$")
plt.axhline(seuil, color="red", linewidth=1, label="seuil $10^{-2}$")
plt.ylim(1e-4, 3)
plt.xlabel("itération n")
plt.ylabel(r"erreur absolue $|x_n^{IA} - x_n|$")
plt.title(f"Croissance de l'erreur de prédiction ({nb_departs} départs, bande 10 % - 90 %)")
plt.legend(fontsize=9, loc="lower right")
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("fig3_erreur_ia.png", dpi=150)
plt.show()