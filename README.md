# mnist-golf

Un classifieur MNIST en 3 lignes de NumPy, sans entraînement au moment de l'exécution :

```python
from numpy import*
d=gradient
p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
```

`X` est une image 28×28, `p` le chiffre prédit.

**Précision : 95,11 %** sur les 10 000 images de test de MNIST.

## Utilisation

```bash
pip install numpy
python evaluate.py        # télécharge le jeu de test et mesure la précision
python evaluate.py 1000   # sur les 1000 premières images seulement
```

Pour dessiner un chiffre à la souris :

```bash
python server.py          # puis ouvrir http://localhost:8000
```

Depuis Python :

```python
from classify import predict
predict(image)  # image 28x28, n'importe quelle échelle (0-255 ou 0-1)
```

## Comment ça marche

1. **Caractéristiques.** `d(d(X))` applique deux fois `gradient` : on obtient un tenseur de dérivées secondes de forme `(3, 2, 28, 28)`. Multiplié par `X` (diffusion), puis passé dans `fft.irfftn`, il donne un tableau `(3, 2, 28, 54)`. `.T[:,:3].flat[:57]` en garde 57 coefficients.
2. **Poids.** La chaîne de 57 octets sert de graine : la matrice des poids 10×57 vaut `octet ** k` pour `k = 11…20`, calculée en `int64`. Le dépassement d'entier (arithmétique modulo 2⁶⁴) donne des poids d'allure pseudo-aléatoire, entièrement déterminés par les 57 octets.
3. **Décision.** Le produit `poids @ caractéristiques` donne 10 scores ; `argmin` choisit le chiffre.

La prédiction ne dépend pas de l'échelle de l'image : multiplier `X` par une constante positive multiplie tous les scores par la même valeur.

## Fichiers

- `mnist.py` : le code golfé, tel quel.
- `classify.py` : `predict(image)` exécute `mnist.py` sur une image.
- `evaluate.py` : télécharge le jeu de test MNIST et affiche la précision.
- `server.py` + `draw.html` : interface de dessin. Le dessin est recadré, ramené à 20×20 et centré sur son centre de masse dans une image 28×28, comme dans MNIST.
