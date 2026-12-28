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
pip install numpy torch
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

## Comparaison avec un CNN

`cnn.py` entraîne un petit CNN (2 convolutions + 2 couches denses, 3 époques, ~15 s sur un Mac M-series) et sauve ses poids dans `cnn.pt`. `compare.py` évalue les deux modèles sur les 10 000 images de test :

|                  | mnist.py            | CNN              |
|------------------|---------------------|------------------|
| précision (test) | 95,11 %             | 98,61 %          |
| paramètres       | 57 octets           | 105 866          |
| taille           | 155 o de code       | 417 Ko de poids  |
| temps / image    | 0,18 ms             | 0,10 ms          |

Les deux ont juste sur 94,58 % des images, le CNN seul sur 4,03 %, `mnist.py` seul sur 0,53 %.

```bash
pip install torch
python cnn.py             # ré-entraîne le CNN (optionnel, cnn.pt est fourni)
python compare.py
```

L'interface de dessin (`python server.py`) affiche les deux prédictions côte à côte, et en dessous la comparaison : ce tableau, la part des images où chaque modèle a raison, et le taux d'erreur par chiffre. Au démarrage, le serveur évalue les deux modèles sur le jeu de test (quelques secondes).

## Comment ça marche

1. **Caractéristiques.** `d(d(X))` applique deux fois `gradient` : on obtient un tenseur de dérivées secondes de forme `(3, 2, 28, 28)`. Multiplié par `X` (diffusion), puis passé dans `fft.irfftn`, il donne un tableau `(3, 2, 28, 54)`. `.T[:,:3].flat[:57]` en garde 57 coefficients.
2. **Poids.** La chaîne de 57 octets sert de graine : la matrice des poids 10×57 vaut `octet ** k` pour `k = 11…20`, calculée en `int64`. Le dépassement d'entier (arithmétique modulo 2⁶⁴) donne des poids d'allure pseudo-aléatoire, entièrement déterminés par les 57 octets.
3. **Décision.** Le produit `poids @ caractéristiques` donne 10 scores ; `argmin` choisit le chiffre.

La prédiction ne dépend pas de l'échelle de l'image : multiplier `X` par une constante positive multiplie tous les scores par la même valeur.

## Fichiers

- `mnist.py` : le code golfé, tel quel.
- `classify.py` : `predict(image)` exécute `mnist.py` sur une image.
- `evaluate.py` : télécharge le jeu de test MNIST et affiche la précision.
- `cnn.py` / `cnn.pt` : le CNN de comparaison et ses poids entraînés.
- `compare.py` : compare les deux modèles sur le jeu de test.
- `data.py` : téléchargement et lecture de MNIST.
- `server.py` + `draw.html` : interface de dessin (les deux modèles). Le dessin est recadré, ramené à 20×20 et centré sur son centre de masse dans une image 28×28, comme dans MNIST.
