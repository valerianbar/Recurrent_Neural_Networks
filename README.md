# Introduction to Recurrent Neural Networks (RNN)

> 🇫🇷 [Version française](#-version-française) · 🇬🇧 [English version](#-english-version)

---

## 🇫🇷 Version française

### Qu'est-ce qu'un RNN ?

Un **réseau de neurones récurrent (RNN)** est une classe de réseaux conçue pour traiter des **données séquentielles** en conservant l'information des étapes précédentes. Ils sont particulièrement efficaces quand le **contexte et l'ordre** comptent.

- Conçus pour les données séquentielles et temporelles
- Conservent une **mémoire** des entrées passées
- Très utilisés en NLP, prévision et traitement de la parole

> **Exemple** : en lisant une phrase pour prédire le mot suivant, tu ne te bases pas uniquement sur le mot courant, tu te souviens aussi des mots précédents. Un RNN fonctionne pareil : il « se souvient » des informations passées pour choisir le mot le plus probable. Cette mémoire l'aide à comprendre le contexte.

### Composants clés des RNN

**1. Neurones récurrents (Recurrent Neurons)**
L'unité de traitement fondamentale d'un RNN. Elle maintient un **état caché (hidden state)** qui conserve l'information des entrées précédentes. En réinjectant son état caché, l'unité « se souvient » des étapes antérieures et capture les dépendances temporelles.

**2. Déroulement du RNN (RNN Unfolding)**
Le déroulement (*unrolling*) consiste à étaler la structure récurrente dans le temps : chaque étape de la séquence est représentée comme une couche distincte. Cela permet la **rétropropagation à travers le temps (BPTT)**, où les erreurs sont propagées sur les pas de temps pour ajuster les poids.

### Architecture d'un RNN

Contrairement aux réseaux denses classiques où chaque couche a ses propres matrices de poids, les RNN **partagent les mêmes poids à travers les pas de temps**, ce qui leur permet de mémoriser l'information sur une séquence.

1. **Calcul de l'état caché :** `hₜ = σ(U · Xₜ + W · hₜ₋₁ + B)`
   - `h` : état caché courant · `U`, `W` : matrices de poids · `B` : biais
2. **Calcul de la sortie :** `Y = O(V · h + C)`
   - `O` : fonction d'activation · `V`, `C` : poids et biais de sortie
3. **Fonction globale :** `Y = f(X, h, W, U, V, B, C)`

### Fonctionnement (mise à jour de l'état caché)

À chaque pas de temps, l'état caché courant `hₜ` dépend de l'état précédent `hₜ₋₁` et de l'entrée courante `xₜ` :

1. **Mise à jour de l'état :** `hₜ = f(hₜ₋₁, xₜ)`
2. **Activation :** `hₜ = tanh(W_hh · hₜ₋₁ + W_xh · xₜ)`
3. **Sortie :** `yₜ = W_hy · hₜ`

Ces paramètres sont mis à jour par **rétropropagation à travers le temps (BPTT)**, une version de la backpropagation adaptée aux données séquentielles : les gradients sont propagés à travers chaque pas de temps, en tenant compte de la chaîne de dépendances (`h₃` dépend de `h₂`, qui dépend de `h₁`…).

### Types de RNN

1. **One-to-One** : une entrée → une sortie (classification simple, sans séquence).
2. **One-to-Many** : une entrée → plusieurs sorties (ex. *légendage d'image* : une image → une phrase).
3. **Many-to-One** : une séquence → une sortie (ex. *analyse de sentiment* : une phrase → positif/négatif/neutre).
4. **Many-to-Many** : une séquence → une séquence (ex. *traduction* : phrase d'une langue → phrase d'une autre).

### Variantes de RNN

1. **Vanilla RNN** : forme la plus simple, une couche cachée, poids partagés. Bon pour les dépendances courtes, mais limité par le **problème du gradient qui s'évanouit**.
2. **RNN bidirectionnels** : traitent la séquence dans les deux sens (avant et arrière), capturant le contexte passé **et** futur (ex. reconnaissance d'entités nommées, questions-réponses).
3. **LSTM (Long Short-Term Memory)** : introduisent une mémoire avec **3 portes** — *Input Gate* (quelle nouvelle info ajouter), *Forget Gate* (quelle info passée oublier), *Output Gate* (quelle info sortir). Gèrent les dépendances à long terme.
4. **GRU (Gated Recurrent Units)** : simplifient les LSTM en fusionnant les portes d'entrée et d'oubli en une seule *update gate*. Plus rapides, souvent aussi performants.

### RNN vs Réseaux Feedforward (FNN)

| Feedforward (FNN) | Recurrent (RNN) |
|---|---|
| Flux unidirectionnel (entrée → sortie) | Boucles de rétroaction entre les étapes |
| Pas de mémoire des entrées passées | Mémoire via les états cachés |
| Données indépendantes (ex. classification d'images) | Données séquentielles / temporelles |
| Mauvais sur les séquences | Efficace quand le contexte compte (texte, séries temporelles) |

### Avantages

- **Mémoire séquentielle** : idéaux pour les prévisions de séries temporelles.
- **Voisinages de pixels étendus** : combinés à des couches convolutives, ils améliorent le traitement d'images/vidéos.

### Limites

1. **Gradient qui s'évanouit (vanishing gradient)** : les gradients diminuent à chaque pas de temps → apprentissage des dépendances longues difficile.
2. **Gradient qui explose (exploding gradient)** : les gradients grossissent de façon incontrôlée → entraînement instable.

### Applications

- **Prévision de séries temporelles** (bourse, météo)
- **NLP** (modélisation du langage, analyse de sentiment, traduction)
- **Reconnaissance vocale** (speech-to-text)
- **Traitement image/vidéo** (avec des couches convolutives)

### Exemple de code (générateur de texte)

Le notebook [`Recurrent_Neural_Networks.ipynb`](Recurrent_Neural_Networks.ipynb) construit un **générateur de texte caractère par caractère** avec un `SimpleRNN` (TensorFlow/Keras). Étapes :

1. **Imports** (`numpy`, `tensorflow`, `SimpleRNN`, `Dense`).
2. **Texte d'entrée** : `"This is GeeksforGeeks a software training institute"` → on extrait les caractères uniques et on les encode.
3. **Séquences + labels** : pour chaque fenêtre de `seq_length = 3` caractères, le label est le caractère suivant.
4. **One-hot encoding** de `X` et `y`.
5. **Modèle** : `SimpleRNN(50, relu)` + `Dense(softmax)`.
6. **Compilation & entraînement** : perte `categorical_crossentropy`, 100 epochs.
7. **Génération** : à partir de `"This is G"`, on prédit 50 caractères un par un.

Résultat obtenu : ~94 % de précision sur la phrase, et un texte généré qui répète les motifs appris (`This is GeeksforGeeksforGeeks...`).

---

## 🇬🇧 English version

### What is an RNN?

A **Recurrent Neural Network (RNN)** is a class of networks designed to process **sequential data** by retaining information from previous steps. They are especially effective when **context and order** matter.

- Designed for sequential and temporal data
- Maintains a **memory** of past inputs
- Widely used in NLP, forecasting, and speech tasks

> **Example**: when reading a sentence to predict the next word, you don't rely only on the current word but also remember the previous ones. An RNN works the same way: it "remembers" past information to choose the most likely next word. This memory helps it understand context.

### Key components of RNNs

**1. Recurrent Neurons**
The fundamental processing unit of an RNN. It holds a **hidden state** that keeps information about previous inputs. By feeding back its hidden state, the unit "remembers" prior steps and captures dependencies across time.

**2. RNN Unfolding**
Unfolding (unrolling) expands the recurrent structure over time: each step of the sequence is shown as a separate layer. This enables **Backpropagation Through Time (BPTT)**, where errors are propagated across time steps to adjust the weights.

### RNN architecture

Unlike traditional dense networks where each layer has distinct weight matrices, RNNs **share weights across time steps**, letting them remember information over a sequence.

1. **Hidden state:** `hₜ = σ(U · Xₜ + W · hₜ₋₁ + B)`
   - `h`: current hidden state · `U`, `W`: weight matrices · `B`: bias
2. **Output:** `Y = O(V · h + C)`
   - `O`: activation function · `V`, `C`: output weights and bias
3. **Overall function:** `Y = f(X, h, W, U, V, B, C)`

### How it works (updating the hidden state)

At each time step, the current hidden state `hₜ` depends on the previous state `hₜ₋₁` and the current input `xₜ`:

1. **State update:** `hₜ = f(hₜ₋₁, xₜ)`
2. **Activation:** `hₜ = tanh(W_hh · hₜ₋₁ + W_xh · xₜ)`
3. **Output:** `yₜ = W_hy · hₜ`

These parameters are updated via **Backpropagation Through Time (BPTT)**, a version of backpropagation adapted to sequential data: gradients are propagated through each time step, accounting for the dependency chain (`h₃` depends on `h₂`, which depends on `h₁`…).

### Types of RNN

1. **One-to-One**: one input → one output (simple classification, no sequence).
2. **One-to-Many**: one input → multiple outputs (e.g. *image captioning*: one image → a sentence).
3. **Many-to-One**: a sequence → one output (e.g. *sentiment analysis*: a sentence → positive/negative/neutral).
4. **Many-to-Many**: a sequence → a sequence (e.g. *translation*: a sentence in one language → another).

### RNN variants

1. **Vanilla RNN**: simplest form, single hidden layer, shared weights. Good for short dependencies, but limited by the **vanishing gradient problem**.
2. **Bidirectional RNNs**: process the sequence both forward and backward, capturing past **and** future context (e.g. named entity recognition, question answering).
3. **LSTM (Long Short-Term Memory)**: introduce a memory with **3 gates** — *Input Gate* (how much new info to add), *Forget Gate* (what past info to discard), *Output Gate* (what info to output). Handle long-term dependencies.
4. **GRU (Gated Recurrent Units)**: simplify LSTMs by merging the input and forget gates into a single *update gate*. Faster, often just as effective.

### RNN vs Feedforward Networks (FNN)

| Feedforward (FNN) | Recurrent (RNN) |
|---|---|
| One-directional flow (input → output) | Feedback loops between steps |
| No memory of past inputs | Memory via hidden states |
| Independent data (e.g. image classification) | Sequential / time-dependent data |
| Poor on sequences | Effective when context matters (text, time-series) |

### Advantages

- **Sequential memory**: ideal for time-series predictions.
- **Extended pixel neighborhoods**: combined with convolutional layers, they improve image/video processing.

### Limitations

1. **Vanishing gradient**: gradients shrink at each time step → hard to learn long dependencies.
2. **Exploding gradient**: gradients grow uncontrollably → unstable training.

### Applications

- **Time-series prediction** (stock market, weather)
- **NLP** (language modeling, sentiment analysis, translation)
- **Speech recognition** (speech-to-text)
- **Image/video processing** (with convolutional layers)

### Code example (text generator)

The notebook [`Recurrent_Neural_Networks.ipynb`](Recurrent_Neural_Networks.ipynb) builds a **character-by-character text generator** with a `SimpleRNN` (TensorFlow/Keras). Steps:

1. **Imports** (`numpy`, `tensorflow`, `SimpleRNN`, `Dense`).
2. **Input text**: `"This is GeeksforGeeks a software training institute"` → extract unique characters and encode them.
3. **Sequences + labels**: for each window of `seq_length = 3` characters, the label is the next character.
4. **One-hot encoding** of `X` and `y`.
5. **Model**: `SimpleRNN(50, relu)` + `Dense(softmax)`.
6. **Compile & train**: `categorical_crossentropy` loss, 100 epochs.
7. **Generation**: starting from `"This is G"`, predict 50 characters one by one.

Achieved result: ~94% accuracy on the sentence, and generated text repeating the learned patterns (`This is GeeksforGeeksforGeeks...`).

---

*Source : article "Introduction to Recurrent Neural Networks" (GeeksforGeeks).*
