# PongMind × Atari Pong — une IA qui apprend Pong seule (Deep Q-Network, PyTorch)

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.png"><img src="brand/logo-light.png" alt="PongMind logo" height="64"></picture></p>

*[English](README.md)*

![PongMind — Capture d'écran](docs/screenshots/desktop-fr.png)

**Démo en ligne : https://yous-ai.github.io/pongmind/** – regardez l'IA ou jouez contre elle, rien à installer.

Projet d'apprentissage par renforcement de **Youssouf SAOULI** : un Deep Q-Network qui apprend Pong à partir des pixels du **vrai jeu Atari 2600** et bat l'adversaire original de l'Atari. Vous pouvez l'affronter dans votre navigateur.


## Deux IA, et pourquoi

| | IA principale : vrai Pong Atari | IA de secours : recréation navigateur |
|---|---|---|
| Utilisée | Dans les deux modes | Seulement si l'émulateur Atari ne se charge pas |
| Jeu | ROM originale Atari 2600 dans l'Arcade Learning Environment : `ALE/Pong-v5` en Python, ALE-WebAssembly dans le navigateur | Recréation JavaScript, en 21 points |
| Entrée de l'IA | 4 images 84×84 en niveaux de gris (pixels) | 6 nombres : position/vitesse de la balle, positions des raquettes |
| Réseau | CNN « Nature » (3 conv + 512 dense), 6 actions du joystick | MLP 6 → 128 → 128 → 3 |
| Entraînement | `train_atari.py`, 1M de décisions | `train_custom.py`, 300k pas |
| Dans la page | `web/atari.js`, `web/atari/pong_dqn.onnx` | `web/pong.js`, `web/model.json` |

**Deux modes de jeu sur la page :** *Vous vs IA* (vous contrôlez la raquette gauche) et *IA vs vrai Atari* (l'IA contre le CPU original de l'Atari). Les deux font tourner le **vrai Pong de l'Atari 2600** dans le navigateur : l'Arcade Learning Environment compilé en WebAssembly par la Farama Foundation (`@farama/ale-wasm`, GPL-2.0, ROM incluse) est chargé depuis le CDN public jsDelivr, ce dépôt n'héberge donc aucune ROM. ALE n'a pas d'API deux joueurs : dans *Vous vs IA*, votre raquette est écrite dans la RAM de la console à chaque image ; la physique de la balle et les collisions restent celles du jeu original. Le CNN de l'IA tourne dans la page avec ONNX Runtime Web, sur les mêmes images prétraitées qu'à l'entraînement. Si l'émulateur ne se charge pas, *Vous vs IA* bascule sur une recréation aux mêmes couleurs (`web/pong.js`) avec sa propre petite IA, et le signale.

## Fonctionnalités
- Regarder l'IA affronter le CPU original de l'Atari, ou jouer contre elle (clavier ou tactile), avec ses Q-values en direct. EN/FR.
- Entraînement sur le vrai Atari : Double DQN, replay buffer de 100k, réseau cible, ε-greedy, prétraitement DeepMind (saut de 4 images avec max-pool, 30 no-op aléatoires, rewards bornées).
- Aussi dans le code : une ligue / hall of fame en self-play (`train_selfplay.py`, `selfplay_env.py`).

## Démarrage rapide
Voir [INSTALL.fr.md](INSTALL.fr.md). Démo navigateur : double-cliquez sur `run.bat` (Windows) ou lancez `./run.sh`, puis ouvrez http://localhost:8000.

Entraîner sur le vrai Pong Atari (Windows) : `run.bat train` (macOS/Linux : `./run.sh train`). Le script installe `requirements-atari.txt`, entraîne 1M de pas, puis enregistre `docs/pong_ale.mp4`. Autres commandes :
```
python evaluate.py                              # 30 parties à graine fixe -> docs/evaluation.json
python -m pytest tests -q                       # tests automatiques
python train_atari.py --video docs/pong_ale.mp4 # enregistrer une partie complète
```
Durée pour 1M de pas (Pong devient en général positif entre 0,5 et 1M de pas) : environ 1 h avec un GPU NVIDIA, environ 3–5 h sur le CPU 4 cœurs d'un portable (mesuré ~65 pas/s sur un CPU 2 cœurs).

## Résultats
![L'IA entraînée (à droite, en vert) contre le CPU Atari](docs/pong_ale.gif)

**Vrai Pong Atari, après 1M de décisions (environ 3 h 30 sur le CPU 4 cœurs d'un portable, sans GPU) :**
- **30 victoires sur 30** parties complètes contre le CPU Atari. L'IA atteint toujours 21 ; le CPU marque 7,5 points en moyenne. Partie la plus serrée : 21–20. Tous les scores sont dans [docs/evaluation.json](docs/evaluation.json) ; pour les rejouer : `python evaluate.py`.
- L'apprentissage a été lent : sur les 200 000 premières décisions, elle perdait environ 21–1 en moyenne, sans une seule victoire. Première victoire vers 486 000 décisions, première moyenne positive sur 10 parties vers 823 000.
- Partie complète enregistrée : [docs/pong_ale.mp4](docs/pong_ale.mp4) (21–10).

Réglages : graines 0 à 29, pas de « sticky actions », jusqu'à 30 no-op aléatoires au départ, 1 % de coups au hasard. Le reste du jeu est déterministe : ces scores ne décrivent donc que ce cadre. Une évaluation précédente, sans graine fixe, comportait une défaite 16–21.

IA de la recréation contre son CPU scripté : victoires de 21–0 à 21–7 sur 6 parties (test automatique).

## Technologies
Python · PyTorch · Gymnasium · ale-py (Arcade Learning Environment) · NumPy · JavaScript · HTML5 Canvas · Web Audio

## Auteur
Youssouf SAOULI – [GitHub](https://github.com/yous-ai)

## Licence
Le jeu tourne sur l'Arcade Learning Environment (Farama Foundation). Pong © Atari. Projet de fan, non affilié à Atari ni approuvé par Atari.
MIT – voir [LICENSE](LICENSE). Atari et Pong sont des marques de leurs propriétaires ; ce projet n'y est pas affilié.
