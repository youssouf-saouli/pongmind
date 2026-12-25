# PongMind × Atari Pong — une IA qui apprend Pong seule (Deep Q-Network, PyTorch)

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.png"><img src="brand/logo-light.png" alt="PongMind logo" height="64"></picture></p>

*[English](README.md)*

![PongMind — Capture d'écran](docs/screenshots/desktop-fr.png)

**Démo en ligne : https://youssouf-saouli.github.io/pongmind/** – regardez l'IA ou jouez contre elle, rien à installer.

Projet d'apprentissage par renforcement de **Youssouf SAOULI** : un Deep Q-Network qui apprend Pong à partir des pixels du **vrai jeu Atari 2600** et bat l'adversaire original de l'Atari. Vous pouvez l'affronter dans votre navigateur.


## Deux IA, et pourquoi

| | IA principale : vrai Pong Atari | IA de secours : recréation navigateur |
|---|---|---|
| Utilisée | Dans les deux modes | Seulement si l'émulateur Atari ne se charge pas |
| Jeu | ROM originale Atari 2600 dans l'Arcade Learning Environment : `ALE/Pong-v5` en Python, ALE-WebAssembly dans le navigateur | Recréation JavaScript, en 21 points |
| Entrée de l'IA | 4 images 84×84 en niveaux de gris (pixels) | 6 nombres : position/vitesse de la balle, positions des raquettes |
| Réseau | CNN « Nature » (3 conv + 512 dense), 6 actions du joystick | MLP 6 → 128 → 128 → 3 |
| Entraînement | `pongmind/train_atari.py`, puis `pongmind/selfplay.py` | `training/backup-game/`, 300k pas |
| Dans la page | `web/atari.js`, `web/atari/pong_dqn.onnx` | `web/pong.js`, `web/model.json` |

**Deux modes de jeu sur la page :** *Vous vs IA* (vous contrôlez la raquette gauche) et *Vrai Atari vs IA* (le CPU original de l'Atari, à gauche, contre l'IA, à droite). Les deux font tourner le **vrai Pong de l'Atari 2600** dans le navigateur : l'Arcade Learning Environment compilé en WebAssembly par la Farama Foundation (`@farama/ale-wasm`, GPL-2.0, ROM incluse) est chargé depuis le CDN public jsDelivr, ce dépôt n'héberge donc aucune ROM. ALE n'a pas d'API deux joueurs : dans *Vous vs IA*, la page prend la main sur la raquette gauche par la mémoire de la console : elle éteint le joueur ordinateur de la cartouche et écrit la position de la deuxième manette. La physique, les collisions et les services restent ceux du jeu original. Le CNN de l'IA tourne dans la page avec ONNX Runtime Web, sur les mêmes images prétraitées qu'à l'entraînement. Si l'émulateur ne se charge pas, *Vous vs IA* bascule sur une recréation aux mêmes couleurs (`web/pong.js`) avec sa propre petite IA, et le signale.

## Fonctionnalités
- Regarder l'IA affronter le CPU original de l'Atari, ou jouer contre elle (clavier ou tactile), avec ses Q-values en direct. EN/FR.
- Entraînement sur le vrai Atari : Double DQN, replay buffer de 100k, réseau cible, ε-greedy, prétraitement DeepMind (saut de 4 images avec max-pool, 30 no-op aléatoires, rewards bornées).
- Aussi dans le code : une ligue / hall of fame en self-play (`training/first-version/`).

## Démarrage rapide
Jouer sur votre ordinateur : double-cliquez sur `scripts/run.bat` (Windows) ou lancez `scripts/run.sh` (macOS/Linux), puis ouvrez http://localhost:8000. Entraînement, examens et tests : voir [docs/INSTALL.fr.md](docs/INSTALL.fr.md).

## Structure du projet
```
web/        le site : page, pilotage de l'émulateur (atari.js), jeu de secours (pong.js), réseau entraîné
pongmind/   le code Python : réseau, environnement de duel, adversaires, deux étapes d'entraînement, examens
models/     réseaux entraînés (PyTorch)
tests/      tests automatiques
scripts/    lanceurs pour Windows, macOS et Linux
docs/       guides d'installation, résultats enregistrés, vidéo, captures
training/   dépendances d'entraînement, IA du jeu de secours, première version du projet
brand/      logo et couleurs
```

## Résultats
![Étape 1 : l'IA (à droite, en vert) contre le CPU Atari](docs/pong_ale.gif)

**Contre le CPU original de l'Atari :** **30 victoires sur 30** parties à graine fixe, 21–0,8 en moyenne, partie la plus serrée 21–4. Réglages : graines 0 à 29, départs aléatoires, 1 % de coups au hasard, pas de « sticky actions ». Tous les scores sont dans [docs/evaluation.json](docs/evaluation.json) ; pour les rejouer : `python -m pongmind.evaluate`.

**Contre d'autres façons de jouer.** Après l'étape 1 (1M de décisions contre le CPU Atari seulement), un humain a battu l'IA 21–3. Elle avait appris à lire la raquette du CPU, qui suit toujours la balle, et ratait les services quand le joueur de gauche bougeait autrement. L'étape 2 l'entraîne contre des scripts qui imitent des humains et contre ses anciennes versions. Après plusieurs entraînements longs sur un Mac mini, points moyens sur 20 parties par adversaire, avec des graines jamais utilisées à l'entraînement :

| Adversaire à gauche | Après l'étape 1 (IA – adversaire) | Maintenant | Parties gagnées ou en tête, sur 20 |
|---|---|---|---|
| CPU Atari | 21,0 – 4,3 | **21,0 – 0,0** | 20 |
| Edge : frappes très inclinées | 0,1 – 21,0 | **9,7 – 3,2** | 19 |
| Smash : loin de l'IA | 0,1 – 21,0 | **8,4 – 3,5** | 18 |
| Switch : **jamais vu à l'entraînement** | 0,8 – 21,0 | **10,6 – 3,2** | 19 |
| Kickoff avec erreurs humaines : incliné après le service | – | **4,2 – 3,2** | 10 |
| Tracker avec erreurs humaines : renvoie avec le milieu | – | **3,1 – 2,8** | 9 |
| Kickoff, presque parfait | 0,2 – 21,0 | **0,7 – 2,0** | 1 |
| Tracker, presque parfait | 0,0 – 21,0 | **0,0 – 0,8** | 0 |

Contre les scripts, les échanges sont longs : chaque partie est arrêtée après 4000 décisions (environ 4 min 30) avant 21 points, donc « en tête » compte comme gagné. **Elle défend bien mais attaque peu**, et ne bat pas un adversaire presque parfait. Contre l'auteur, elle a remplacé une version plus agressive qui ratait des balles faciles. Détails : [docs/exam.json](docs/exam.json), et le premier entraînement court dans [docs/exam-short-run.json](docs/exam-short-run.json).

Les derniers entraînements ajoutaient des adversaires qui font des erreurs humaines et un petit bonus pour les frappes inclinées ; le code du dépôt est celui de la version précédente.

La vidéo et l'animation montrent le modèle de l'étape 1.

## Technologies
Python · PyTorch · Gymnasium · ale-py (Arcade Learning Environment) · NumPy · JavaScript · HTML5 Canvas · Web Audio

## Auteur
Youssouf SAOULI – [GitHub](https://github.com/youssouf-saouli)

## Licence
Le jeu tourne sur l'Arcade Learning Environment (Farama Foundation). Pong © Atari. Projet de fan, non affilié à Atari ni approuvé par Atari.
MIT – voir [LICENSE](LICENSE). Atari et Pong sont des marques de leurs propriétaires ; ce projet n'y est pas affilié.
