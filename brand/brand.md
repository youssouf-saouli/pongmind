# PongMind brand

**EN:** An AI that taught itself Pong: watch it play the real Atari game, then play against it.
**FR :** Une IA qui a appris Pong seule : regardez-la jouer au vrai jeu Atari, puis affrontez-la.

## Logo
The court itself: two paddles and the ball. On light backgrounds it sits in a tile the colour of the Atari 2600 field, on dark or brown backgrounds the shapes stand alone. Left paddle orange, right paddle green, ball off-white, as in the game. Own drawing, not the Atari logo.

| file | use |
|---|---|
| `logo-light.svg` / `.png` | full logo on light backgrounds |
| `logo-dark.svg` / `.png` | full logo on dark backgrounds |
| `logo-mono.svg`, `mark-mono.svg` | one colour (`currentColor`) |
| `mark.svg`, `mark-dark.svg` | symbol alone, light and dark backgrounds |
| `favicon.svg`, `favicon-32.png`, `apple-touch-icon.png` | browser tab and home screen |
| `og.png` | social preview, 1200 x 630 |

Wordmarks are outlines, no font needed. Clear space: a quarter of the mark on every side. Minimum: logo 26 px high, icon 16 px. Full board: `brand-board.png`.

## Theme
The Atari 2600 Pong colours, so the game is recognised at a glance. One theme for the page, both game modes, the logo and the social image.

## Palette
The first four values are sampled from the frames of the emulated game (ALE).

| token | hex | use |
|---|---|---|
| --field | `#904811` | playfield, hero and card bands, logo tile |
| --left | `#D5824A` | left paddle: the player, "You vs AI" |
| --right | `#5CBA5C` | right paddle: the AI, "Real Atari vs AI", best Q-value |
| --ink | `#ECECEC` | walls, ball, titles, text |
| --bg | `#2B1303` | page behind the court, card panels |
| --surf | `#42200A` | side panel, captions |
| --muted | `#F2D9C6` | secondary text |
| --line | `#7E4A24` | quiet borders (decoration only) |

Contrast: ink on field 5.7:1, muted on field 5.0:1, ink on bg 14.9:1, orange on surf 4.9:1, bg on orange 6.0:1, bg on green 7.2:1.
Orange and green on the field are only 2.3:1 and 2.8:1, as in the original game: use them there for paddles, score digits and the logo, never for text to read.

## Type (Google Fonts)
- Display: **Silkscreen** (pixel) - Body/UI: **Space Mono**
- In-game score: drawn as blocky 4x5 pixel digits (no font), like the arcade.

## Game look
Brown-orange field, off-white walls and ball, orange paddle and score on the left, green on the right. The recreation keeps its dashed centre line in a quiet tint (`#B5743F`).

## Page look
Bands of field between off-white walls, separated by the dark brown. Orange paddle on the left edge of the hero, green on the right.

## Do / Don't
- Do: keep orange for the player and green for the AI everywhere; respect reduced motion.
- Don't: no Atari trademark outside the header lockup below, no copied ROM graphics or sounds, no neon/glow.
- Text pairs meet WCAG AA. Small sizes: favicon.svg (drawn for 16-32 px, same tile on light and dark tabs).

## Co-branding lockup
Header: PongMind logo × official Atari logo (`brand/atari-logo.svg`, from Wikimedia Commons, trademark of Atari, red #E41B23 kept as-is) + "PONG". On the dark bar, never recoloured; always paired with the footer credit "Game runs on the Arcade Learning Environment (Farama Foundation). Pong © Atari. Fan project, not affiliated with or endorsed by Atari."
Both modes use the same palette: the emulated game brings it, the recreation copies it.
