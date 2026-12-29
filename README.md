# euchreRL

A Euchre bot trained by self-play, and a web app to watch it, play against it, or use it at a real table.

**Play Euchre Bot here:** https://jakefeldmanstarosta.github.io/euchreRL/

Also on Claude: https://claude.ai/artifact/K2iTErn6Cj4wLx6k8C7wkz

## Modes

- **Live Play:** track a real game at your table and get the bot's pick for every bid and card.
- **Watch:** the bots play each other with every hand shown, and each option's expected points.
- **Practice:** play a game against the bots, with an optional peek at their cards.

## Training

- **Model:** a policy/value network, a 3-layer MLP (256 ReLU units per layer) over a 321-number view of the game, with a policy head over 35 actions (each card, pass, order up, name a suit, and going alone) and a value head.
- **Method:** "copy-search" self-play. A search picks the moves, and the network is trained to copy them, for two rounds. The final network is `net_it2.pt`.
- **Benchmark:** the bot won 81.4% of games to 10 against a rules-based bot (±1.7% at 95%, over 2,000 games). Run `python3 bench.py 2000` from the repo root to reproduce it.

## What's in the repo

- `engine.py`: the game engine (24-card deck, games to 10, stick the dealer).
- `agents.py`, `match.py`: the network, the rules-based bot, and matches between bots.
- `npnet.py`: runs the network in NumPy, without PyTorch.
- `bench.py`: the benchmark above.
- `bidding_table/`: expected points for every bidding spot, with the bot's choice beside it. See its README.
- `calling/`: analysis of when the bot calls trump. `decisions.pkl` (118 MB) is too big for GitHub; the steps in `calling/README.md` rebuild it.
- `web/`: the web app (`index.html`, `engine.js`, and the network's weights in `weights.json`). The live site is served from a copy on the `gh-pages` branch.
- `cards.ipynb`: the notebook this project started from.

All vibe coded by dictation to Claude on my walks to and from class.
