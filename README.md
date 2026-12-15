# Tic-Tac-Toe AI from Scratch

A tic-tac-toe AI built three ways: exact search (minimax), supervised learning, and reinforcement learning. Everything is in one notebook, `tictactoe_ai_from_scratch.ipynb`.

Tic-tac-toe is a solved game: perfect play never loses, and wins whenever the opponent slips. The goal here is **never lose, and win whenever possible**.

## What's inside

| Step | Approach | Idea |
|------|----------|------|
| 1 | **Minimax (negamax)** | Searches the full game tree and scores every position. Faster wins and slower losses score higher. Used as ground truth. |
| 2 | **Supervised learning** | A small MLP learns to copy minimax on every reachable position. |
| 3 | **Self-play RL (REINFORCE)** | A randomly initialised network learns only from win/draw/loss. It never sees minimax. |

### 1. Game + minimax
- Board is a tuple of 9 ints (`0` empty, `1` = X, `-1` = O).
- `negamax` with `lru_cache` solves each position once.
- There are **5,478 reachable positions**, far fewer than the 255,168 possible games, because many move orders reach the same board.
- The empty board has value 0, so perfect play is a draw.

### 2. Supervised learning
- Every non-terminal position is labeled with its set of optimal moves.
- Network: `18 -> 128 -> 128 -> 9` (ReLU). Input is `[my pieces | opponent pieces]`, so one network plays both sides.
- Trained with cross-entropy against a uniform distribution over the optimal moves. Illegal moves are masked before the softmax.

### 3. Self-play reinforcement learning
- Reward is only `+1` (win), `0` (draw), `-1` (loss).
- Games are simulated in parallel with tensor operations.
- Opponent mix: 70% the current network, 30% a random player, so it learns to punish mistakes instead of settling for draws.
- Advantage is the normalised result, with the batch mean as a baseline.
- Unlike the supervised model, it is not guaranteed to play perfectly.

## Results

> Fill in after running the notebook.

| Model | vs perfect (as X / as O) | vs random (as X / as O) |
|-------|--------------------------|--------------------------|
| Supervised | _W / D / L_ | _W / D / L_ |
| Self-play RL | _W / D / L_ | _W / D / L_ |

## Run it

```bash
pip install torch jupyter
jupyter notebook tictactoe_ai_from_scratch.ipynb
```

Or open it in Google Colab and run all cells.

The last cell lets you play against the supervised model in the terminal (squares 1-9, left to right, top to bottom).

## Requirements
- Python 3.9+
- PyTorch

## Ideas to extend
- Train the RL agent longer or tune `p_random`.
- Compare learning curves of supervised vs RL.
- Try a different board size or connect-four.
