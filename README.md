# 🃏 Mini-Bluff AI: Self-Play Reinforcement Learning Agent

A custom **imperfect-information card game environment** and a **Self-Play Tabular Q-Learning Agent** that learns optimal bluffing, passing, and challenge strategies from scratch without any external dataset or hard-coded heuristics.

![Learning Curve](learning_curve.png)

## 🎯 Overview
Unlike perfect-information games (e.g., Chess, Tic-Tac-Toe), card games like **Bluff (Cheat / I Doubt It)** involve hidden state information and deception. This project scales down the classic Bluff card game into **Mini-Bluff** (2 players, 6 cards: two each of Ace, King, and Queen) to train an RL agent via self-play.

### Key Highlights
- **Custom Gym-Style Environment (`bluff_env.py`):** Implements turn-based play, hidden hands, pile discarding on pass, and last-move verification on challenge (`CHECK`).
- **Imperfect Information Observation Space:** Agents only observe their own hand counts, opponent's card count, pile size, current declared rank, and last played card count.
- **Self-Play Q-Learning (`agent.py`):** Trains for 50,000 episodes using epsilon-greedy exploration and reward shaping (`+10` win, `-10` loss, `-0.1` per-step penalty to prevent stalling).
- **Performance:** Converges across ~3,300 state-action pairs, achieving a **99.7% win rate** against a random baseline over 1,000 evaluation games.
- **Interactive CLI (`play.py`):** Play directly against the trained AI agent in your terminal.

---

## 🛠️ Project Structure
```text
├── bluff_env.py          # Custom Mini-Bluff game engine
├── agent.py              # Self-play Q-Learning trainer & evaluator
├── play.py               # Human vs. AI interactive CLI
├── plot.py               # Generates the training learning curve
├── learning_curve.png    # Win-rate progression plot
└── bluff_ai_brain.pkl    # Saved Q-table (generated after training)
```
