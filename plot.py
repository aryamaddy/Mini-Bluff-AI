import random
import matplotlib.pyplot as plt
from bluff_env import MiniBluffEnv
from agent import QLearningAgent

def evaluate_win_rate(agent, games=500):
    env = MiniBluffEnv()
    wins = 0
    for _ in range(games):
        env.reset()
        steps = 0
        while not env.done and steps < 50:
            p = env.turn
            valid_actions = env.get_valid_actions(p)
            if p == 0:
                action = agent.choose_action(env.get_state(p), valid_actions, training=False)
            else:
                action = random.choice(valid_actions)
            env.step(action)
            steps += 1
        if env.winner == 0:
            wins += 1
    return (wins / games) * 100

def train_and_plot(episodes=5000, eval_every=200):
    env = MiniBluffEnv()
    agent = QLearningAgent(epsilon_decay=0.999) # Thoda fast decay 5k ke liye
    
    # Episode 0 (Untrained AI) ka win rate add karo
    x_episodes = [0]
    y_win_rates = [evaluate_win_rate(agent)]
    print(f"Episode 0 (Untrained) -> Win Rate vs Random: {y_win_rates[0]:.1f}%")

    for ep in range(1, episodes + 1):
        env.reset()
        last_move = {0: None, 1: None}
        steps = 0

        while not env.done and steps < 50:
            player = env.turn
            state = env.get_state(player)
            valid_actions = env.get_valid_actions(player)

            if last_move[player] is not None:
                prev_s, prev_a = last_move[player]
                agent.update(prev_s, prev_a, -0.1, state, valid_actions, done=False)

            action = agent.choose_action(state, valid_actions, training=True)
            last_move[player] = (state, action)

            _, done, winner = env.step(action)
            steps += 1

            if done:
                for p in [0, 1]:
                    if last_move[p] is not None:
                        p_s, p_a = last_move[p]
                        reward = 10.0 if p == winner else -10.0
                        agent.update(p_s, p_a, reward, None, None, done=True)

        agent.decay_epsilon()

        if ep % eval_every == 0:
            wr = evaluate_win_rate(agent)
            x_episodes.append(ep)
            y_win_rates.append(wr)
            print(f"Episode {ep} -> Win Rate vs Random: {wr:.1f}%")

    plt.figure(figsize=(8, 5))
    plt.plot(x_episodes, y_win_rates, marker='o', color='#2ecc71', linewidth=2)
    plt.title("Self-Play RL Agent: Learning Curve (Mini-Bluff)", fontsize=13)
    plt.xlabel("Training Episodes", fontsize=11)
    plt.ylabel("Win Rate vs Random Bot (%)", fontsize=11)
    plt.ylim(0, 105)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig("learning_curve.png", dpi=150)
    plt.show()


   
    print("Graph 'learning_curve.png' save ho gaya!")

if __name__ == "__main__":
    train_and_plot()
