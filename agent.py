import random
import pickle
from collections import defaultdict
from bluff_env import MiniBluffEnv

class QLearningAgent:
    def __init__(self, alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_decay=0.9999, min_epsilon=0.05):
        self.q_table = defaultdict(float)  # Default Q-value = 0.0
        self.alpha = alpha                 # Learning Rate (kitni tezi se seekhe)
        self.gamma = gamma                 # Discount Factor (future reward ki value)
        self.epsilon = epsilon             # Exploration rate
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

    def choose_action(self, state, valid_actions, training=True):
        # Exploration: Random move try karo
        if training and random.random() < self.epsilon:
            return random.choice(valid_actions)

        # Exploitation: Sabse highest Q-value wala move chuno
        q_values = [self.q_table[(state, a)] for a in valid_actions]
        max_q = max(q_values)
        # Agar multiple moves ka score same ho, toh unmein se random chuno
        best_actions = [a for a, q in zip(valid_actions, q_values) if q == max_q]
        return random.choice(best_actions)

    def update(self, state, action, reward, next_state, next_valid_actions, done):
        old_q = self.q_table[(state, action)]
        if done or not next_valid_actions:
            target = reward
        else:
            max_next_q = max(self.q_table[(next_state, a)] for a in next_valid_actions)
            target = reward + self.gamma * max_next_q

        # Q-Learning Update Formula
        self.q_table[(state, action)] = old_q + self.alpha * (target - old_q)

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)


def train_self_play(episodes=50000):
    env = MiniBluffEnv()
    agent = QLearningAgent()

    for ep in range(1, episodes + 1):
        env.reset()
        last_move = {0: None, 1: None}  # Har player ka pichla (state, action)
        steps = 0

        while not env.done and steps < 50:
            player = env.turn
            state = env.get_state(player)
            valid_actions = env.get_valid_actions(player)

            # Agar is player ne pehle koi move chala tha, toh ab uska Q-value update karo (-0.1 step penalty)
            if last_move[player] is not None:
                prev_state, prev_action = last_move[player]
                agent.update(prev_state, prev_action, -0.1, state, valid_actions, done=False)

            action = agent.choose_action(state, valid_actions, training=True)
            last_move[player] = (state, action)

            _, done, winner = env.step(action)
            steps += 1

            # Game khatam hone par dono players ko final reward (+10 ya -10) do
            if done:
                for p in [0, 1]:
                    if last_move[p] is not None:
                        p_state, p_action = last_move[p]
                        final_reward = 10.0 if p == winner else -10.0
                        agent.update(p_state, p_action, final_reward, None, None, done=True)

        agent.decay_epsilon()

        if ep % 10000 == 0:
            print(f"Episode {ep}/{episodes} | Epsilon: {agent.epsilon:.3f} | States Learned: {len(agent.q_table)}")

    # Trained brain ko save kar lo
    with open("bluff_ai_brain.pkl", "wb") as f:
        pickle.dump(dict(agent.q_table), f)
    print("\nTraining Complete! AI brain 'bluff_ai_brain.pkl' mein save ho gaya.")
    return agent


def evaluate_vs_random(agent, games=1000):
    env = MiniBluffEnv()
    ai_wins = 0

    for _ in range(games):
        env.reset()
        steps = 0
        while not env.done and steps < 50:
            player = env.turn
            valid_actions = env.get_valid_actions(player)
            if player == 0:  # Player 0 = Trained AI
                state = env.get_state(player)
                action = agent.choose_action(state, valid_actions, training=False)
            else:            # Player 1 = Random Bot
                action = random.choice(valid_actions)
            _, done, winner = env.step(action)
            steps += 1

        if env.winner == 0:
            ai_wins += 1

    print(f"Evaluation: Trained AI ne Random Bot ke khilaf {games} mein se {ai_wins} games jeete ({ai_wins/games*100:.1f}% Win Rate)!")


if __name__ == "__main__":
    trained_agent = train_self_play(episodes=50000)
    evaluate_vs_random(trained_agent, games=1000)