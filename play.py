import pickle
import random
from collections import defaultdict
from bluff_env import MiniBluffEnv

def load_ai_brain(filepath="bluff_ai_brain.pkl"):
    with open(filepath, "rb") as f:
        data = pickle.load(f)
    q_table = defaultdict(float, data)
    return q_table

def ai_choose_action(q_table, state, valid_actions):
    q_values = [q_table[(state, a)] for a in valid_actions]
    max_q = max(q_values)
    best_actions = [a for a, q in zip(valid_actions, q_values) if q == max_q]
    return random.choice(best_actions)

def format_cards(cards, rank_names):
    return [rank_names[c] for c in cards]

def format_action_for_human(action, rank_names):
    if action[0] == 'PASS':
        return "PASS (Apni baari chhodo)"
    elif action[0] == 'CHECK':
        return "CHECK (Bluff pakdo!)"
    else:
        _, rank, cards = action
        c_str = ", ".join(format_cards(cards, rank_names))
        return f"PLAY -> Bolo '{len(cards)} {rank_names[rank]}' (Asli cards rakho: [{c_str}])"

def play_game():
    env = MiniBluffEnv()
    q_table = load_ai_brain()
    env.reset()

    print("\n=== MINI-BLUFF: TUM (Player 0) vs TRAINED AI (Player 1) ===")
    print("Cards: A (Ace), K (King), Q (Queen) | Har rank ke 2-2 cards hain.\n")

    while not env.done:
        player = env.turn
        valid_actions = env.get_valid_actions(player)

        print("-" * 50)
        print(f"Tumhare Cards: {format_cards(env.hands[0], env.rank_names)} | AI ke paas bache cards: {len(env.hands[1])} | Pile mein cards: {len(env.pile)}")
        if env.current_rank is not None:
            print(f"Current Round Rank: {env.rank_names[env.current_rank]}")

        if player == 0:  # Human Turn
            print("\nTumhari baari! Option chuno:")
            for idx, act in enumerate(valid_actions):
                print(f"  [{idx}] {format_action_for_human(act, env.rank_names)}")

            while True:
                try:
                    choice = int(input("\nApna option number daalo: "))
                    if 0 <= choice < len(valid_actions):
                        action = valid_actions[choice]
                        break
                    else:
                        print("Sahi number daalo!")
                except ValueError:
                    print("Sirf number daalo!")
        else:  # AI Turn
            state = env.get_state(1)
            action = ai_choose_action(q_table, state, valid_actions)
            if action[0] == 'PLAY':
                _, rank, cards = action
                print(f"\n🤖 AI ne chala: '{len(cards)} {env.rank_names[rank]}' (Cards face-down rakhe)")
            elif action[0] == 'PASS':
                print("\n🤖 AI ne bola: PASS")
            elif action[0] == 'CHECK':
                print("\n🤖 AI ne bola: CHECK (Bluff!)")

        # Agar CHECK ho raha hai toh step() se pehle asli cards save kar lo dikhane ke liye
        if action[0] == 'CHECK':
            revealed = format_cards(env.last_played_cards, env.rank_names)
            claimed = env.rank_names[env.current_rank]
            was_truth = all(c == env.current_rank for c in env.last_played_cards)
            print(f"\n🔍 CARDS KHULE! Bola gaya tha '{claimed}', Asli cards nikle: {revealed}")
            if was_truth:
                print("✅ SACH THA! Check bolne wale ko pura pile uthana pada.")
            else:
                print("🚨 BLUFF PAKDA GAYA! Jhooth bolne wale ko pura pile uthana pada.")

        env.step(action)

    print("\n" + "=" * 50)
    if env.winner == 0:
        print("🎉 BADHAI HO! Tumne apne AI ko hara diya!")
    else:
        print("🤖 AI JEET GAYA! Tumhara banaya hua AI tumpe bhari pad gaya!")
    print("=" * 50)

if __name__ == "__main__":
    play_game()