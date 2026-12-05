import random
from itertools import combinations

class MiniBluffEnv:
    def __init__(self):
        # 3 Ranks: 0 = Ace, 1 = King, 2 = Queen (har rank ke 2 cards)
        self.ranks = [0, 1, 2]
        self.rank_names = {0: 'A', 1: 'K', 2: 'Q'}
        self.reset()

    def reset(self):
        # 6 cards ka deck banao aur shuffle karo
        deck = [0, 0, 1, 1, 2, 2]
        random.shuffle(deck)

        # Dono players ko 3-3 cards baant do
        self.hands = {
            0: sorted(deck[:3]),
            1: sorted(deck[3:])
        }

        self.pile = []               # Beech mein rakhe hue saare cards
        self.last_played_cards = []  # Pichle player ne jo cards rakhe (check ke liye)
        self.last_player = None      # Aakhiri baar card kisne rakha tha
        self.current_rank = None     # Is round mein kaunsa rank chal raha hai
        self.turn = 0                # Player 0 se game start hoga
        self.done = False            # Kya game khatam ho gaya?
        self.winner = None

        return self.get_state(self.turn)

    def get_state(self, player):
        # Apne haath mein har rank ke kitne cards hain: e.g., (1, 0, 2)
        my_hand = self.hands[player]
        hand_counts = tuple(my_hand.count(r) for r in self.ranks)

        opp_card_count = len(self.hands[1 - player])
        pile_size = len(self.pile)
        last_count = len(self.last_played_cards)
        rank = -1 if self.current_rank is None else self.current_rank

        return (hand_counts, opp_card_count, pile_size, rank, last_count)

    def get_valid_actions(self, player):
        actions = []
        hand = self.hands[player]

        # Agar opponent ke 0 cards bache hain (aakhiri move ka twist!),
        # toh tum sirf CHECK kar sakte ho ya PASS (haar maan lena)
        if self.last_player is not None and len(self.hands[self.last_player]) == 0:
            return [('CHECK',), ('PASS',)]

        # Case 1: Naya round hai (koi rank set nahi hai) -> Sirf PLAY kar sakte ho
        if self.current_rank is None:
            card_combos = set()
            for r in [1, 2]:
                if len(hand) >= r:
                    for c in combinations(hand, r):
                        card_combos.add(c)
            for rank in self.ranks:
                for combo in card_combos:
                    actions.append(('PLAY', rank, combo))
        
        # Case 2: Round chal raha hai -> PASS, CHECK, ya same rank PLAY
        else:
            actions.append(('PASS',))
            actions.append(('CHECK',))
            card_combos = set()
            for r in [1, 2]:
                if len(hand) >= r:
                    for c in combinations(hand, r):
                        card_combos.add(c)
            for combo in card_combos:
                actions.append(('PLAY', self.current_rank, combo))

        return actions

    def step(self, action):
        player = self.turn
        opponent = 1 - player
        act_type = action[0]

        if act_type == 'PLAY':
            _, declared_rank, cards = action
            for c in cards:
                self.hands[player].remove(c)
            self.pile.extend(cards)
            self.last_played_cards = list(cards)
            self.last_player = player
            self.current_rank = declared_rank
            self.turn = opponent

        elif act_type == 'PASS':
            if len(self.hands[self.last_player]) == 0:
                self.done = True
                self.winner = self.last_player
            else:
                self.pile = []
                self.last_played_cards = []
                self.current_rank = None
                self.turn = self.last_player

        elif act_type == 'CHECK':
            was_truth = all(c == self.current_rank for c in self.last_played_cards)

            if was_truth:
                self.hands[player].extend(self.pile)
                self.hands[player].sort()
                if len(self.hands[self.last_player]) == 0:
                    self.done = True
                    self.winner = self.last_player
                else:
                    self.turn = self.last_player
            else:
                self.hands[self.last_player].extend(self.pile)
                self.hands[self.last_player].sort()
                self.turn = player

            self.pile = []
            self.last_played_cards = []
            self.current_rank = None

        return self.get_state(self.turn), self.done, self.winner


if __name__ == "__main__":
    env = MiniBluffEnv()
    state = env.reset()
    steps = 0

    while not env.done and steps < 30:
        actions = env.get_valid_actions(env.turn)
        action = random.choice(actions)
        print(f"Turn {steps} | Player {env.turn} ne chala: {action}")
        state, done, winner = env.step(action)
        steps += 1

    print(f"\nGame Over! Winner: Player {winner} (Total turns: {steps})")