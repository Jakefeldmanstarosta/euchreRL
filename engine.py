"""Euchre engine. 24-card deck, games to 10, stick the dealer,
dealer's partner must go alone if they order it up in round 1."""
import random
import numpy as np

SUITS = "CDHS"          # clubs/spades black, diamonds/hearts red; same color: s <-> 3-s
RANKS = ["9", "10", "J", "Q", "K", "A"]
J = 2
def suit(c): return c // 6
def rank(c): return c % 6
def cname(c): return RANKS[rank(c)] + SUITS[suit(c)]

# actions (canonical space)
PASS, ORDER, ORDER_ALONE = 24, 25, 26
NAME = 27          # 27..30 name suit
NAME_ALONE = 31    # 31..34
N_ACT = 35
OBS_DIM = 321

def eff_suit(c, trump):
    if trump is not None and rank(c) == J and suit(c) == 3 - trump:
        return trump
    return suit(c)

def power(c, trump, led):
    s, r = suit(c), rank(c)
    if r == J and s == trump: return 100
    if r == J and s == 3 - trump: return 99
    if s == trump: return 50 + r
    if eff_suit(c, trump) == led: return 10 + r
    return 0

def lead_category(c, trump):
    s, r = suit(c), rank(c)
    if r == J and s == trump: return "Right bower"
    if r == J and s == 3 - trump: return "Left bower"
    if s == trump: return "Trump " + RANKS[r]
    return "Off-suit " + RANKS[r]

def make_perm(ref):
    """canonical suit index for each raw suit: ref->0, same color->1, others->2,3"""
    others = [s for s in range(4) if s != ref and s != 3 - ref]
    p = [0] * 4
    p[ref] = 0; p[3 - ref] = 1; p[others[0]] = 2; p[others[1]] = 3
    inv = [0] * 4
    for s in range(4): inv[p[s]] = s
    return p, inv

PERMS = [make_perm(r) for r in range(4)]
# card maps
CPERM = [[PERMS[r][0][suit(c)] * 6 + rank(c) for c in range(24)] for r in range(4)]
CINV = [[PERMS[r][1][suit(c)] * 6 + rank(c) for c in range(24)] for r in range(4)]


class Game:
    """One endless stream of games. Phases: 0 bid1, 1 discard, 2 bid2, 3 play."""
    def __init__(self, rng=None, record=False):
        self.rng = rng or random.Random()
        self.record = record
        self.scores = [0, 0]
        self.dealer = self.rng.randrange(4)
        self.hand_log = []          # finished-hand records when record=True
        self.games_finished = []    # winners of finished games
        self.new_hand()

    # ---------- dealing / bidding ----------
    def new_hand(self):
        deck = list(range(24)); self.rng.shuffle(deck)
        self.hands = [set(deck[i * 5:(i + 1) * 5]) for i in range(4)]
        self.upcard = deck[20]
        self.kitty = deck[21:]
        self.phase = 0
        self.to_act = (self.dealer + 1) % 4
        self.r1_pass = [0] * 4; self.r2_pass = [0] * 4
        self.trump = None; self.maker = None; self.alone = False; self.out = None
        self.round_called = None
        self.picked_up = False; self.turned_down = False
        self.discard = None
        self.trick = []; self.leader = None
        self.tricks = [0, 0]; self.trick_no = 0
        self.played = [[] for _ in range(4)]
        self.voids = [[0] * 4 for _ in range(4)]
        self.trick_log = []
        self.history = []; self.bid_log = []
        self.start_scores = list(self.scores)

    def team(self, s): return s % 2

    def legal_raw(self):
        """list of raw actions for the player to act"""
        s = self.to_act
        if self.phase == 0:
            if s == (self.dealer + 2) % 4:
                return [PASS, ORDER_ALONE]
            return [PASS, ORDER, ORDER_ALONE]
        if self.phase == 1:
            return sorted(self.hands[s])
        if self.phase == 2:
            up = suit(self.upcard)
            acts = [] if s == self.dealer else [PASS]
            acts += [NAME + x for x in range(4) if x != up]
            acts += [NAME_ALONE + x for x in range(4) if x != up]
            return acts
        # play
        h = self.hands[s]
        if self.trick:
            led = eff_suit(self.trick[0][1], self.trump)
            f = [c for c in h if eff_suit(c, self.trump) == led]
            if f: return sorted(f)
        return sorted(h)

    def _set_trump(self, seat, t, alone, rnd):
        self.trump, self.maker, self.alone, self.round_called = t, seat, alone, rnd
        if alone: self.out = (seat + 2) % 4

    def _next_active(self, s):
        s = (s + 1) % 4
        if s == self.out: s = (s + 1) % 4
        return s

    def _start_play(self):
        self.phase = 3
        self.leader = self._next_active(self.dealer)
        self.to_act = self.leader

    def step(self, a):
        """apply raw action; returns None or (points_team0, points_team1) when a hand ends"""
        s = self.to_act
        self.history.append((s, a))
        if self.record and self.phase in (0, 2):
            self.bid_log.append((s, 1 if self.phase == 0 else 2, sorted(self.hands[s]), a))
        if self.phase == 0:
            if a == PASS:
                self.r1_pass[s] = 1
                if s == self.dealer:
                    self.phase = 2; self.turned_down = True
                    self.to_act = (self.dealer + 1) % 4
                else:
                    self.to_act = (s + 1) % 4
                return None
            alone = (a == ORDER_ALONE) or s == (self.dealer + 2) % 4
            self._set_trump(s, suit(self.upcard), alone, 1)
            if self.out == self.dealer:
                # dealer sits out; upcard goes out of play with the kitty
                self.turned_down = False; self.picked_up = False
                self._start_play()
            else:
                self.hands[self.dealer].add(self.upcard); self.picked_up = True
                self.phase = 1; self.to_act = self.dealer
            return None
        if self.phase == 1:
            self.hands[s].remove(a); self.discard = a
            self._start_play(); return None
        if self.phase == 2:
            if a == PASS:
                self.r2_pass[s] = 1; self.to_act = (s + 1) % 4; return None
            if a >= NAME_ALONE: self._set_trump(s, a - NAME_ALONE, True, 2)
            else: self._set_trump(s, a - NAME, False, 2)
            self._start_play(); return None
        # play
        t = self.trump
        if self.trick:
            led = eff_suit(self.trick[0][1], t)
            if eff_suit(a, t) != led: self.voids[s][led] = 1
        self.hands[s].remove(a)
        self.trick.append((s, a))
        n_active = 3 if self.out is not None else 4
        if len(self.trick) < n_active:
            self.to_act = self._next_active(s); return None
        led = eff_suit(self.trick[0][1], t)
        win = max(self.trick, key=lambda x: power(x[1], t, led))[0]
        if self.record:
            self.trick_log.append((self.trick_no, self.trick[0][0], self.trick[0][1], win))
        for (p, c) in self.trick: self.played[p].append(c)
        self.tricks[self.team(win)] += 1
        self.trick = []; self.trick_no += 1
        if self.trick_no < 5:
            self.leader = win; self.to_act = win; return None
        return self._score()

    def _score(self):
        mt = self.team(self.maker)
        m = self.tricks[mt]
        pts = [0, 0]
        if m == 5: pts[mt] = 4 if self.alone else 2
        elif m >= 3: pts[mt] = 1
        else: pts[1 - mt] = 2
        if self.record:
            self.hand_log.append(dict(dealer=self.dealer, maker=self.maker, rnd=self.round_called,
                                      alone=self.alone, trump=self.trump, maker_tricks=m, pts=pts,
                                      upcard=self.upcard, tricks=self.trick_log, picked=self.picked_up,
                                      bids=self.bid_log, scores=list(self.start_scores)))
        self.scores[0] += pts[0]; self.scores[1] += pts[1]
        res = (pts[0], pts[1])
        if max(self.scores) >= 10:
            self.games_finished.append(0 if self.scores[0] >= 10 else 1)
            self.scores = [0, 0]
            self.dealer = self.rng.randrange(4)
        else:
            self.dealer = (self.dealer + 1) % 4
        self.new_hand()
        return res

    # ---------- observation ----------
    def observe(self, memory=True):
        """canonical obs for player to act, legal mask, and ref suit for mapping back"""
        s = self.to_act
        ref = self.trump if self.trump is not None else suit(self.upcard)
        cp = CPERM[ref]
        o = np.zeros(OBS_DIM, dtype=np.float32)
        rel = lambda x: (x - s) % 4
        o[self.phase] = 1
        for c in self.hands[s]: o[4 + cp[c]] = 1
        o[28 + cp[self.upcard]] = 1
        o[52 + rel(self.dealer)] = 1
        for p in range(4):
            if self.r1_pass[p]: o[56 + rel(p)] = 1
            if self.r2_pass[p]: o[60 + rel(p)] = 1
        if self.trump is not None:
            o[64] = 1; o[65 + rel(self.maker)] = 1
            o[69] = self.alone
            if self.out is not None: o[70 + rel(self.out)] = 1
        o[74] = self.picked_up; o[75] = self.turned_down
        if self.discard is not None and s == self.dealer: o[76 + cp[self.discard]] = 1
        if memory:
            for p in range(4):
                b = 100 + 24 * rel(p)
                for c in self.played[p]: o[b + cp[c]] = 1
            perm = PERMS[ref][0]
            for p in range(4):
                for x in range(4):
                    if self.voids[p][x]: o[292 + 4 * rel(p) + perm[x]] = 1
        for (p, c) in self.trick: o[196 + 24 * rel(p) + cp[c]] = 1
        if self.phase == 3:
            o[308 + self.trick_no] = 1; o[313 + rel(self.leader)] = 1
            o[317] = self.tricks[self.team(s)] / 5; o[318] = self.tricks[1 - self.team(s)] / 5
        o[319] = self.scores[self.team(s)] / 10; o[320] = self.scores[1 - self.team(s)] / 10
        mask = np.zeros(N_ACT, dtype=bool)
        perm = PERMS[ref][0]
        for a in self.legal_raw():
            if a < 24: mask[cp[a]] = True
            elif a >= NAME_ALONE: mask[NAME_ALONE + perm[a - NAME_ALONE]] = True
            elif a >= NAME: mask[NAME + perm[a - NAME]] = True
            else: mask[a] = True
        return o, mask, ref

def canon_to_raw(a, ref):
    if a < 24: return CINV[ref][a]
    inv = PERMS[ref][1]
    if a >= NAME_ALONE: return NAME_ALONE + inv[a - NAME_ALONE]
    if a >= NAME: return NAME + inv[a - NAME]
    return a
