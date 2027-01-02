"""Recent residency, the rule on the host (numpy). The device runs the same rule in device_residency.Recent and the
directory's plan (crit's kernel expert-directory, device_directory.py); trace_replay.recent replays it over a routing trace.

What is resident is what was routed last. Every expert a plan misses is computed by the CPU tier and copied into the
cache beside the round, so it serves from the next round. It takes a slot from the round's victim list: the `swaps`
open slots whose expert was routed longest ago, listed at the round's start (empty slots first, ties to the lower
slot), each taken once, and never one whose expert was routed in this round. A miss that finds the list used up stays
on the CPU tier and is copied in by a later round that misses it again. A profile's experts start in the slots in order
and leave before any routed expert does, the profile's coldest first.

The victims are the slots routed longest ago by default (victims "recent"). With victims "expected" they are the slots
whose expert is least likely to be routed again (ExpectedUses: the rate at which its layer routes an expert at its
place in the layer's history order, measured), ties to the one routed longest ago, then to the lower slot; empty slots
still first.

With a quota (the cache's misses split) a plan's misses are shared between the link and the CPU tier. By worth (the
rate each expert has once this round routed it, ExpectedUses.worth), most first, they take the next victims in turn: the
first quota[misses] of them come over the link before the layer reads them and serve at once; the CPU tier computes the
others, and of those only an expert worth more than its victim's rate by `margin` is copied in beside the round.

    r = RecentResidency(keys=layers * experts, slots=slots, swaps=256)   # victims="expected", experts=experts
    r.preload(profile_keys)                 # hottest first
    for plans in rounds:                    # one decode or verify round
        r.start_round()
        for keys in plans:                  # one routed layer: its distinct keys in the order they are first routed
            hits = r.plan(keys)             # bool per key: resident (the device computes it) or the CPU tier's
    r.reads, r.hits, r.copies, r.rounds
    r.close_slots(slots); r.open_slots(slots)   # slots lent away (a prompt's ring) and back, empty
"""
import numpy as np

EMPTY, COPYING = -1, -2
NEVER = -(1 << 31)
# ExpectedUses: the history orders a layer's calibration chooses among, by half-life in rounds (a geometric set
# spanning a round to a few dozen, not a tuning: each layer takes the one that predicted its routes best), and the
# places of a layer's history order pooled in one rate (buckets of its experts).
HALF_LIVES = (1, 2, 4, 8, 16, 32, 64)
BUCKETS = 32


class ExpectedUses:
    """How likely each expert is to be routed in a round, measured from the rounds so far (numpy; the device's twin is
    device_residency.Expected, value for value). For each half-life h, an expert's routed rounds decay by h (counts);
    its place in its layer's history order (counts descending, ties to the lower expert) falls in one of `buckets`
    equal parts of the layer's experts; each layer counts, per half-life and part, the rounds it routed an expert from
    that part (used) of those it could (seen). An expert's rate is (used + 0.5) / (seen + 1) of its part, under the
    half-life whose rates predicted the layer's routes best (squared error, forgotten at the longest half-life; ties to
    the shorter half-life)."""

    def __init__(self, keys, experts, half_lives=HALF_LIVES, buckets=BUCKETS):
        if experts < 1 or keys % experts:
            raise ValueError("expected uses: whole layers of experts")
        self.keys, self.experts, self.layers = int(keys), int(experts), int(keys) // int(experts)
        self.buckets = min(int(buckets), self.experts)
        half = np.asarray(half_lives, dtype=np.float64)
        self.decay = 0.5 ** (1.0 / half)
        self.forget = 0.5 ** (1.0 / half.max())
        self.H = half.size
        self.layer = np.arange(self.keys) // self.experts
        self.counts = np.zeros((self.H, self.keys))
        self.seen = np.zeros(self.H * self.layers * self.buckets)
        self.used = np.zeros(self.H * self.layers * self.buckets)
        self.loss = np.zeros((self.H, self.layers))
        self.place = self._places()

    def _places(self):
        """[H, keys]: each key's cell, (h * layers + layer) * buckets + its part of the layer's history order."""
        c = self.counts.reshape(self.H * self.layers, self.experts)
        order = np.argsort(-c, axis=1, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.broadcast_to(np.arange(self.experts), order.shape), axis=1)
        part = (rank * self.buckets // self.experts).reshape(self.H, self.keys)
        h = np.arange(self.H)[:, None]
        return (h * self.layers + self.layer[None, :]) * self.buckets + part

    def observe(self, routed):
        """A round ended: routed, bool [keys], the experts it routed."""
        u = np.asarray(routed, dtype=np.float64)
        p = (self.used[self.place] + 0.5) / (self.seen[self.place] + 1.0)
        err = ((u[None, :] - p) ** 2).reshape(self.H, self.layers, self.experts).sum(axis=2)
        self.loss = self.loss * self.forget + err
        cells = self.seen.size
        self.seen += np.bincount(self.place.ravel(), minlength=cells)
        self.used += np.bincount(self.place.ravel(), weights=np.broadcast_to(u, self.place.shape).ravel(),
                                 minlength=cells)
        self.counts = self.counts * self.decay[:, None] + u[None, :]
        self.place = self._places()

    def rate(self, keys):
        """float64 [n]: each key's rate under its layer's best half-life."""
        keys = np.asarray(keys, dtype=np.int64)
        best = np.argmin(self.loss, axis=0)[self.layer[keys]]
        cell = self.place[best, keys]
        return (self.used[cell] + 0.5) / (self.seen[cell] + 1.0)

    def worth(self):
        """float64 [keys]: each key's rate if the round under way routes it: its history decayed a round and counted
        once more, at the place that count takes among its layer's others, decayed alike."""
        L, E = self.layers, self.experts
        best = np.argmin(self.loss, axis=0)
        kept = self.counts.reshape(self.H, L, E)[best, np.arange(L)] * self.decay[best][:, None]
        rank = np.stack([E - np.searchsorted(np.sort(row), row + 1.0, side="right") for row in kept])
        cell = (best * L + np.arange(L))[:, None] * self.buckets + np.minimum(rank, E - 1) * self.buckets // E
        return ((self.used[cell] + 0.5) / (self.seen[cell] + 1.0)).ravel()


class RecentResidency:
    def __init__(self, keys, slots, swaps=256, victims="recent", experts=None, quota=None, margin=0.0):
        if keys < 1 or slots < 1 or swaps < 1:
            raise ValueError("recent residency: keys, slots and copies a round")
        if victims not in ("recent", "expected") or (victims == "expected" and not experts):
            raise ValueError("victims recent, or expected with the experts a layer has")
        if quota and victims != "expected":
            raise ValueError("misses split: victims by expected uses")
        self.quota, self.margin = [int(q) for q in quota or ()], float(margin)
        self.expected = ExpectedUses(keys, experts) if victims == "expected" else None
        self.routed = np.zeros(int(keys), dtype=bool)                 # the keys the round under way routed
        self.keys, self.slots, self.swaps = int(keys), int(slots), int(swaps)
        self.slot_key = np.full(self.slots, EMPTY, dtype=np.int64)
        self.slot_last = np.full(self.slots, NEVER, dtype=np.int64)
        self.key_slot = np.full(self.keys, EMPTY, dtype=np.int64)     # a slot, EMPTY, or COPYING
        self.open = np.ones(self.slots, dtype=bool)                   # False: a slot the cache cannot use now
        self.pending = []                                             # the round's copies (key, slot)
        self.victims = np.zeros(0, dtype=np.int64)
        self.cursor = 0
        self.round = 0
        self.reads = self.hits = self.copies = self.rounds = 0

    def preload(self, keys):
        """A profile's keys (hottest first) into the open slots in slot order; returns the keys placed."""
        slots = [s for s in range(self.slots) if self.open[s] and self.slot_key[s] == EMPTY]
        placed = []
        for key in keys:
            key = int(key)
            if len(placed) == len(slots):
                break
            if 0 <= key < self.keys and self.key_slot[key] == EMPTY:
                slot = slots[len(placed)]
                self.slot_key[slot], self.key_slot[key] = key, slot
                self.slot_last[slot] = -1 - len(placed)
                placed.append(key)
        return placed

    def settle(self):
        """The copies under way land and serve, each stamped with the round it was missed in."""
        for key, slot in self.pending:
            self.slot_key[slot], self.key_slot[key], self.slot_last[slot] = key, slot, self.round
        self.pending = []

    def close_slots(self, slots):
        """Slots the cache cannot use now (a prompt's ring, memory given back): their experts are dropped."""
        self.settle()
        for slot in slots:
            if self.slot_key[slot] >= 0:
                self.key_slot[self.slot_key[slot]] = EMPTY
            self.slot_key[slot], self.slot_last[slot], self.open[slot] = EMPTY, NEVER, False

    def open_slots(self, slots):
        """Closed slots come back empty."""
        for slot in slots:
            self.open[slot] = True

    def start_round(self):
        """The copies of the round before land and serve; the round's victims are listed."""
        self.settle()
        self.round += 1
        self.rounds += 1
        usable = np.flatnonzero(self.open & (self.slot_key >= EMPTY))
        if self.expected is None:
            order = usable[np.lexsort((usable, self.slot_last[usable]))]
        else:
            self.expected.observe(self.routed)
            self.routed[:] = False
            held = self.slot_key[usable]
            score = np.full(usable.size, -1.0)   # an empty slot first
            score[held >= 0] = self.expected.rate(held[held >= 0])
            order = usable[np.lexsort((usable, self.slot_last[usable], score))]
        self.victims, self.cursor = order[:self.swaps], 0
        if self.quota:
            held = self.slot_key[self.victims]
            self.victim_rate = np.full(held.size, -1.0)
            self.victim_rate[held >= 0] = self.expected.rate(held[held >= 0])
            self.worth = self.expected.worth()

    def note(self, keys):
        """Keys routed in the round beside the plans (a pinned core's): the expected victims count them."""
        self.routed[np.asarray(keys, dtype=np.int64)] = True

    def plan(self, keys):
        """One routed layer's distinct keys, in the order they are first routed: whether each is resident. Misses
        whose copy is not under way take the round's next victims."""
        keys = np.asarray(keys, dtype=np.int64)
        self.routed[keys] = True
        where = self.key_slot[keys]
        hit = where >= 0
        self.slot_last[where[hit]] = self.round
        self.reads += keys.size
        self.hits += int(hit.sum())
        if self.quota:
            self._split(keys[where == EMPTY], int((~hit).sum()))
            return hit
        for key in keys[where == EMPTY]:
            slot = -1
            while self.cursor < self.victims.size:
                v = self.victims[self.cursor]
                self.cursor += 1
                if self.slot_key[v] >= EMPTY and self.open[v] and self.slot_last[v] != self.round:
                    slot = v
                    break
            if slot < 0:
                break
            if self.slot_key[slot] >= 0:
                self.key_slot[self.slot_key[slot]] = EMPTY
            self.slot_key[slot], self.key_slot[key] = COPYING, COPYING
            self.pending.append((int(key), int(slot)))
            self.copies += 1
        return hit

    def _split(self, new, misses):
        quota = self.quota[min(misses, len(self.quota) - 1)]
        for turn, key in enumerate(new[np.argsort(-self.worth[new], kind="stable")]):
            while self.cursor < self.victims.size and not (self.slot_key[self.victims[self.cursor]] >= EMPTY
                                                           and self.slot_last[self.victims[self.cursor]] != self.round):
                self.cursor += 1
            if self.cursor >= self.victims.size or (
                    turn >= quota and not self.worth[key] > self.victim_rate[self.cursor] + self.margin):
                break
            slot = self.victims[self.cursor]
            self.cursor += 1
            if self.slot_key[slot] >= 0:
                self.key_slot[self.slot_key[slot]] = EMPTY
            if turn < quota:
                self.slot_key[slot], self.key_slot[key], self.slot_last[slot] = key, slot, self.round
            else:
                self.slot_key[slot], self.key_slot[key] = COPYING, COPYING
                self.pending.append((int(key), int(slot)))
            self.copies += 1

    def resident(self):
        """The resident keys."""
        return np.flatnonzero(self.key_slot >= 0)
