# Euchre bidding lookup table

`bidding_table.csv.gz`: one row for every bidding spot, with the expected hand points of every
legal bid, the best bid, and what the final net (`../net_it2.pt`) does there. Card play is not
in the table; after the bid, the net plays the hand.

## What a spot is

- **round**: 1 (order up or pass on the up card) or 2 (name a suit or pass after the up card was turned down).
- **seat**: `left` (left of dealer, bids first), `partner` (dealer's partner), `right` (right of dealer), `dealer`.
- **up**: rank of the up card (`9 T J Q K A`, `T` = ten). In round 2 this is the turned-down card.
- **up_suit, opp, off1, off2**: your five cards, by suit, high to low. Suits are folded:
  `up_suit` is the up card's suit (trump if ordered in round 1), `opp` is the same-color suit
  (its jack is the left bower when the up suit is trump), and `off1`/`off2` are the two other
  suits, with `off1` the longer (or, if equal length, the higher) holding. `-` means void.
  A `J` in `up_suit` is the right bower; a `J` in `opp` is the left bower.
- **n_up_trump**: cards you hold that would be trump if the up suit were trump (up-suit cards plus
  the left bower). For the dealer this does not count the up card itself.

Every real hand maps to exactly one row: rotate the suits so the up card's suit is `up_suit`,
call its same-color partner `opp`, and order the other two by length then by top cards.
In round 2, `name_opp` means naming the suit that is the same color as the turned-down card
("next"), and `name_off1`/`name_off2` the other two, as labelled by the columns.

Rows: 105,798 hands-with-up-card x 4 seats x 2 rounds = 846,384.

## Columns per bid

Bids: `pass`, `order` (order up / pick up), `order_alone`, `name_opp`, `name_off1`, `name_off2`,
`alone_opp`, `alone_off1`, `alone_off2`. The dealer's partner ordering in round 1 always goes
alone (house rule in the engine), so that seat only has `pass` and `order_alone`. The dealer
cannot pass in round 2 (stick the dealer).

- `ev_<bid>`: average points for your team minus the other team for this hand, if you make that bid
  (so +1 made, +2 march, +4 alone march, -2 euchred; passing can score either way).
  Blank = illegal, or not worth trying (see method).
- `se_<bid>`: standard error of that average. `n_<bid>`: deals it was played on.
- `best`: highest `ev` among the bids still in contention at the end. `runner_up`: next best.
- `margin`, `margin_se`: best minus runner-up, paired on the same deals, and its standard error.
  `close` = margin under 2 standard errors (the two bids are practically tied).
- `net_choice`: what the net bids here. `net_agrees`: net_choice == best.
  `net_loss`, `net_loss_se`: points per hand given up by the net's choice (0 when it agrees).
- `reach_rate`: chance that everyone before you passes when you hold this hand (1 for left in round 1).
- `mult`: 2 if `off1` and `off2` differ (two real suit layouts fold onto this row), else 1.
- `freq_weight` = mult x reach_rate: relative frequency of the spot in play. Use it to weight averages.

## Method

1. Deal the 18 cards you can't see at random. The players before you bid as the net would;
   deals where any of them would have called are thrown away, so the sample matches what you
   know (they all passed). In round 2 you passed in round 1 too. The net's pass-or-call choice
   for every possible hand at every seat was tabulated once, so this filter is exact and fast.
2. Make the bid being evaluated, then the net plays everything after it: later bids, the dealer's
   discard, all card play. Points are for this hand only (game score held at 0-0, as in round 5).
3. Every bid is played on the same deals (common random numbers), so differences between bids
   are much more precise than the individual `se` values suggest.
4. Racing: every bid gets 100 deals; bids still within 2.5 standard errors of the best get
   200, then 300 in total. Alone bids are tried (from the second stage, so 100+ deals) whenever
   the plain version of the same call averages at least 0.8 points. Every evaluated bid has at
   least 100 deals.
5. One step of lookahead: after your bid, you are played by the net too (for example your
   round-2 bid after passing in round 1), so `ev_pass` is the value of passing *and then
   bidding like the net*.

The values are the net's world: partners and opponents bid and play like the net. Against
people who bid and play differently, the right bid can differ, mostly in close spots.

## Files

- `vengine.py`: batched NumPy copy of `../engine.py` (checked identical on 3,000 hands by `check_vengine.py`).
- `build_table.py`: computes the table in 827 chunks (`chunks/`), restartable. 4 workers:
  `OPENBLAS_NUM_THREADS=1 python3 build_table.py ../net_it2.pt W 4 chunks` for W = 0..3.
- `assemble.py chunks bidding_table.csv.gz`: joins the chunks.
- `analysis.py bidding_table.csv.gz`: the summary tables in the results doc.

Reading it:

```python
import pandas as pd
t = pd.read_csv('bidding_table.csv.gz', dtype={'up': str})
t[(t['round'] == 1) & (t.seat == 'left') & (t.up == 'J') & (t.up_suit == 'AK') & (t.opp == 'J')]
```

## How much to trust a row

- Median standard error of `margin` is 0.14 points; 12% of spots (weighted by frequency) are `close`.
- `best` is the top of several noisy averages, which flatters it a little. `verify.py` replayed 4,000
  spots where the net disagrees (sampled by frequency) on 300 fresh deals each: the table's bid still
  won in 70% of them, by 0.11 points per hand on average (the table itself said 0.19). For
  disagreements that are not `close`, it won 87% of the time, by 0.24 points. Results in `verify/`.
- Round 2 rows are rare in play (about 10% of bidding decisions; right of dealer and dealer about
  0.5% each), so the net learned them least and the table's sample is all you have there.
