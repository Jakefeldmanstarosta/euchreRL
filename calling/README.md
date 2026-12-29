# Calling-strategy analysis (round 5)
Final network: ../net_it2.pt (copy-search round 2). npnet.py runs it in NumPy (no PyTorch needed).
1. play_log.py NET 3000 SEED /tmp/hands_SEED.pkl  (x4, seeds 100-103 = 12,000 games, 126,734 hands)
2. counterfactual.py NET /tmp/hands_S.pkl /tmp/cf_S.pkl  - replays every bidding decision with the other action
   (call -> pass, pass -> the net's best non-alone call) and plays the hand out. Determinism check: 4000/4000 replays matched.
3. prep_table.py builds decisions.pkl (522,414 decisions; ev_call, ev_pass, gain = call minus pass, in hand points for the decider's team).
4. tables_by_shape.py, weakest_calls.py, euchre_and_breakeven.py, examples_and_policy.py print the tables in the results doc.
Points are per hand; game score is ignored.
