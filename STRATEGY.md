# Strategy

**Model.** A bagged histogram gradient-boosted ensemble (nine bags, 160
depth-2 trees each, learning rate 0.07, 85% row subsampling, one shared set
of 128 quantile bin edges across bags), trained offline on the 12 public
practice snapshots — 2,325 eligible games, 68 of which broke out. The fitted
model ships as `model.json` (bin edges and trees as plain JSON); the program
itself is pure Python standard library, reads `/input/<id>.in`, writes
`/output/<id>.out`, and is fully deterministic.

**Features (29 per eligible game).** The game's recent daily-visit level and
14-day mean; log-growth slopes over 14 and 7 days and their acceleration;
total visits; favorites share; average session length; age; active days;
last-day share and the coefficient of variation of active days; four
capped-growth projections of the next 30 days compared with the visits still
needed to reach 100,000; interactions of favorites share with session length
and growth; the game's within-snapshot percentile ranks of level, slope and
favorites share; and seven aggregates over all games by the same creator in
the snapshot — how many games the creator has here, their largest and total
visits, whether the creator already has an established game (25,000+
visits), their average favorites share, their best growth slope, and how
many other games they have.

**Week classification and output policy.** A platform-drift statistic — the
established games' last-3-days versus first-3-days daily visits — separates
the week kinds seen in practice (no-breakout weeks drift about 0.85–0.88,
quiet weeks about 1.0, normal weeks about 1.06–1.13, viral weeks 1.23+).
At drift 0.95 or below the answer is an empty list. Otherwise, if the ten
best candidates' probabilities sum to under 0.8 the week is also answered
empty (insurance against near-dead weeks the drift statistic misreads).
Viral weeks (drift at least 1.13) list up to 10 games at probability 0.08 or
more; quiet weeks (drift at most 1.08) list up to 5 at 0.18 or more; normal
weeks list up to 6 at 0.28 or more. Shorter, stricter lists in quieter weeks
because every extra pick dilutes the score, and an empty list is the only
way to score on a no-breakout week.

**Validation.** Leave-one-snapshot-out cross-validation on the 12 practice
snapshots: mean score 0.73 (0.68–0.73 across three bagging seeds), with
12/12 weeks at the 0.2 bar, 12/12 at 0.4 and 10/12 at 0.6 for the shipped
seed, and all three no-breakout weeks answered empty. The program passes
the kit checker on all 13 public examples (including the sponsor example,
answered exactly), runs in about 0.25 s on the largest snapshot, and
produces byte-identical output across runs.

## Final validation

Before submission the shipped program was re-validated end to end. The kit
checker accepted its answers on all 13 public examples (the sponsor example
ex1 was answered exactly ["g114"], scoring 1.0000; every practice snapshot
cleared its 0.4 bar). Determinism was re-verified by running the program
twice on the largest practice snapshot and confirming the two outputs are
byte-identical. The honest generalization estimate for the final model is
the leave-one-snapshot-out cross-validation over the 12 practice snapshots:
mean score 0.728, with bar passes of 12/12 weeks at the 0.2 bar, 12/12 at
0.4 and 10/12 at 0.6.
