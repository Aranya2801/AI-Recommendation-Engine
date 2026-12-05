# AI Recommendation Engine

A benchmark of eight top-N recommenders on MovieLens-1M. I wrote it to answer
a question I kept running into while reading recommender papers: when a
neural model "beats the baselines", is it the model, the tuning, or the
evaluation protocol? The repo also has a small FastAPI service that serves the best
non-sequential model with explanations and an adjustable diversity knob.

Everything runs on a CPU, and every number below comes from the files in
`results/`, produced by the scripts in this repo.

![Model ranking under sampled vs. full evaluation](results/figures/sampled_vs_full.png)

## Questions

1. Do NeuMF and BPR-MF beat simple, well-tuned baselines (ItemKNN, EASE, iALS)
   when every model gets the same tuning budget?
2. Does the sampled protocol from the NCF paper (rank the held-out item against
   99 random negatives) give the same model ranking as ranking the whole catalog?
3. How much does the order of a user's history matter on this dataset, and is
   that order real or an artifact of how MovieLens timestamps work?
4. How much accuracy does it cost to make the lists more diverse?

## Setup

The data is MovieLens-1M: 6,040 users, 3,706 movies, 1,000,209 ratings. Every
rating counts as a positive interaction (the usual implicit-feedback setup in
NCF, SASRec and most follow-ups).

The split is leave-one-out by time. For each user the last interaction is the
test item, the second to last is the validation item, the rest is training
data. Hyperparameters are picked on validation NDCG@10; the chosen config is
then retrained on train + validation and evaluated once on test. For the
neural models the number of epochs is part of the tuned config (validation
NDCG is logged every few epochs), so the test set is never used for early
stopping.

The main metrics rank the test item against *all* items the
user has not interacted with. For question 2 the same trained models are also
scored with the sampled protocol, using 99, 499 and 999 random unseen items
per user. Ties in scores are split evenly (expected rank under random
tie-breaking), which matters for popularity-style models. I also report
catalog coverage, novelty (mean self-information) and intra-list diversity
over genres.

Each model gets a small grid of roughly the same size, listed in
[`configs/ml1m.toml`](configs/ml1m.toml). Stochastic models are run with 3
seeds on the test split (SASRec with 1, because one run takes about 40
minutes on CPU).

| Model | What it is | Reference |
|---|---|---|
| Pop | most popular items | |
| ItemKNN | item-item cosine CF with shrinkage | Sarwar et al. 2001 |
| EASE | linear item-item autoencoder, closed form | Steck 2019 |
| iALS | implicit ALS with confidence weights | Hu et al. 2008 |
| BPR-MF | matrix factorization, pairwise BPR loss | Rendle et al. 2009 |
| NeuMF | GMF + MLP, pointwise loss, 4 negatives | He et al. 2017 |
| Markov | count-based "what comes after your last items" | in the spirit of FPMC, Rendle et al. 2010 |
| SASRec | causal self-attention over the history | Kang & McAuley 2018 |

All eight are implemented from scratch in [`recengine/models`](recengine/models)
(numpy/scipy for the classic ones, PyTorch for BPR-MF, NeuMF and SASRec).

## Results

Test split, full ranking unless the column says "sampled" (100 candidates).
Mean ± std over seeds where there is more than one.

| Model | HR@10 | NDCG@10 | MRR | sampled HR@10 | Coverage@10 | Novelty@10 | fit time |
|---|---|---|---|---|---|---|---|
| Pop | 0.0364 | 0.0179 | 0.0199 | 0.4579 | 0.054 | 1.28 | <1 s |
| BPR-MF | 0.0724 ± 0.0018 | 0.0356 ± 0.0019 | 0.0355 | 0.6387 | 0.699 | 3.03 | 3 min |
| ItemKNN | 0.0803 | 0.0398 | 0.0390 | 0.6717 | 0.384 | 2.34 | 2 s |
| NeuMF | 0.0858 ± 0.0005 | 0.0420 ± 0.0012 | 0.0408 | 0.6929 | 0.536 | 2.58 | 2 min |
| iALS | 0.0970 ± 0.0009 | 0.0490 ± 0.0008 | 0.0468 | 0.6569 | 0.458 | 2.83 | 3.5 min |
| EASE | 0.1091 | 0.0538 | 0.0500 | 0.6859 | 0.380 | 2.33 | 6 s |
| SASRec | 0.2387 | 0.1301 | 0.1140 | 0.8280 | 0.598 | 3.12 | 40 min |
| Markov | 0.2459 | 0.1431 | 0.1242 | 0.7276 | 0.651 | 3.10 | <1 s |

Per-user NDCG@10 compared with paired Wilcoxon signed-rank tests (6,040
users), full table in [`results/summary.md`](results/summary.md).

### 1. Tuned simple baselines beat NeuMF and BPR-MF

Among the models that ignore order, EASE is the most accurate, and it is a
single matrix inverse that fits in 6 seconds. iALS is close behind and the
gap between the two is not significant (p = 0.2). NeuMF is significantly
worse than EASE (p = 0.002) and also below iALS, and BPR-MF is below
ItemKNN. This lines up with Dacrema et al. (2019) and Rendle et al. (2020,
2022): on this kind of data a carefully tuned linear model or iALS is hard to
beat, and the reported wins of neural CF partly came from weak baselines.

### 2. The sampled protocol changes the conclusion

With 100 candidates per user, NeuMF moves above iALS (sampled HR@10 0.693 vs.
0.657) and even edges past EASE on sampled HR@10 (0.693 vs. 0.686), which is
the metric the NCF paper reported. Under full ranking NeuMF is behind both.
So with the original protocol you would conclude that NeuMF is the best
non-sequential model here, and with the full catalog you would conclude it is
not.

The same thing happens at the top of the table. With 100 candidates SASRec
is clearly first (sampled HR@10 0.828 vs. 0.728 for Markov), and 0.828 is
very close to the 0.8245 the SASRec paper reports for ML-1M, so the
implementation reproduces the paper under the paper's protocol. Under full
ranking, SASRec is second, behind a model that only counts transitions. The
Kendall tau between the full-ranking order and the sampled order is 0.86
with 100 candidates and 0.93 with 500 or 1000 (the SASRec/Markov swap stays
even at 1000).

Sampling also squeezes the differences. EASE has 3x the full-ranking HR@10
of popularity (0.109 vs. 0.036), but only 1.5x with 100 candidates (0.686 vs.
0.458). This is the effect described by Krichene & Rendle (2020): sampled
metrics are not just a scaled version of the full ones, and Hidasi & Czapp
(2023) list sampled evaluation among the common flaws in offline studies.

### 3. Order matters a lot, and a counting baseline gets most of it

The count-based Markov model, which only looks at the last 10 items with a
0.5 decay, reaches NDCG@10 0.143, 2.7x EASE. I added it as a sanity check
after seeing SASRec's first validation numbers, and it turned out to be the
most informative baseline in the repo: most of what a sequential model gains
on ML-1M is available from plain transition counts.

SASRec gets close (NDCG@10 0.130) but stays below Markov on the test split.
The gap is small and only just significant (p = 0.03 over 6,040 users, one
SASRec seed), and SASRec's validation curve was still climbing at 80 epochs,
so I would not claim Markov is better. The safer reading is that a
40-minute transformer and a model with zero training time end up in the
same place on this dataset.

One worry with ML-1M is that the "sequence" is not real. 53% of consecutive
ratings of a user share the same timestamp (people rated movies in bulk), so
the order inside a tie is just the row order of `ratings.dat`, and the order
overall may reflect the rating website more than the order people watched
things in (Woolridge et al. 2021 make this argument). To check the first
part, [`scripts/tie_ablation.py`](scripts/tie_ablation.py) shuffles the order
inside equal timestamps and rebuilds the split:

| Split | Pop | EASE | Markov | SASRec |
|---|---|---|---|---|
| file order | 0.0206 | 0.0524 | 0.1484 | 0.1370 |
| shuffled ties, seed 0 | 0.0217 | 0.0546 | 0.1353 | 0.1362 |
| shuffled ties, seed 1 | 0.0221 | 0.0544 | 0.1348 | |
| shuffled ties, seed 2 | 0.0218 | 0.0532 | 0.1314 | |

(validation NDCG@10; SASRec was run on one shuffle because of its cost).
Markov loses about 10%, EASE does not move, and SASRec barely moves
(0.1370 to 0.1362). So the tie order explains only a small part of the gap to
EASE, but it explains Markov's lead over SASRec: Markov partly learns the row
order of `ratings.dat`, SASRec does not, and on the shuffled split the two
are level. The second part
(order of rating vs. order of watching) can't be tested with this data.
Klenitskiy et al. (2024) run a broader version of this shuffling test on 15
datasets.

### 4. Who gets good recommendations

![NDCG@10 by number of interactions](results/figures/by_activity.png)

Every personalized model is most accurate for users with short histories and gets worse
as histories grow. Users with 400+ ratings get roughly a fifth of the EASE
NDCG of users with fewer than 50. The sequence-aware models degrade the
least, which fits the bulk-rating story: heavy users rated long runs of
movies in one sitting, and those runs are easy to continue.

### 5. Diversity costs little at first

MMR re-ranking (Carbonell & Goldstein 1998) over the top 100 candidates,
with genre cosine as the item similarity
([`scripts/diversity.py`](scripts/diversity.py)):

![MMR on EASE](results/figures/diversity_EASE.png)

On EASE, lambda = 0.7 raises intra-list diversity from 0.653 to 0.746 (+14%)
while NDCG@10 goes from 0.0538 to 0.0535 (-0.6%). Past lambda = 0.6 the
accuracy drop gets steep. The same lambda = 0.7 on the Markov model costs
8.6% NDCG, because its top items are follow-ups of the last few movies and
are not interchangeable with a different-genre item. Genre is a coarse
similarity (18 genres), so these numbers are about genre spread only.

## The API

The service wraps EASE trained on all of ML-1M. EASE was the pick for serving
because it is the best model that does not need the history order (an API
user might not have timestamps), it has no training loop, and its weights
explain themselves: `B[j, i]` is how much having watched `j` raises `i`.

```bash
uvicorn recengine.api:app --port 8000
```

```bash
curl "http://localhost:8000/users/1/recommendations?k=3"
```

```json
{
  "user_id": 1,
  "diversity": 0.0,
  "items": [
    {"movie_id": 364, "title": "Lion King, The (1994)",
     "genres": ["Animation", "Children's", "Musical"], "score": 0.8044,
     "because_you_watched": ["Beauty and the Beast (1991)", "Aladdin (1992)", "Antz (1998)"]},
    {"movie_id": 318, "title": "Shawshank Redemption, The (1994)",
     "genres": ["Drama"], "score": 0.5215,
     "because_you_watched": ["Schindler's List (1993)", "Fargo (1996)", "Saving Private Ryan (1998)"]},
    {"movie_id": 1148, "title": "Wrong Trousers, The (1993)",
     "genres": ["Animation", "Comedy"], "score": 0.508,
     "because_you_watched": ["Close Shave, A (1995)", "Wallace & Gromit: The Best of Aardman Animation (1996)", "Toy Story (1995)"]}
  ]
}
```

Other endpoints: `GET /items/{movie_id}/similar?k=10`, `GET /health`, and
`diversity=0..1` on the recommendations endpoint (it is `1 - lambda` for
MMR). Interactive docs are at `http://localhost:8000/docs`. The first request
loads the data and fits EASE, which takes a few seconds.

There is a `Dockerfile` as well:

```bash
docker build -t recengine .
docker run -p 8000:8000 recengine
```

## Running it

Python 3.11+. On Windows the same commands work in PowerShell.

```bash
pip install -r requirements.txt
python -m pytest                                  # 28 tests, ~5 s, no data needed

python scripts/run_benchmark.py                   # downloads ML-1M, tunes and tests everything
python scripts/run_benchmark.py --models EASE iALS --stage tune   # a subset
python scripts/diversity.py --model EASE
python scripts/tie_ablation.py                    # add --sasrec for the 40 min SASRec run
python scripts/analyze.py                         # tables + figures into results/
```

`run_benchmark.py` appends to `results/tuning.csv` and `results/test_runs.csv`
as it goes and skips configs that are already there, so it can be stopped and
restarted. Delete those two files to start from scratch. The
GroupLens license does not allow redistributing MovieLens, so the data is
downloaded into `data/` and is not part of the repo.

Rough timings with one CPU thread: Pop, ItemKNN, EASE and Markov take a few
minutes in total, the iALS grid about an hour and a half (the 256-factor
configs are slow), BPR-MF and NeuMF tuning about 20 minutes each, and SASRec
about 40 minutes per run.

## Layout

```
recengine/
  data.py          loading, leave-one-out split, genre features
  metrics.py       HR, NDCG, MRR, coverage, novelty, intra-list diversity
  evaluate.py      full-ranking + sampled evaluation
  rerank.py        MMR re-ranking
  api.py           FastAPI service (EASE + explanations + MMR)
  models/          the eight models
scripts/           benchmark, analysis, diversity sweep, tie ablation
configs/ml1m.toml  search spaces
results/           CSVs, per-user metrics (npz), figures, summary.md
tests/             pytest suite on a small synthetic dataset
```

## Limitations

- One dataset. ML-1M is small and dense, and its order signal is unusual
  (see question 3). The ranking of models could well be different on sparser
  data such as Amazon reviews, which is the next thing I want to run.
- The tuning grids are small. For iALS the first grid had the best alpha on
  its lower edge, so I extended it (the best value, alpha = 1, is now inside
  the grid); the other models may have similar blind spots.
- NeuMF is trained without the GMF/MLP pre-training step from the paper.
- SASRec was tuned with a single config and a single seed because of CPU time,
  and its validation curve had not flattened at 80 epochs (0.1350 at epoch
  70, 0.1370 at 80, see `results/figures/learning_curves.png`). Its numbers
  are probably a bit below what it can reach.
- Genre similarity is a weak proxy for how different two movies feel, so the
  diversity results should be read as "genre spread".

## How this repo started

The first version of this repo (June 2026) was only a README for a much
bigger planned platform (web frontend, vector database, LLM re-ranker,
twelve content types). The code for it was never committed. This version
starts over with a smaller project that runs end to end, where every number
can be regenerated. Some of the old ideas, like an LLM re-ranker on top of
EASE candidates and a second dataset, are still on my list.

## References

- Carbonell, J. & Goldstein, J. (1998). The use of MMR, diversity-based reranking for reordering documents and producing summaries. SIGIR.
- Dacrema, M. F., Cremonesi, P. & Jannach, D. (2019). Are we really making much progress? A worrying analysis of recent neural recommendation approaches. RecSys.
- Harper, F. M. & Konstan, J. A. (2015). The MovieLens datasets: History and context. ACM TiiS.
- He, X., Liao, L., Zhang, H., Nie, L., Hu, X. & Chua, T.-S. (2017). Neural collaborative filtering. WWW.
- Hidasi, B. & Czapp, Á. T. (2023). Widespread flaws in offline evaluation of recommender systems. RecSys.
- Hu, Y., Koren, Y. & Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. ICDM.
- Kang, W.-C. & McAuley, J. (2018). Self-attentive sequential recommendation. ICDM.
- Klenitskiy, A., Volodkevich, A., Pembek, A. & Vasilev, A. (2024). Does it look sequential? An analysis of datasets for evaluation of sequential recommendations. RecSys.
- Krichene, W. & Rendle, S. (2020). On sampled metrics for item recommendation. KDD.
- Rendle, S., Freudenthaler, C., Gantner, Z. & Schmidt-Thieme, L. (2009). BPR: Bayesian personalized ranking from implicit feedback. UAI.
- Rendle, S., Freudenthaler, C. & Schmidt-Thieme, L. (2010). Factorizing personalized Markov chains for next-basket recommendation. WWW.
- Rendle, S., Krichene, W., Zhang, L. & Anderson, J. (2020). Neural collaborative filtering vs. matrix factorization revisited. RecSys.
- Rendle, S., Krichene, W., Zhang, L. & Koren, Y. (2022). Revisiting the performance of iALS on item recommendation benchmarks. RecSys.
- Sarwar, B., Karypis, G., Konstan, J. & Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. WWW.
- Steck, H. (2019). Embarrassingly shallow autoencoders for sparse data. WWW.
- Woolridge, D., Wilner, S. & Glick, M. (2021). Sequence or pseudo-sequence? An analysis of sequential recommendation datasets. Perspectives on the Evaluation of Recommender Systems Workshop, RecSys.
- Zhou, T. et al. (2010). Solving the apparent diversity-accuracy dilemma of recommender systems. PNAS.

## License

MIT, see [LICENSE](LICENSE). MovieLens data is under its own GroupLens
license.
