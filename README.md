# Central-midfielder recruitment screen: Ligue 1 2015/16

A small, reproducible example of a data-led recruitment workflow, built on
[StatsBomb open data](https://github.com/statsbomb/open-data) for the full 2015/16 Ligue 1 season
(377 of 380 matches, 1.36M events).

The question: *a club needs a progressive box-to-box central midfielder. Which players should the scouts
watch first, and how far can the numbers be trusted?*

| Step | What it does | Where |
|---|---|---|
| 1. Data | Flattens raw event JSON into one table, computes minutes played and position per match, loads everything into DuckDB, runs data-quality checks | `src/build_dataset.py` |
| 2. Action value | Fits an **expected threat (xT)** grid on the season's own passes, carries and shots, and credits each successful pass or carry with the xT it adds | `src/analysis.py` |
| 3. Player profile | Per-90 profile for every player with ≥900 minutes in central midfield; defensive volumes **possession-adjusted** | `src/analysis.py` |
| 4. Stability | Split-half reliability of every metric: which numbers are signal, which are noise | `src/analysis.py` |
| 5. Regression to the mean | Shrinks each rate toward the position average, in proportion to how reliable that metric is at the player's minutes | `src/analysis.py` |
| 6. Long list → short list | Weighted profile score for the target role | `src/analysis.py` |
| 7. Role clustering | k-means on the profile, with bootstrap stability | `src/analysis.py` |
| 8. Similarity | Closest statistical profiles to a reference player | `src/analysis.py` |

## Data quality first

Before any analysis the build checks that event goals reproduce every final score, every match has 22
starters, minutes are within 0–100, and there are no duplicate events or passes without an end location.
It fails if any check fails. The first run caught a real issue: the event files and the match list spell
some club names differently ("Caen" vs "Stade Malherbe Caen"), so matches are now joined on team ID, not
name. All checks pass (`results/dq_report.csv`).

## Findings

**Expected threat.** The value of the ball by zone, fitted on this league. It rises sharply only in and
around the box, so xT mostly rewards passes and carries into dangerous areas, not sideways circulation.

![xT grid](results/fig1_xt_grid.png)

**Not every metric deserves the same trust.** Each player's matches are split into odd and even halves,
and the two halves are correlated across players. Pass completion, pressures and progressive actions are
very stable over a season. **Open-play xG (0.63)** and **tackles + interceptions (0.72)** are the noisiest,
so a midfielder's goal threat over one season should be read with caution.

![Metric stability](results/fig2_metric_stability.png)

**Short list.** The profile score weights xT, progression, chance creation, goal threat and possession-adjusted
defending. The weights are a scouting decision and would be set with the department. The top of the
list (Verratti, Darder, Ferri, Matuidi, Tolisso) is a sensible sanity check. At a 900-minute floor,
regression to the mean moves ranks by at most four places; with a lower floor it would matter much more.

![Short list](results/fig3_shortlist.png)

**Roles.** Five clusters are clearly readable: a small group of all-round *progressive creators*,
*progressive passers*, *ball carriers*, *ball winners*, and a large *low-volume* group. But the separation is
weak (silhouette 0.19–0.26 for k = 2–6; bootstrap adjusted Rand index 0.61 on average, 0.39 at the 5th
percentile). Midfield roles overlap, so the clusters are a way to filter and talk about players, not
fixed labels.

![Roles](results/fig4_role_clusters.png)

**Similarity needs a scout.** The closest profile to Blaise Matuidi is Sergi Darder (cosine similarity
0.66). Darder matches him on chance creation but not on defensive work. With 8 of 11 metrics on the
ball, the similarity is driven by attacking output. In a real search the metric set and weights would follow
what the coach wants from the player, and the scouts would check the result on video.

![Similarity](results/fig5_similarity.png)

## Limitations and next steps

- **One league, one season.** A real screen needs league-strength adjustment across the leagues the
  department covers. That is impossible with a single league.
- **Positions** come from the position recorded on each player's events. A few full-backs who played some
  matches in midfield (e.g. Isla) enter the pool, so a production version would use lineup data and
  minutes by role.
- **Possession adjustment** uses pass share as a proxy for possession.
- **No physical data.** Tracking data (e.g. SkillCorner) would add running and speed profiles to the dossier.
- **No age or contract data**, so there is no projection or market filter. The next step would be joining a
  market source and adding an ageing curve for player projection.
- xT here is the simple zone-based model (Karun Singh, 2019). Possession-value models such as OBV also
  value defensive and failed actions.

## Run it

```bash
pip install -r requirements.txt
# download the data (about 1.1 GB)
mkdir -p data/raw/events
curl -s -o data/raw/matches_7_27.json https://raw.githubusercontent.com/statsbomb/open-data/master/data/matches/7/27.json
python -c "import json;[print(m['match_id']) for m in json.load(open('data/raw/matches_7_27.json'))]" \
  | xargs -P 16 -I{} curl -s -o data/raw/events/{}.json https://raw.githubusercontent.com/statsbomb/open-data/master/data/events/{}.json
python src/build_dataset.py data/raw data/processed
python src/analysis.py data/processed results "Matuidi"   # any player name works as the target
python src/figures.py results
```

Everything runs in under a minute on a laptop. The processed data is also written to
`data/processed/ligue1_2015_16.duckdb`, so it can be queried with SQL.

Data: StatsBomb open data, used under its [user agreement](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf).
