# Oyuncular bulmaca oyununu nerede bırakıyor?

**Ne işe yarar?** Bir bulmaca oyununda ekip, oyuncuların hangi bölümde oyunu bıraktığını ve önce neyi düzeltmesi gerektiğini bilmek ister. Bu proje, gerçek bir oyunun 10.810 oyuncusunun 1,7 milyon denemesinde bu soruyu yanıtlıyor ve sonucu test edilebilir bir ürün kararına çeviriyor. (Dosyanın tamamında 13.589 oyuncu ve 2,1 milyon deneme var; geri dönüp dönmediği bilinmeyen 2.773 oyuncu ile ana bölümleri hiç oynamayan 6 oyuncu çıkarıldı.)

**Kısaca sonuç:** Oyuncular 14–20. bölümlerde oyunu, çevredeki bölümlere göre 1,75 kat hızlı bırakıyor. Öneri, 14, 18 ve 19. bölümlerde iki kayıptan sonra birkaç ek hamle vermeyi A/B testiyle denemektir.

**Interactive dashboard:** [setosfk.github.io/projects/puzzle-level-retention](https://setosfk.github.io/projects/puzzle-level-retention/)

![Map of the eight findings](docs/dashboard.jpg)

## Results

| Question | Answer |
|---|---|
| Which levels lose too many players? | Levels 14–20: 0.60% quit per level against 0.34% on the seven levels either side. Ratio 1.75 (95% interval 1.53–2.00). An algorithm that saw four fifths of the players picked this window in 5 of 5 folds. |
| Do losing streaks drive players away? | The raw table says the opposite, because long streaks need long play (immortal time bias). At the same point of a player's life, 3–5 losses in a row go with 2.6 times the odds of quitting after a win (2.25–3.02). |
| Are there player types? | Four of six clustering methods, consensus clustering among them, found stable groups. None was linked to loss once pass rate and pace were known. |
| Who will leave? | Hard to tell early: AUC 0.56 after 30 attempts, 0.81 after four days, of which silence alone gives 0.78. |
| Does help after three losses keep players? | No measurable effect: −0.6 points (−4.8 to +3.6), doubly robust, observational. |

**Test to run:** extra moves after the second loss on levels 14, 18 and 19. The first measure is quitting inside levels 14–20 (1,597 players per group); the deciding measure is loss in the following week (10,984 per group), both at 80% power.

## Second game: Flood-It!

Would extra moves for everyone help? Google's public Firebase sample of Flood-It! holds what looks like a randomised experiment (it is undocumented, so this is inferred from group sizes and backgrounds).

| Question | Answer |
|---|---|
| Do more extra moves at the start bring players back? | No measurable effect. Return on days 1–7: 31.7% with 5 moves, 30.1% with 10, 28.4% with 20 (1,899 new Android players, p = 0.21). Effects under about 7 points could be missed. |
| Does ad frequency matter? | No measurable effect (2,632 players, p = 0.82). |
| Can day one tell who will not return? | Partly: AUC 0.72 (0.69–0.76) on 1,145 later players, against 0.68 from the number of games alone. Boosted trees did no better than logistic regression. |
| Are there player types? | Four stable groups (0.83, against 0.13 on shapeless data), but they add almost nothing once the amount of play is known. Grouping players by how their play changed from day to day was also considered; the groups were not stable (0.57), so they were not used. |

Plan, SQL and code are in `floodit/`. Save the result of `players.sql` as a CSV, then run `python experiment.py` and `python players.py players.csv` inside `floodit/`.

## How it was tested

- **Order of play comes from behaviour.** Level numbers are not the order: 116 is played between 60 and 61. Trusting the numbers creates false "walls" at 116, 170 and 178.
- **Survival analysis.** Quit rate per level reached, with players still active at the end treated as censored and small levels shrunk by empirical Bayes.
- **Rules first.** `PROTOCOL.md` defines what "works" means for the 32 methods. It was written before the comparison, and says what had already been seen. Every method is reported, including those that failed.

## Run

```
pip install -r requirements.txt
python analyze.py DATA_DIR results/results.json
python depth.py DATA_DIR results/depth.json
python model.py DATA_DIR results/model.json
python compare.py DATA_DIR results
(cd floodit && python experiment.py && python players.py players.csv)  # players.csv is the result of players.sql in BigQuery
python page/build_page.py
python test_analyze.py && python test_depth.py
```

The tests run on simulated players with known effects and need no data.

## Data and limits

"Prediction of user loss in mobile games", uploaded to Kaggle by ManVictor. The source states no licence, so the data are not included; the MIT licence covers the code only. Download the CSV files yourself and pass their folder as `DATA_DIR`.

The file holds only players who logged in on at least two days, over four days of February 2020, from one unnamed game. The results are observational: the cause of the quits is unknown until the test is run.
