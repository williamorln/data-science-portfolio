# Data science portfolio

William Orlando, Information Systems student at Universitas Indonesia.

This page collects the data science work I did in national competitions in 2026 with two teammates, [Owen Viriya](https://github.com/owenviriya) and [Alfredo Harsono](https://github.com/zalfredz), as team TUKANGDATA. For each project it says what we built, how we checked it, where it falls short, and what my part was.

| Project | Competition | Result | Code |
|---|---|---|---|
| [Public complaint classification](#public-complaint-classification) | ACTION 2026, Universitas Negeri Surabaya | 1st of 83 teams | [repo](https://github.com/tukangdata-lomba/action-2026-data-mining) |
| [Cinema ticket forecasting](#cinema-ticket-forecasting) | JOINTS × INSPIRE 2026, Universitas Gadjah Mada | 1st of 165 teams | [repo](https://github.com/tukangdata-lomba/joints-x-inspire-2026) |
| [Stock market volatility warning](#stock-market-volatility-warning) | INCEPTION 2026, UPN "Veteran" Jawa Timur | 1st of 55 teams | [repo](https://github.com/tukangdata-lomba/inception-2026) |
| [Electric vehicle charging demand](#electric-vehicle-charging-demand) | ISFEST 2026, Universitas Multimedia Nusantara | 2nd place | [repo](https://github.com/tukangdata-lomba/isfest-2026-datcom) |
| [Bird sound recognition](#bird-sound-recognition) | Schematics NPC 2026, Institut Teknologi Sepuluh Nopember | 3rd place | [repo](https://github.com/tukangdata-lomba/npc-2026) |
| [Experiment review](#experiment-review) | Datavidia 11.0, Institut Teknologi Bandung | Not placed | private |

The code lives in the team's repositories. The organisers own the competition data, so it is not shared here or there.

## Public complaint classification

**Problem.** Label 34,687 social media comments about local government. For each of 9 public services, a comment is positive, negative, neutral, or not relevant.

**What we built.** Sailor2 language models (1B and 3B) fine-tuned with LoRA. Each comment is read together with the post's caption and other comments on the same post, because a short comment often makes no sense alone.

**How we checked it.** Five folds of whole posts. Comments on one post tend to share labels, so a random split would leak the answer.

| Model | Cross-validated macro-F1 |
|---|---|
| TF-IDF with logistic regression | 0.490 |
| Sailor2 1B | 0.706 |
| Sailor2 1B and 3B, final | 0.734 |

The final entry scored 0.758 on the private test set.

**Where it falls short.** Neutral comments are rare, and the model handles them worst (F1 0.459). The final blend is no better than the 3B model alone in cross-validation.

**My part.** First author of the technical report for the first round, and presenter at the final.

![F1 per service and class](https://raw.githubusercontent.com/tukangdata-lomba/action-2026-data-mining/main/assets/f1_per_pillar_class.png)

## Cinema ticket forecasting

**Problem.** Forecast a film's daily ticket sales for days 4 to 10 from its first three days, for each group of cinemas.

**What we built.** TabICLv2, a pretrained tabular model, with calendar features. It predicts sales relative to the first three days, not the raw ticket count.

**How we checked it.** Five folds grouped by film, 50,971 held-out predictions. The error is MASE, where lower is better.

| Model | MASE |
|---|---|
| Naive forecast | 0.732 |
| LightGBM | 0.377 |
| TabICLv2 with calendar features, final | 0.337 |

We also found days when the ticketing system had failed to record sales. We marked them as missing, so the model did not learn that those cinemas were empty.

**Where it falls short.** The training data has no Lebaran holiday, so that week relies on outside information about earlier years. Some constants were adjusted using leaderboard feedback, which the organisers allowed if documented.

**My part.** Presented the problem, the metric, and the method at the final.

![Error by fold and forecast day](https://raw.githubusercontent.com/tukangdata-lomba/joints-x-inspire-2026/main/assets/oof_by_fold_horizon.png)

## Stock market volatility warning

**Problem.** Predict how much Indonesia's main stock index will move over the next five days, and give a reason for each warning.

**What we built.** LightGBM with linear leaves, SHAP explanations, and four warning levels.

**How we checked it.** Walk-forward testing with 2,338 daily forecasts from 2016 to 2024.

| Model | RMSE (×10⁻³) |
|---|---|
| Naive forecast | 5.263 |
| HAR, a standard volatility model | 4.345 |
| Ridge regression | 4.279 |
| LightGBM, final | 3.890 |

Three economic variables carried dates earlier than their public release, so we shifted them to their actual release dates. We also altered future prices on purpose and confirmed that features for earlier dates did not change.

**Where it falls short.** In the calm 2023–2024 period, ridge regression and EWMA were slightly more accurate, though the difference was not significant. The gain comes from turbulent markets.

**My part.** Worked in the team of three.

![Error by market condition](https://raw.githubusercontent.com/tukangdata-lomba/inception-2026/main/assets/12b_regime_rmse.png)

## Electric vehicle charging demand

**Problem.** Predict how busy 150 charging stations will be every half hour, from 1.05 million readings.

**What we built.** A formula of station, weekly, weather, and season effects, estimated from the data.

**How we checked it.** A 14-day holdout, compared with a tuned LightGBM.

| Model | Holdout RMSE |
|---|---|
| Random forest | 0.0761 |
| LightGBM, tuned | 0.0695 |
| Demand formula, final | 0.0677 |

**Where it falls short.** We found the demand pattern while exploring the training data, so the holdout is not a clean test. In a stricter check that learned everything from past data only, LightGBM won. The notebook reports both results.

**My part.** Worked in the team of three.

![Holdout predictions](https://raw.githubusercontent.com/tukangdata-lomba/isfest-2026-datcom/main/assets/holdout_actual_vs_predicted.png)

## Bird sound recognition

**Problem.** Recognise three bird species in 814 clips, and reject every other sound as unknown. The training data had no unknown examples and came from only 15 recordings.

**What we built.** Pretrained audio models, a distance score for unknown sounds, and four rounds of training on the unlabelled test audio.

**How we checked it.** Folds of whole recordings, because the test clips came from new recordings.

**Result.** 0.844 macro-F1 on the private test set.

**Where it falls short.** We could not tell from the training data whether 88 clips were a known species or a close relative, so we submitted both readings. One scored 0.844 and the other 0.727. The class mix was also measured from leaderboard feedback.

**My part.** First author of the report, and presenter at the final.

![Pipeline](https://raw.githubusercontent.com/tukangdata-lomba/npc-2026/main/assets/pipeline.png)

## Experiment review

**Problem.** Datavidia 11.0 had four tasks in November and December. I worked on three: grouping disaster photos without labels, working out hidden cipher rules from a few examples, and outlining objects in damaged images.

**My part.** I used an AI coding agent to test the team's modelling ideas on my laptop. We wrote down each test and its pass rule before running it, repeated gains over several seeds, and dropped ideas that did not hold up.

**Where it falls short.** We did not place. The repositories are private.

## Other projects

- [PRABU Assistant](https://github.com/williamorln/prabu-ai-assistant): customer-service prototype for a footwear brand, with scripted tests for what a reply must and must never say. Not deployed.
- [SCELE Notifier](https://github.com/williamorln/Scele-Notifier-Automation): Telegram bot that reports new assignments and forum posts from my faculty's learning site.
