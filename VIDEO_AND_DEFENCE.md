# Video script and defence notes

Replace every [bracket] with what you actually see after training.

## Video script (read while showing each screen)
1. **Intro.** "Hello, I am [name]. This project analyses the Paris 2024 Olympics and predicts whether an athlete wins a medal."
2. **Filters.** Pick Algeria. "These filters update the analytics tabs. The medal checkboxes affect the medal charts."
3. **Overview.** "Here are the key indicators, the medal distribution and the top ten."
4. **Global.** Click into a continent on the sunburst. "The map shows medals by country, and this chart goes from continent to country to sport."
5. **Athletes.** Search a name. "The card shows the profile. Below are age and gender distributions."
6. **Schedule.** Pick a day. "Each bar is a session. The map shows the venues."
7. **AI tab.** Predict, then change one input and predict again. "The model gives a probability, and the bars show which values moved it." Click a feedback button.
8. **W&B.** Show the dataset artifact, baselines, sweep, loss curves, model in the registry, then the inference run.
9. **Close.** "Test ROC-AUC is [value]. The main limitation is that the data covers a single Games."

## Questions you may be asked
- **Why predict medals?** It is a clear yes/no target and every input is known beforehand.
- **What is data leakage?** Using information that is only available after the result. Medal counts are not used as features.
- **Why a grouped split?** Teammates win together. Splitting them would let the model see the answer.
- **Why not judge by accuracy?** Most athletes win nothing, so always saying "no medal" already scores high.
- **What is ROC-AUC?** The chance that the model ranks a random medallist above a random non-medallist. 0.5 is guessing.
- **What is calibration?** Making a predicted 30% correspond to about 30% medallists.
- **What is a sweep?** Automatic trials of hyperparameters; Bayesian search uses earlier trials to pick the next.
- **What is drift?** Inputs or predictions in the app moving away from what the model was trained on.
