# Project Story: Football Action Valuation — Markov xT, VAEP & Pass Risk-Reward Engine

> **Bilingual Engineering & Tactical Case Study (English + العربية)**  
> **Live Web App:** [mostafasaad91.github.io/football-vaep-xt-action-valuation](https://mostafasaad91.github.io/football-vaep-xt-action-valuation/)

---

## English Edition — How We Valued 543,651 Real Football Actions Without Leakage

### 1. The Football Problem: Why `xG` Alone Misses 99.3% of the Match
In `149` official StatsBomb Open Data matches (**FIFA World Cup 2022**, **UEFA Euro 2024**, and **Bayer Leverkusen's Invincible 2023/24 Bundesliga campaign**), there are **`543,651` raw events**, of which only **`3,750`** are shots (`0.69%`). Deep playmakers like **Toni Kroos**, line-breaking wingers like **Lamine Yamal** and **Raphinha**, and progressive ball carriers like **Jérémy Doku** dictate matches almost entirely through passes and carries that never appear in a shot table.

To give coaches and recruitment analysts a complete mathematical lens over **every on-ball action**, we engineered a unified three-model valuation pipeline:

### 2. Model 1 — Exact 12×8 Markov Chain Expected Threat (`xT`)
Instead of importing a pre-baked static grid, we solved the exact **Bellman Value Iteration** equation directly on **`291,907` real passes and carries** across `96` pitch zones (`12×8`):

$$V_{k+1}(z) = s(z) \cdot g(z) + m(z) \sum_{z'=1}^{96} T(z \to z') \, V_k(z')$$

- Converged smoothly in **`30` iterations** from `min_zone_xt = 0.0034` (own corner) to `max_zone_xt = 0.1840` (central 6-yard box).
- Decomposed every player's threat into **Pass `xT/90`** vs **Carry `xT/90`**:
  - **Raphinha (Brazil):** `0.603 xT/90` (`0.422` Pass + `0.180` Carry)
  - **Lamine Yamal (Spain):** `0.549 xT/90` (`0.249` Pass + `0.300` Carry — elite ball carrier)
  - **Toni Kroos (Germany):** `0.510 xT/90` (`0.454` Pass + `0.056` Carry — pure passing metronome)
  - **Jérémy Doku (Belgium):** `0.461 xT/90` (`0.174` Pass + `0.287` Carry)

### 3. Model 2 — Zero-Leakage Match-Grouped VAEP (`Decroos et al., KDD 2019`)
Expected Threat only values completed passes and carries — it cannot value tackles, interceptions, dribbles, shots, or the *defensive risk* of losing possession in your own half. We implemented **VAEP** over **`337,949` on-ball actions**:
- **Zero-Leakage Guardrail:** Strict `GroupShuffleSplit(match_id)` (`104` Train / `22` Val / `23` Test matches) so no two actions from the same match ever cross splits.
- **Dead-Ball & Post-Goal State Reset:** A subtle real-world bug in naive VAEP implementations is allowing a kickoff or goal-kick taker to inherit the opponent's post-goal `P(Score)` as massive fake `vaep_def`. Enforcing exact dead-ball / post-goal baseline resets eliminated that artifact completely.
- **Verified Held-Out Accuracy:** LightGBM achieved **`0.7839` Test ROC-AUC** (`95% CI [0.7642, 0.8034]`, `PR-AUC 0.2097`, `Brier 0.00916`) on `P(Score)`, beating Logistic Regression (`0.7744`) and Naive (`0.5000`).
- **Authentic World-Class Leaderboard:** **Lionel Messi** led all `358` eligible players (`270+ min`) at **`1.054 VAEP/90`** (`0.389 xT/90`), joined in the Top 10 by **Bruno Fernandes (`0.701`)**, **Salem Al Dawsari (`0.692`)**, **Ferran Torres (`0.656`)**, and **Kylian Mbappé (`0.618` across 1,110 mins)**. At team level, **Invincible Bayer Leverkusen** topped the world at **`3.025 VAEP/match`** across `34` matches.

### 4. Model 3 — Expected Pass Completion (`xPass`) & Risk-Reward Matrix
Completion percentage (`Pass %`) punishes creative risk-takers and flatters sideways recyclers. Our match-grouped LightGBM `xPass` model over **`161,617` passes** (`83.56%` overall completion) reached **`0.9308` Test ROC-AUC** (`95% CI [0.9267, 0.9345]`, `Brier 0.0720`), allowing scouts to plot **Pass Difficulty (`1 − xPass`)** vs **Threat Added (`xT / 100 passes`)** colored by **Pass Completion Over Expected (`PCOE / 100`)**.

---

## النسخة العربية — قصة بناء محرك تقييم كل لمسة في كرة القدم (Markov xT + VAEP + xPass)

### ١. المشكلة التحليلية: لماذا لا يكفي نموذج الأهداف المتوقعة (`xG`) وحده؟
في **149 مباراة رسمية** من بيانات **StatsBomb Open Data** (كأس العالم 2022، يورو 2024، وموسم باير ليفركوزن التاريخي اللاهزيمة 2023/2024)، لدينا **543,651 حدثاً حقيقياً** داخل الملعب — التسديدات لا تمثل منها سوى **3,750 تسديدة فقط (أقل من 0.7%)**!  
لو قيّمنا اللاعبين بالأهداف المتوقعة (`xG`) فقط، سنكون عميان عن **99.3% من المباراة**: التمريرات الكاسرة للخطوط من **توني كروس**، الانطلاقات بالكرة من **لامين يامال** و**جيريمي دوكو**، والقرارات الحاسمة من **ليونيل ميسي** و**برونو فيرنانديز** و**سالم الدوسري**.

### ٢. ثلاثة نماذج رياضية متكاملة بدون أي تسرب بيانات (Zero Leakage)
1. **سلسلة ماركوف للتهديد المتوقع (`12×8 Markov Chain xT`):** حل معادلة بيلمان التكرارية من الصفر على **291,907 تمريرة وانطلاقة بالكرة** (تقارب في 30 دورة من `0.0034` إلى `0.1840` داخل منطقة الست ياردات) مع فصل تهديد التمرير (`Pass xT/90`) عن تهديد الجري بالكرة (`Carry xT/90`).
2. **نموذج `VAEP` لتقييم كل لمسة هجومياً ودفاعياً:** تدريب نماذج `LightGBM` بتقسيم صارم حسب رقم المباراة (`GroupShuffleSplit(match_id)`) مع تطبيق قاعدة إعادة تصفير الحالة بعد الأهداف وركلات البداية حتى لا يأخذ لاعب ركلة البداية قيمة دفاعية وهمية. حقق النموذج **0.7839 Test ROC-AUC** وتصدّر **ليونيل ميسي** الترتيب العالمي (**1.054 VAEP/90**)، وحلّ **برونو فيرنانديز (0.701)** و**سالم الدوسري (0.692)** و**كيليان مبابي (0.618)** ضمن أفضل 10 لاعبين، وتصدّر **باير ليفركوزن** الأندية والمنتخبات (**3.025 VAEP/مباراة**).
3. **نموذج صعوبة التمرير (`xPass`) ومصفوفة المخاطرة والعائد:** تدريب نموذج `LightGBM` على **161,617 تمريرة حقيقية** بدقة **0.9308 Test ROC-AUC** (`Brier 0.0720`) للتمييز بين التمريرات الآمنة والتمريرات الصعبة عالية الخطورة (`PCOE/100` مقابل `xT/100 Passes`).

### ٣. مخرجات جاهزة للأندية (10 رسوم AMOLED + تطبيق ويب تفاعلي لايف)
المشروع يخرج بـ **10 رسوم AMOLED سوداء (`#000000`)** تغطي كل أبعاد البيانات (المراكز، ارتفاع التمريرة والضغط، اقتصاديات أنواع اللمسات، ومقارنة البطولات الثلاث) بالإضافة إلى تطبيق ويب تفاعلي لايف يمكنك فيه الضغط على أي منطقتين في الملعب لحساب `ΔxT` فوراً واستكشاف كل اللاعبين الـ 358.
