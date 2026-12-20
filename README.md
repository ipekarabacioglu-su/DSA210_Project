# DSA210 Project — Personal Letterboxd Taste Analysis & Watchlist Grader

[![Interactive Presentation](https://img.shields.io/badge/Live%20Presentation-Open%20Interactive%20Dashboard-00E054?style=for-the-badge&logo=letterboxd&logoColor=white)](https://ipekarabacioglu-su.github.io/DSA210_Project/)
![Python](https://img.shields.io/badge/Python-3.x-40BCF4?style=for-the-badge&logo=python&logoColor=white)
![Status](https://img.shields.io/badge/Hypotheses%20Significant-6%20%2F%206-FF8000?style=for-the-badge)

### **[→ Launch the Interactive Presentation & Watchlist Simulator](https://ipekarabacioglu-su.github.io/DSA210_Project/)**

An end-to-end personal data science project that enriches my **Letterboxd watch history (174 rated films)** and **80-movie watchlist** using the **OMDb API**, statistically verifies what drives my movie ratings via permutation tests, and builds a validated **5-feature Personal Taste Model** to grade and prioritize my unwatched watchlist.

---

## Project Highlights

- **Generous but consistent rater:** Mean rating **8.66 / 10** vs. IMDb's **7.27 / 10** (`+1.39` bias), with strong alignment (**r = 0.523**, *p* = 0.0001).
- **6 / 6 statistically significant hypotheses** (10,000-iteration permutation tests, $\alpha = 0.05$):
  - **Animation** (`+1.45`, *p* = 0.0001) & **Japan** (`+1.10`, *p* = 0.0313) score dramatically higher; **Romance** (`-1.85`, *p* = 0.0001) scores dramatically lower.
  - **Long epics (>150 min)** average **9.46** vs. **8.15** for standard films (*p* = 0.0068), and **pre-2010 films** outperform **2020s releases** (`+0.92`, *p* = 0.0151).
- **Validated Watchlist Grader:** Combining all 5 proven signals improved rating correlation from **r = 0.523 → 0.617** and ranked **76 / 80** matched watchlist films into **S / A / B / C** tiers (top picks: *Princess Mononoke* `9.38` & *The Green Mile* `9.33`).

---

## Preview Visuals *(Full interactive charts, weight tuner & 76-movie explorer in the live link above)*

![Genre Taste Profile](charts/2_genre_profile.png)
![Top 10 Watchlist Recommendations and Grade Distribution](charts/5_watchlist_results.png)

---

## Repository Structure

```text
DSA210_Project/
├── main.py          # OMDb enrichment, EDA, permutation tests, model validation & chart generation
├── index.html       # Interactive GitHub Pages presentation (live simulator + 76-movie explorer)
├── charts/          # 5 generated analysis & output figures
├── .gitignore       # Excludes .env, personal CSVs, .venv, IDE files
└── README.md        # Project landing card
```

## How to Run Locally

```bash
# 1. Install dependencies
python -m pip install pandas numpy matplotlib python-dotenv

# 2. Add your free OMDb API key (https://www.omdbapi.com/apikey.aspx)
echo OMDB_API_KEY=your_api_key_here > .env

# 3. Export ratings.csv & watchlist.csv from Letterboxd Settings -> Data, then run:
python main.py
```
