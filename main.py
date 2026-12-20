import csv
import urllib.request
import urllib.parse
import json
import os
import numpy as np
from importlib.metadata import distribution

import pandas as pd

from dotenv import load_dotenv
load_dotenv()
APIKEY = os.getenv("OMDB_API_KEY")

RATINGS_FILE = 'ratings.csv'
WATCHLIST_FILE = 'watchlist.csv'
ENRICHED_FILE = 'enriched.csv'

def load_reviewed_films(rated_array: list):
    with open(RATINGS_FILE, encoding='utf-8-sig')as f:
        for row in csv.DictReader(f):
            rated_array.append(row)

def format_reviewed_films(rated_array: list, name_array: list, year_array: list, ratings_array: list ):
    i = 0
    for row in rated_array:
        i += 1
        name = rated_array[i]['Name']
        name_array.append(name)
        year = rated_array[i]['Year']
        year_array.append(year)
        rating = rated_array[i]['Rating']
        ratings_array.append(rating)

def fetch_enriched_films(rated_array: list):
    fieldnames = [
        'Name', 'Year', 'UserRating',
        'IMDbRating', 'Runtime', 'Genre', 'Country'
    ]
    with open(ENRICHED_FILE, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for film in rated_array:
            param = urllib.parse.urlencode({'t' : film['Name'], 'y': film['Year'], 'apikey': APIKEY})
            url = f"https://www.omdbapi.com/?{param}"
            with urllib.request.urlopen(url) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if data.get('Response') == 'False':
                param = urllib.parse.urlencode({'t': film['Name'], 'apikey': APIKEY})
                url = f"https://www.omdbapi.com/?{param}"
                with urllib.request.urlopen(url) as resp:
                    data = json.loads(resp.read().decode("utf-8"))

            writer.writerow({
                'Name': film['Name'],
                'Year': film['Year'],
                'UserRating': film['Rating'],
                'IMDbRating': data.get('imdbRating'),
                'Runtime': data.get('Runtime'),
                'Genre': data.get('Genre'),
                'Country': data.get('Country'),})

if __name__ == '__main__':
    rated_array: list = []
    load_reviewed_films(rated_array)
    fetch_enriched_films(rated_array)

    df = pd.read_csv(ENRICHED_FILE, encoding='utf-8-sig')
    df['UserRating'] = 2 * pd.to_numeric(df['UserRating'], errors='coerce')
    df['IMDbRating'] = pd.to_numeric(df['IMDbRating'], errors='coerce')
    df = df.dropna(subset=['UserRating', 'IMDbRating'])

    count = len(df)
    user_mean = (df['UserRating']).mean()
    print(f"Mean User Rating: {user_mean}")
    imdb_mean = (df['IMDbRating']).mean()
    print(f"Mean IMDb Rating: {imdb_mean}")
    user_std_dev = (df['UserRating']).std()
    print(f"Standard Deviation: {user_std_dev}")
    user_median = (df['UserRating']).median()
    print(f"Median Rating: {user_median}")
    mean_bias = (df['UserRating'] - df['IMDbRating']).mean()
    print(f"Mean Bias: {mean_bias}")

    distribution = df['UserRating'].value_counts().sort_index()

    for rating, rating_count in distribution.items():
        percentage = rating_count / count * 100
        print(f"Rating: {rating} | Count: {rating_count} | Percentage: {percentage:.2f}%")

    pearson_r = df['UserRating'].corr(df['IMDbRating'], method='pearson')
    print(f"Pearson r: {pearson_r}")
    spearman_r = df['UserRating'].rank().corr(df['IMDbRating'].rank())
    print(f"Spearman r: {spearman_r}")

    df['RatingDiff'] = df['UserRating'] - df['IMDbRating']
    cols = ['Name', 'Year', 'UserRating', 'IMDbRating', 'RatingDiff']
    UserIMDB = df.nlargest(5, 'RatingDiff')[cols].to_string(index=False)
    print(f"\nTop 5 User > IMDb:\n{UserIMDB}")
    IMDBUser = df.nsmallest(5, 'RatingDiff')[cols].to_string(index=False)
    print(f"\nTop 5 IMDb > User:\n{IMDBUser}")

    m = 5
    genres_df = df.dropna(subset=['Genre']).copy()
    genres_df['Genre'] = genres_df['Genre'].str.split(', ')
    genres_df = genres_df.explode('Genre')
    genre_stats = genres_df.groupby('Genre').agg(
        Count=('UserRating', 'count'),
        Mean=('UserRating', 'mean'),
        Median=('UserRating', 'median'),
        MeanDiff=('RatingDiff', 'mean')
    )
    genre_stats['BayesianMean'] = (genre_stats['Count'] * genre_stats['Mean'] + m * user_mean) / (genre_stats['Count'] + m)
    genre_stats = genre_stats.sort_values('BayesianMean', ascending=False).round(2)
    print("\nUser Genre Profile:")
    print(genre_stats)

    countries_df = df.dropna(subset=['Country']).copy()
    countries_df['Country'] = countries_df['Country'].str.split(', ')
    countries_df = countries_df.explode('Country')
    country_stats = countries_df.groupby('Country').agg(
        Count=('UserRating', 'count'),
        Mean=('UserRating', 'mean')
    )
    country_stats['Percentage'] = country_stats['Count'] / count * 100
    country_stats['BayesianMean'] = (country_stats['Count'] * country_stats['Mean'] + m * user_mean) / (country_stats['Count'] + m)
    country_stats = country_stats.sort_values('Count', ascending=False).round(2)
    print("\nTop 5 Countries:")
    print(country_stats.head(5))

    rt_df = df.copy()
    rt_df['Runtime_min'] = rt_df['Runtime'].astype(str).str.replace(' min', '', regex=False)
    rt_df['Runtime_min'] = pd.to_numeric(rt_df['Runtime_min'], errors='coerce')
    rt_df = rt_df.dropna(subset=['Runtime_min'])
    min_movie = rt_df.loc[rt_df['Runtime_min'].idxmin()]
    max_movie = rt_df.loc[rt_df['Runtime_min'].idxmax()]
    print("\nRuntime Summary:")
    print(f"Mean: {rt_df['Runtime_min'].mean():.1f} minutes\nMinimum runtime: {rt_df['Runtime_min'].min():.0f} minutes ({min_movie['Name']})\nMaximum runtime: {rt_df['Runtime_min'].max():.0f} minutes ({max_movie['Name']})")

    def runtime_group(mins):
        if mins < 90:
            return '<90 min'
        elif mins < 120:
            return '90-120 min'
        elif mins < 150:
            return '120-150 min'
        else:
            return '>150 min'

    rt_df['RuntimeGroup'] = rt_df['Runtime_min'].apply(runtime_group)
    runtime_stats = rt_df.groupby('RuntimeGroup').agg(Count=('UserRating', 'count'),Mean=('UserRating', 'mean')).round(2)
    print("\nRating by Runtime Group:")
    print(runtime_stats)

    yr_df = df.copy()
    yr_df['Year'] = pd.to_numeric(yr_df['Year'], errors='coerce')
    yr_df = yr_df.dropna(subset=['Year'])
    yr_df['Decade'] = (yr_df['Year'].astype(int) // 10) * 10
    decade_stats = yr_df.groupby('Decade').agg(Count=('UserRating', 'count'),Mean=('UserRating', 'mean'))
    decade_stats['BayesianMean'] = (decade_stats['Count'] * decade_stats['Mean'] + m * user_mean) / (decade_stats['Count'] + m)
    decade_stats = decade_stats.round(2)
    print("\nRating by Decade:")
    print(decade_stats)

    print("\nHypthesis testing with threshold 0.05)")
    rng = np.random.default_rng(42)
    n_perm = 10000

    x = df['IMDbRating'].to_numpy(dtype=float)
    y = df['UserRating'].to_numpy(dtype=float)
    obs_r = np.corrcoef(x, y)[0, 1]
    extreme = 0
    for _ in range(n_perm):
        if abs(np.corrcoef(x, rng.permutation(y))[0, 1]) >= abs(obs_r):
            extreme += 1
    p_val = (extreme + 1) / (n_perm + 1)
    print(f"H1 (IMDb vs User Corr): r = {obs_r:.3f}, p = {p_val:.4f} -> {'Significant' if p_val < 0.05 else 'Not Significant'}")
    group_tests = [
        ("H2a (Animation vs Others)  ",
         df[df['Genre'].fillna('').str.contains('Animation')]['UserRating'],
         df[~df['Genre'].fillna('').str.contains('Animation')]['UserRating']),
        ("H2b (Romance vs Others)    ",
         df[df['Genre'].fillna('').str.contains('Romance')]['UserRating'],
         df[~df['Genre'].fillna('').str.contains('Romance')]['UserRating']),
        ("H3 (>150 min vs 90-120 min)",
         rt_df[rt_df['RuntimeGroup'] == '>150 min']['UserRating'],
         rt_df[rt_df['RuntimeGroup'] == '90-120 min']['UserRating']),
        ("H4 (Pre-2010 vs 2020s)     ",
         yr_df[yr_df['Decade'] < 2010]['UserRating'],
         yr_df[yr_df['Decade'] == 2020]['UserRating']),
        ("H5 (Japan vs Others)       ",
         df[df['Country'].fillna('').str.contains('Japan')]['UserRating'],
         df[~df['Country'].fillna('').str.contains('Japan')]['UserRating']),
    ]
    for label, group_a, group_b in group_tests:
        a = group_a.to_numpy(dtype=float)
        b = group_b.to_numpy(dtype=float)
        obs_diff = a.mean() - b.mean()
        combined = np.concatenate([a, b])
        extreme = 0
        for _ in range(n_perm):
            rng.shuffle(combined)
            if abs(combined[:len(a)].mean() - combined[len(a):].mean()) >= abs(obs_diff):
                extreme += 1
        p_val = (extreme + 1) / (n_perm + 1)
        if p_val < 0.05:
            print('Significant')
        else:
            print('Not Significant')
        print(f"{label} : diff = {obs_diff:+.2f}, p = {p_val:.4f}")