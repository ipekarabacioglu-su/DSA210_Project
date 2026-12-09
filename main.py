import csv
import urllib.request
import urllib.parse
import json
import os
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
    #rated_array: list = []
    #load_reviewed_films(rated_array)
    #fetch_enriched_films(rated_array)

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

