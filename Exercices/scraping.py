"""Scraping O'Reilly's website for data science books."""

import json
import requests

# from bs4 import BeautifulSoup

url = "http://shop.oreilly.com/category/browse-subjects/" + \
 "data.do?sortby=publicationDate&page=1"

# soup = BeautifulSoup(requests.get(url).text, "html5lib")

endpoint = "https://api.github.com/users/joelgrus/repos"
repos = json.loads(requests.get(endpoint).text)
print(repos)