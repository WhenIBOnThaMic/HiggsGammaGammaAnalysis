import requests
url = "https://opendata.cern.ch/eos/opendata/atlas/rucio/opendata/ODEO_FEB2025_v0_GamGam_data15_periodD.GamGam.root"
response = requests.head(url)
print(f"HTTP Status: {response.status_code}")  # Should return 200