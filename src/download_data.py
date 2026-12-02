from pathlib import Path
from urllib.request import Request, urlopen
from shutil import copyfileobj
import ssl
import zipfile
import certifi

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target = DATA_DIR / "ml-latest-small"
    if (target / "movies.csv").exists() and (target / "ratings.csv").exists():
        print("Dataset already downloaded.")
        return

    archive_path = DATA_DIR / "movielens.zip"
    request = Request(URL, headers={"User-Agent": "Mozilla/5.0 MovieMatch student project"})
    ssl_context = ssl.create_default_context(cafile=certifi.where())

    print("Downloading MovieLens latest-small dataset...")
    try:
        with urlopen(request, context=ssl_context, timeout=60) as response:
            with archive_path.open("wb") as output:
                copyfileobj(response, output)
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise

    print("Extracting dataset...")
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(DATA_DIR)
    archive_path.unlink(missing_ok=True)
    print("Dataset downloaded and extracted successfully.")

if __name__ == "__main__":
    main()
