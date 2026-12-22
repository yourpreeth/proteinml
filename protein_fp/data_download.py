# downloads reviewed enzyme sequences from UniProt
import io
import time

import pandas as pd
import requests

from .config import CLASS_NAMES, MAX_LEN, MIN_LEN

URL = "https://rest.uniprot.org/uniprotkb/search"


def get_page(url, params=None):
    # retry a few times, the server sometimes times out or rate-limits
    for i in range(4):
        try:
            r = requests.get(url, params=params, timeout=90)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == 3:
                raise
            time.sleep(2 * (i + 1))


def download_class(digit, max_records):
    query = f"(reviewed:true) AND (ec:{digit}.*) AND (length:[{MIN_LEN} TO {MAX_LEN}])"
    params = {"query": query, "format": "tsv", "size": 500,
              "fields": "accession,sequence,ec,length,organism_name"}
    url, first = URL, True
    pages, total = [], 0
    while url and total < max_records:
        r = get_page(url, params if first else None)
        first = False
        df = pd.read_csv(io.StringIO(r.text), sep="\t", keep_default_na=False, na_values=[""])
        if df.empty:
            break
        pages.append(df)
        total += len(df)
        url = r.links.get("next", {}).get("url")
        time.sleep(0.2)
    if not pages:
        return pd.DataFrame()
    return pd.concat(pages, ignore_index=True).head(max_records)


def download_all(paths, max_per_class=2000):
    paths.ensure()
    parts = []
    for digit, name in CLASS_NAMES.items():
        print("downloading", name, "...")
        df = download_class(digit, max_per_class)
        print("  got", len(df))
        if df.empty:
            raise RuntimeError("UniProt returned nothing for %s - not saving a partial dataset" % name)
        parts.append(df)
    raw = pd.concat(parts, ignore_index=True)
    # write to a temp file first so a crash never leaves a half-written dataset behind
    tmp = paths.raw_tsv.with_suffix(".tmp")
    raw.to_csv(tmp, sep="\t", index=False)
    tmp.replace(paths.raw_tsv)
    print("saved", len(raw), "records to", paths.raw_tsv)
    return raw


if __name__ == "__main__":
    from .config import get_paths
    download_all(get_paths())
