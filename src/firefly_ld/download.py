#!/usr/bin/env python3
"""Download every spectrum of the POLLUX STAGGER-INTENSITY collection.

The POLLUX web site only offers per-spectrum downloads, so this script asks the
site's search endpoint for the full spectra list and then fetches each spectrum
one at a time (a few in parallel). It is resumable: files already on disk are
skipped, so just run it again after an interruption. 'firefly-ld build' then turns
the download into the 'stagger_pollux' limb-darkening grid.

Usage:
    firefly-ld download [--out DIR] [--workers N]
                                          [--format flat|fits|xml|bintable.xml]
                                          [--limit N]

Output (in DIR, default ./STAGGER-INTENSITY):
    manifest.csv            one row per spectrum with its stellar parameters
    spectra/<name>.zip      one zip per spectrum, containing the data file
    failed.txt              spectra that could not be downloaded (if any)
"""
import argparse
import csv
import http.cookiejar
import io
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

BASE = "https://pollux.oreme.org"
COLLECTION = "STAGGER-INTENSITY"
EXPLORE_URL = f"{BASE}/explore/"
UA = "Mozilla/5.0 (firefly_ld download)"


class Session:
    """Holds the Django session/CSRF cookies needed for POST requests."""

    def __init__(self):
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self.jar)
        )
        self.opener.addheaders = [("User-Agent", UA), ("Referer", EXPLORE_URL)]
        self.token = None
        self.lock = threading.Lock()
        self.refresh()

    def refresh(self):
        with self.lock:
            html = self.opener.open(EXPLORE_URL, timeout=60).read().decode("utf-8")
            m = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', html)
            if not m:
                raise RuntimeError("could not find CSRF token on the explore page")
            self.token = m.group(1)

    def post(self, url, fields, timeout=180):
        """POST multipart form data (fields is a list of (name, value))."""
        boundary = uuid.uuid4().hex
        parts = []
        for name, value in [("csrfmiddlewaretoken", self.token)] + list(fields):
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'
                f"\r\n\r\n{value}\r\n"
            )
        parts.append(f"--{boundary}--\r\n")
        body = "".join(parts).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with self.opener.open(req, timeout=timeout) as resp:
            return resp.read()


def get_spectra_list(session, collection=COLLECTION):
    fields = [
        ("spec_type", "spec"),
        ("model_atmosphere", "STAGGER"),
        ("collection", collection),
        ("spec_range", "UV"),
        ("spec_range", "VIS"),
        ("spec_range", "IR"),
        ("model_type", "3D RHD"),
        ("req_type", "spectra_list"),
    ]
    return json.loads(session.post(f"{BASE}/search/", fields))


def write_manifest(spectra, path):
    keys = ["short_name", "spec_range", "teff", "logg", "metallic", "alpha",
            "carbon", "nitrogen", "oxygen", "cos_theta", "column2", "model_type"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pk", "file"] + keys)
        for s in sorted(spectra, key=lambda s: s["pk"]):
            w.writerow([s["pk"], s["pk"] + ".zip"] + [s["fields"].get(k) for k in keys])


def unwrap(data):
    """The site wraps the per-spectrum zip inside a 'spectrum.zip'; return the
    inner archive's bytes after checking that it is a valid, non-empty zip."""
    outer = zipfile.ZipFile(io.BytesIO(data))
    names = outer.namelist()
    if len(names) == 1 and names[0].lower().endswith(".zip"):
        data = outer.read(names[0])
        inner = zipfile.ZipFile(io.BytesIO(data))
    else:
        inner = outer
    if not inner.namelist() or inner.testzip() is not None:
        raise ValueError("corrupt or empty zip")
    return data


def fetch_one(session, pk, dest, fmt, retries=5):
    url = f"{BASE}/spectra/{urllib.parse.quote(pk)}/download/"
    last = None
    for attempt in range(retries):
        try:
            data = unwrap(session.post(url, [("format", fmt)]))
            tmp = dest + ".part"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dest)
            return len(data)
        except Exception as e:  # network error, HTTP error, bad zip
            last = e
            if getattr(e, "code", None) == 403:
                try:
                    session.refresh()
                except Exception:
                    pass
            time.sleep(min(60, 3 * 2 ** attempt))
    raise last


def download_collection(collection=COLLECTION, out=None, workers=4, fmt="flat", limit=0, refresh=False):
    """
    Download every spectrum of a POLLUX collection into `out` (default: a folder named after the collection).

    Files already on disk are kept, so an interrupted download continues where it stopped. With
    refresh=True every file is fetched again (use it when the data on the web site may have changed).
    Returns {'listed', 'on_disk', 'failed'}: number of spectra the server lists, number on disk, names that failed.
    """
    if out is None:
        out = collection
    spec_dir = os.path.join(out, "spectra")
    os.makedirs(spec_dir, exist_ok=True)

    session = Session()
    spectra = get_spectra_list(session, collection)
    print(f"{collection}: {len(spectra)} spectra listed by the server", flush=True)
    if len(spectra) == 0:
        raise RuntimeError(f"the POLLUX server lists no spectra for the collection {collection!r} "
                           "(the collection name or the web site may have changed)")
    write_manifest(spectra, os.path.join(out, "manifest.csv"))

    pks = sorted(s["pk"] for s in spectra)
    for pk in pks:  # names come from the server: refuse anything path-like
        if "/" in pk or "\\" in pk or pk.startswith("."):
            raise RuntimeError(f"unexpected spectrum name: {pk!r}")
    todo = pks if refresh else [pk for pk in pks if not os.path.exists(os.path.join(spec_dir, pk + ".zip"))]
    print(f"{len(pks) - len(todo)} already present, {len(todo)} to download", flush=True)
    if limit:
        todo = todo[:limit]

    failed, done, nbytes, t0 = [], 0, 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(fetch_one, session, pk, os.path.join(spec_dir, pk + ".zip"), fmt): pk for pk in todo}
        for fut in as_completed(futs):
            pk = futs[fut]
            try:
                nbytes += fut.result()
            except Exception as e:
                failed.append(pk)
                print(f"FAILED {pk}: {e}", flush=True)
            done += 1
            if done % 100 == 0 or done == len(todo):
                dt = time.time() - t0
                eta = dt / done * (len(todo) - done)
                print(f"{done}/{len(todo)}  {nbytes / 1e6:.0f} MB  "
                      f"elapsed {dt / 60:.1f} min  eta {eta / 60:.1f} min", flush=True)

    fail_path = os.path.join(out, "failed.txt")
    if failed:
        with open(fail_path, "w") as f:
            f.write("\n".join(failed) + "\n")
    elif os.path.exists(fail_path):
        os.remove(fail_path)
    have = sum(os.path.exists(os.path.join(spec_dir, pk + ".zip")) for pk in pks)
    print(f"finished: {have}/{len(pks)} on disk, {len(failed)} failed this run", flush=True)
    return {"listed": len(pks), "on_disk": have, "failed": failed}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--collection", default=COLLECTION,
                    help="POLLUX collection: STAGGER-INTENSITY (default) or STAGGER-SPEC (the disk-integrated "
                         "flux spectra of the same models, used by 'firefly-ld build --flux')")
    ap.add_argument("--out", default=None, help="output folder (default: the collection name)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--format", default="flat", choices=["flat", "fits", "xml", "bintable.xml"])
    ap.add_argument("--limit", type=int, default=0, help="only fetch N (testing)")
    ap.add_argument("--refresh", action="store_true", help="fetch again the files that are already on disk")
    args = ap.parse_args()
    res = download_collection(args.collection, args.out, args.workers, args.format, args.limit, args.refresh)
    sys.exit(1 if res["failed"] else 0)


if __name__ == "__main__":
    main()
