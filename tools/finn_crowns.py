"""Crown size and cover in the unthinned plots of three Finnish pine trials, from the laser points of each tree's crown (Saarinen et al.,
Zenodo 10.5281/zenodo.5783404, CC BY 4.0; plots 3, 3 and 7 of sites 1, 2 and 3). Reads only those plots' files out of the 2 GB archives, by
byte range. Prints, a site: trees, the sum of their crowns' outlines (convex hull seen from above) and of the 10 cm squares holding a point.
The plots are 1,000-1,200 m2 (which is which is not said), so cover is a range. Each tree's x and y are its own: no map of the plot.
Run: uv run --with scipy python tools/finn_crowns.py [site ...]   (200-400 MB and up to eight minutes a site)"""
import io
import sys
import urllib.request
import zipfile

import numpy as np
from scipy.spatial import ConvexHull

CONTROL = {"1": 3, "2": 3, "3": 7}
URL = "https://zenodo.org/records/5783404/files/Crown_points_Site{}.zip"


class Ranged(io.RawIOBase):
    """A file on the web, read by byte range."""

    def __init__(self, url):
        self.url, self.at = url, 0
        self.size = int(self._get(0, 0).headers["Content-Range"].split("/")[1])

    def _get(self, a, b):
        return urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"}), timeout=120)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, to, whence=0):
        self.at = (0, self.at, self.size)[whence] + to
        return self.at

    def readinto(self, buf):
        n = min(len(buf), self.size - self.at)
        if n <= 0:
            return 0
        got = self._get(self.at, self.at + n - 1).read()
        buf[: len(got)] = got
        self.at += len(got)
        return len(got)


for site in sys.argv[1:] or CONTROL:
    z = zipfile.ZipFile(io.BufferedReader(Ranged(URL.format(site)), 1 << 22))
    hull, squares = [], []
    for name in (n for n in z.namelist() if f"plot{CONTROL[site]}_" in n):
        with z.open(name) as f:
            f.readline()
            sq = np.unique(np.floor(np.loadtxt(f, usecols=(0, 1)) / 0.1).astype(int), axis=0)
        if len(sq) >= 20:  # fewer is no crown
            hull.append(ConvexHull(sq * 0.1).volume)
            squares.append(len(sq) * 0.01)
    print(f"site {site}: {len(hull)} trees, outlines {sum(hull):.0f} m2 (cover {sum(hull) / 1200:.2f}-{sum(hull) / 1000:.2f}), "
          f"squares {sum(squares):.0f} m2, a crown {np.mean(hull):.1f} m2", flush=True)
