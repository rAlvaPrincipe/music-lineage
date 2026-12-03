"""Spotify for the live demo of L3: the song you are listening to starts the MAS of lineage.agents.mas, its lineage
is drawn, and the playlist "Roots of X" can be saved to your account. Only this folder knows Spotify: lineage knows
only NowPlaying.

Setup (README, "Live demo with Spotify"): pip install -e ".[spotify]", SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET
in .env. The first call opens the browser to log in; then the token stays in .cache, in this folder.
"""
import io
import time

import matplotlib.pyplot as plt
import networkx as nx
import requests
import spotipy
from spotipy.oauth2 import SpotifyOAuth

from lineage.agents.mas import ROOTS
from lineage.config import env
from lineage.ie.corpus import short_title
from lineage.kg.db import run
from lineage.schema import NowPlaying

spotify = spotipy.Spotify(auth_manager=SpotifyOAuth(
    client_id=env("SPOTIFY_CLIENT_ID"), client_secret=env("SPOTIFY_CLIENT_SECRET"),
    redirect_uri="http://127.0.0.1:8888/callback",  # Spotify does not accept "localhost"
    scope="user-read-currently-playing playlist-modify-private"))


def now_playing() -> NowPlaying | None:
    """The song playing on your account; None if nothing is playing."""
    current = spotify.current_user_playing_track()
    if not current or not current["item"]:
        return None
    item = current["item"]
    return NowPlaying(artist=item["artists"][0]["name"], track=item["name"], album=item["album"]["name"])


def poll(on_song, every: int = 5, stable: int = 20) -> None:
    """Asks Spotify every `every` seconds what is playing, and calls on_song(song) when a new song has been playing
    for `stable` seconds: the songs skipped before do not start anything."""
    current, since, done = None, 0.0, None
    while True:
        try:
            song = now_playing()
        except (requests.RequestException, spotipy.SpotifyException):  # Spotify did not answer: ask again later
            time.sleep(every)
            continue
        if song != current:
            current, since = song, time.time()
        elif song and song != done and time.time() - since >= stable:
            done = song
            on_song(song)
        time.sleep(every)


def save_playlist(name: str, artists: list[str]) -> str:
    """A private playlist with the first song found for each artist. Returns its link."""
    uris = []
    for artist in artists:
        found = spotify.search(q=f'artist:"{short_title(artist)}"', type="track", limit=1)["tracks"]["items"]
        uris += [track["uri"] for track in found]
    playlist = spotify.current_user_playlist_create(name, public=False)
    spotify.playlist_add_items(playlist["id"], uris)
    return playlist["external_urls"]["spotify"]


# The mirror of ROOTS: the 8 artists most attested as influenced by x, each with 2 artists it influenced
HEIRS = """MATCH (x:Artist {page_id: $page_id})<-[e:INFLUENCED_BY]-(b:Artist)
WITH x, b, size(e.evidence) AS n ORDER BY n DESC LIMIT 8
RETURN b.name AS name, n, COLLECT {
    MATCH (b)<-[f:INFLUENCED_BY]-(c:Artist) WHERE c <> x
    RETURN c.name ORDER BY size(f.evidence) DESC LIMIT 2
} AS newer ORDER BY n DESC"""


def lineage(page: dict) -> bytes:
    """The lineage of the artist as a picture (PNG), from the oldest to the newest: the influences of its influences,
    its influences (the playlist), the artist (in orange), the artists it influenced, and those they influenced.
    The arrows go from who influenced to who was influenced."""
    artist = page["title"]
    roots, heirs = run(ROOTS, page_id=page["page_id"]), run(HEIRS, page_id=page["page_id"])
    # The column of every artist: first the direct influences (1) and heirs (3); the outer columns (0, 4) only
    # get the artists not placed yet
    layer ={r["name"]: 3 for r in heirs} | {r["name"]: 1 for r in roots} | {artist: 2}
    graph = nx.DiGraph()
    for r in roots:
        graph.add_edge(r["name"], artist)
        for older in r["older"]:
            layer.setdefault(older, 0)
            graph.add_edge(older, r["name"])
    for r in heirs:
        graph.add_edge(artist, r["name"])
        for newer in r["newer"]:
            layer.setdefault(newer, 4)
            graph.add_edge(r["name"], newer)
    nx.set_node_attributes(graph, layer, "layer")
    fig, ax = plt.subplots(figsize=(16, 7))
    nx.draw_networkx(graph, nx.multipartite_layout(graph, subset_key="layer"), ax=ax, node_size=900, font_size=9,
                     node_color=["#f6b26b" if n == artist else "#cfe2f3" for n in graph], arrowsize=15,
                     labels={n: short_title(n) for n in graph},
                     connectionstyle="arc3,rad=0.15")  # curved: the edges within one column are visible too
    ax.set_title(f"Lineage of {artist}")
    ax.axis("off")
    png = io.BytesIO()
    fig.savefig(png, format="png", bbox_inches="tight")
    plt.close(fig)
    return png.getvalue()
