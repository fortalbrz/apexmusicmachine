"""Tests for the lyrics scraper: Genius, AZLyrics and lyrics.ovh, all with a fake HTTP session."""

import json
import logging
from collections.abc import Callable
from pathlib import Path

import pytest
import requests

from apexmusic.processing.lyrics import LyricsScraper, _norm

LONG_LYRICS = "la la la and so on\n" * 20
AZ_SONG = f'<div class="container"><div>Song title</div><div>{LONG_LYRICS}</div></div>'
AZ_CAPTCHA = (
    '<div class="container main-page">Our systems have detected unusual activity from your IP address '
    f"(computer network). {'Please confirm that you are not a robot. ' * 10}</div>"
)


def _response(body: object = "", status: int = 200, url: str = "https://example.test/") -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.url = url
    response.encoding = "utf-8"
    response._content = (body if isinstance(body, str) else json.dumps(body)).encode("utf-8")
    return response


class FakeSession:
    """Answers GET requests through a routing function and records the URLs."""

    def __init__(self, route: Callable[[str, dict], requests.Response]) -> None:
        self.route = route
        self.urls: list[str] = []

    def get(self, url: str, **kwargs) -> requests.Response:
        self.urls.append(url)
        return self.route(url, kwargs.get("params") or {})


def _scraper(tmp_path: Path, route: Callable[[str, dict], requests.Response], token: str = "") -> LyricsScraper:
    scraper = LyricsScraper(output_dir=str(tmp_path / "out"), delay=0)
    scraper._token = token
    scraper._session = FakeSession(route)  # type: ignore[assignment]
    scraper.output_dir.mkdir()
    return scraper


def _names(paths: list[Path]) -> list[str]:
    return [path.name for path in paths]


def _genius_page(lyrics: str) -> str:
    return f'<div data-lyrics-container="true">{lyrics}</div>'


def _hits(*names: str) -> dict:
    return {"response": {"hits": [{"result": {"primary_artist": {"id": i, "name": n}}} for i, n in enumerate(names)]}}


def _ovh(*songs: tuple[str, str], lyrics: object = "la la") -> Callable[[str, dict], requests.Response]:
    """Route for lyrics.ovh with ``(title, artist)`` suggestions; every other host is unreachable."""

    def route(url: str, _params: dict) -> requests.Response:
        if "/suggest/" in url:
            return _response({"data": [{"title": t, "artist": {"name": a}} for t, a in songs]})
        if "/v1/" in url:
            return _response({"lyrics": lyrics})
        raise requests.ConnectionError("unreachable")

    return route


class TestNorm:
    @pytest.mark.parametrize(
        ("left", "right"),
        [("Guns N' Roses", "Guns N\u2019 Roses"), ("Motörhead", "motorhead"), ("AC/DC", "ac dc"), ("Кино", "КИНО")],
    )
    def test_equal_names(self, left, right):
        assert _norm(left) == _norm(right)

    def test_symbol_only_names_stay_distinct(self):
        assert _norm("!!!") != _norm("???")
        assert _norm("!!!")


class TestGenius:
    def test_the_page_header_is_not_part_of_the_lyrics(self, tmp_path):
        page = _genius_page(
            '<div data-exclude-from-selection="true">535 Contributors<div>Translations</div>Read More</div>'
            "[Intro]<br>Is this the real life?"
        )
        path = _scraper(tmp_path, lambda *_: _response(page))._scrape_genius_page("Song", "https://g/x", "Queen")
        assert path is not None
        text = path.read_text(encoding="utf-8")
        assert text.endswith("---\n\n[Intro]\nIs this the real life?\n")
        assert "Contributors" not in text

    def test_a_page_with_only_a_header_is_skipped(self, tmp_path):
        page = _genius_page('<div data-exclude-from-selection="true">3 Contributors</div>')
        scraper = _scraper(tmp_path, lambda *_: _response(page))
        assert scraper._scrape_genius_page("Song", "https://g/x", "Queen") is None
        assert not list(scraper.output_dir.iterdir())

    def test_an_exact_artist_match_beats_an_earlier_substring_match(self, tmp_path):
        scraper = _scraper(tmp_path, lambda *_: _response(_hits("Ghostemane", "Ghost")))
        assert scraper._genius_artist_id("ghost", {}) == 1

    def test_curly_apostrophes_match(self, tmp_path):
        scraper = _scraper(tmp_path, lambda *_: _response(_hits("Guns N\u2019 Roses")))
        assert scraper._genius_artist_id("Guns N' Roses", {}) == 0

    def test_a_substring_match_is_reported(self, tmp_path, caplog):
        scraper = _scraper(tmp_path, lambda *_: _response(_hits("Queen & David Bowie")))
        assert scraper._genius_artist_id("Queen", {}) == 0
        assert "Queen & David Bowie" in caplog.text

    def test_a_blank_band_matches_nothing(self, tmp_path):
        assert _scraper(tmp_path, lambda *_: _response(_hits("Queen")))._genius_artist_id("  ", {}) is None

    def test_a_rejected_key_falls_back_without_logging_the_key(self, tmp_path, caplog):
        fallback = _ovh(("Yellow", "Coldplay"))

        def route(url: str, params: dict) -> requests.Response:
            return _response("", 401, url) if "genius" in url else fallback(url, params)

        with caplog.at_level(logging.DEBUG):
            files = _scraper(tmp_path, route, token="SECRETKEY").download_band_lyrics("Coldplay")
        assert _names(files) == ["Yellow.md"]
        assert "Genius" in caplog.text
        assert "SECRETKEY" not in caplog.text

    def test_a_failing_song_page_list_keeps_what_was_saved(self, tmp_path):
        def route(url: str, params: dict) -> requests.Response:
            if url.endswith("/search"):
                return _response(_hits("Queen"))
            if url.endswith("/songs"):
                songs = [{"title": "A", "url": "https://g/a"}]
                page_one = _response({"response": {"songs": songs, "next_page": 2}})
                return page_one if params["page"] == 1 else _response("", 503)
            return _response(_genius_page("words"))

        assert _names(_scraper(tmp_path, route, token="k").download_band_lyrics("Queen")) == ["A.md"]


class TestAzLyrics:
    def _route(self, song_pages: dict[str, requests.Response], *ovh_songs: tuple[str, str]):
        links = "".join(f'<a href="/lyrics/queen/{name}.html">{name}</a>' for name in song_pages)
        fallback = _ovh(*ovh_songs)

        def route(url: str, params: dict) -> requests.Response:
            if url.endswith("/q/queen.html"):
                return _response(links)
            name = url.rsplit("/", 1)[-1].removesuffix(".html")
            return song_pages[name] if "azlyrics" in url else fallback(url, params)

        return route

    def test_the_lyrics_are_taken_from_the_plain_div(self, tmp_path):
        files = _scraper(tmp_path, self._route({"One": _response(AZ_SONG)})).download_band_lyrics("Queen")
        assert _names(files) == ["One.md"]
        assert "Song title" not in files[0].read_text(encoding="utf-8")

    def test_a_long_styled_div_is_not_lyrics(self, tmp_path):
        page = _response(f'<div class="albumlist">{LONG_LYRICS}</div>')
        assert _scraper(tmp_path, self._route({"One": page})).download_band_lyrics("Queen") == []

    @pytest.mark.parametrize(
        "blocked",
        [_response(AZ_CAPTCHA), _response(f"<div>{LONG_LYRICS}</div>", url="https://b.azlyrics.com/?u=x")],
        ids=["by text", "by host"],
    )
    def test_a_block_page_stops_the_site_and_uses_the_fallback(self, tmp_path, blocked):
        pages = {"One": _response(AZ_SONG), "Two": blocked, "Three": _response(AZ_SONG)}
        scraper = _scraper(tmp_path, self._route(pages, ("Two", "Queen")))
        assert _names(scraper.download_band_lyrics("Queen")) == ["One.md", "Two.md"]
        assert "la la\n" in (scraper.output_dir / "Two.md").read_text(encoding="utf-8")
        assert not any("Three" in url for url in scraper._session.urls)  # type: ignore[attr-defined]

    def test_accents_are_transliterated_in_the_address(self, tmp_path):
        scraper = _scraper(tmp_path, _ovh())
        scraper.download_band_lyrics("Motörhead")
        assert scraper._session.urls[0] == "https://www.azlyrics.com/m/motorhead.html"  # type: ignore[attr-defined]

    @pytest.mark.parametrize("band", ["Кино", "!!!"])
    def test_a_name_without_latin_letters_goes_to_the_fallback(self, tmp_path, band):
        assert _names(_scraper(tmp_path, _ovh(("Song", band))).download_band_lyrics(band)) == ["Song.md"]


class TestLyricsOvh:
    def test_slashes_are_escaped(self, tmp_path):
        scraper = _scraper(tmp_path, _ovh(("Either/Or", "AC/DC")))
        assert _names(scraper._download_lyricsovh("AC/DC")) == ["Either_Or.md"]
        assert scraper._session.urls == [  # type: ignore[attr-defined]
            "https://api.lyrics.ovh/suggest/AC%2FDC",
            "https://api.lyrics.ovh/v1/AC%2FDC/Either%2FOr",
        ]

    def test_songs_of_other_artists_are_skipped(self, tmp_path):
        route = _ovh(("Yellow", "Coldplay"), ("Yellow", "Karaoke Kings"), ("Clocks", "Karaoke Kings"))
        assert _names(_scraper(tmp_path, route)._download_lyricsovh("coldplay")) == ["Yellow.md"]

    @pytest.mark.parametrize(("band", "listed"), [("Beatles", "The Beatles"), ("the  beatles", "Beatles")])
    def test_the_article_of_a_band_name_does_not_matter(self, tmp_path, band, listed):
        route = _ovh(("Help!", listed), ("Yesterday", "The Beatles Tribute Band"))
        assert _names(_scraper(tmp_path, route)._download_lyricsovh(band)) == ["Help!.md"]

    def test_only_songs_of_other_artists_is_reported_once(self, tmp_path, caplog):
        route = _ovh(("Yellow", "Karaoke Kings"), ("Clocks", "Karaoke Kings"), ("Trouble", "Cover Crew"))
        assert _scraper(tmp_path, route)._download_lyricsovh("Coldplay") == []
        assert len(caplog.records) == 1
        assert "Karaoke Kings, Cover Crew" in caplog.text

    def test_skipped_artists_are_not_reported_when_the_band_was_found(self, tmp_path, caplog):
        route = _ovh(("Yellow", "Coldplay"), ("Clocks", "Karaoke Kings"), lyrics="")
        assert _scraper(tmp_path, route)._download_lyricsovh("Coldplay") == []
        assert not caplog.text

    def test_titles_with_the_same_file_name_are_saved_once(self, tmp_path):
        scraper = _scraper(tmp_path, _ovh(("Why?", "X"), ("WHY:", "X")))
        assert _names(scraper._download_lyricsovh("X")) == ["Why_.md"]

    def test_the_same_scraper_can_download_a_band_again(self, tmp_path):
        scraper = _scraper(tmp_path, _ovh(("Song", "X")))
        assert _names(scraper.download_band_lyrics("X")) == ["Song.md"]
        assert _names(scraper.download_band_lyrics("X")) == ["Song.md"]

    def test_three_failures_in_a_row_stop_the_download(self, tmp_path, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda _s: None)
        suggestions = _ovh(*((f"S{i}", "X") for i in range(10)))

        def route(url: str, params: dict) -> requests.Response:
            if "/v1/" in url:
                raise requests.ConnectionError("reset")
            return suggestions(url, params)

        scraper = _scraper(tmp_path, route)
        assert scraper._download_lyricsovh("X") == []
        assert len(scraper._session.urls) == 1 + 3  # type: ignore[attr-defined]  # one attempt per song

    def test_missing_songs_do_not_count_as_failures(self, tmp_path):
        suggestions = _ovh(*((f"S{i}", "X") for i in range(6)))

        def route(url: str, params: dict) -> requests.Response:
            if "/v1/" in url and not url.endswith("S5"):
                return _response("", 404)
            return suggestions(url, params)

        assert _names(_scraper(tmp_path, route)._download_lyricsovh("X")) == ["S5.md"]

    def test_a_suggestion_page_that_is_not_json_ends_the_download(self, tmp_path):
        assert _scraper(tmp_path, lambda *_: _response("<html>"))._download_lyricsovh("X") == []

    @pytest.mark.parametrize("bad", [_response({"lyrics": None}), _response("<html>")], ids=["null", "not json"])
    def test_one_bad_answer_does_not_stop_the_others(self, tmp_path, bad):
        suggestions = _ovh(("Bad", "X"), ("Good", "X"))

        def route(url: str, params: dict) -> requests.Response:
            return bad if url.endswith("/Bad") else suggestions(url, params)

        assert _names(_scraper(tmp_path, route)._download_lyricsovh("X")) == ["Good.md"]


class TestWriteMarkdown:
    @pytest.mark.parametrize("title", ["x" * 260, "tab\there", "line\nbreak"])
    def test_difficult_titles_are_written(self, tmp_path, title):
        path = _scraper(tmp_path, _ovh())._write_markdown(title, "X", "la")
        assert path is not None
        assert path.is_file()
        assert len(path.stem) <= 100

    def test_ordinary_titles_keep_their_file_name(self, tmp_path):
        """Downloading a band again must replace the files of earlier versions, not add renamed copies."""
        path = _scraper(tmp_path, _ovh())._write_markdown("Who Are You? (Live)", "X", "la")
        assert path is not None
        assert path.name == "Who Are You_ (Live).md"

    def test_an_unwritable_file_is_logged_and_skipped(self, tmp_path, caplog):
        scraper = _scraper(tmp_path, _ovh())
        (scraper.output_dir / "Song.md").mkdir()
        assert scraper._write_markdown("Song", "X", "la") is None
        assert "Song" in caplog.text
