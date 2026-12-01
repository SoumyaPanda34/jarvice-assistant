"""SQLite user music library & top-artist cache, strict full-title ranking, dedupe, and song memory."""

from __future__ import annotations

import math
import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

# Variant terms penalized unless explicitly requested by the user.
_PENALTY_TERMS: tuple[str, ...] = (
    "originally performed by",
    "sped up",
    "speed up",
    "lo fi",
    "remix",
    "slowed",
    "reverb",
    "karaoke",
    "lofi",
    "cover",
    "instrumental",
    "tribute",
)

# Fragment / non-title utterances that must never trigger blind auto-play.
_NON_TITLE_PHRASES: set[str] = {
    "from my playlist",
    "in my playlist",
    "on my playlist",
    "my playlist",
    "the playlist",
    "it solo",
    "solo",
    "on spotify",
    "in spotify",
    "that one",
    "this one",
    "for me",
    "by myself",
    "something else",
    "another",
    "another one",
}

_FEAT_SUFFIX_RE = re.compile(
    r"\s*(?:\(\s*(?:feat\.?|ft\.?|featuring|with)\b[^)]*\)|\[\s*(?:feat\.?|ft\.?|featuring|with)\b[^\]]*\]"
    r"|-\s*(?:feat\.?|ft\.?|featuring)\b.*)$",
    re.IGNORECASE,
)

_VERSION_TAG_RE = re.compile(
    r"\s*(?:"
    r"\(\s*(?:remix|slowed(?:\s*[&+]\s*reverb)?|reverb|lofi|lo-fi|sped up|speed up|karaoke(?:\s+version)?|"
    r"instrumental|cover|acoustic|live|deluxe(?:\s+version)?|version|bonus track|remaster(?:ed)?(?:\s+\d{4})?|"
    r"radio edit|single version|album version|explicit|clean)[^)]*\)"
    r"|\[\s*(?:remix|slowed|reverb|lofi|lo-fi|karaoke|instrumental|live|version|bonus track|remastered)[^\]]*\]"
    r"|-\s*(?:remix|slowed(?:\s+to\s+perfection)?|reverb|lofi|lo-fi|karaoke|instrumental|acoustic|live|"
    r"deluxe|bonus track|remaster(?:ed)?|radio edit|.*?\bremix\b).*$"
    r")",
    re.IGNORECASE,
)

# Offline Hindi/Punjabi/Hinglish Devanagari -> Roman mapping (schwa-deletion aware)
_DEV_VOWELS: dict[str, str] = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o",
}
_DEV_MATRAS: dict[str, str] = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}
_DEV_CONSONANTS: dict[str, str] = {
    "क": "k", "क़": "q", "ख": "kh", "ख़": "kh", "ग": "g", "ग़": "gh",
    "घ": "gh", "ङ": "ng", "च": "ch", "छ": "ch", "ज": "j", "ज़": "z",
    "झ": "jh", "ञ": "ny", "ट": "t", "ठ": "th", "ड": "d", "ड़": "d",
    "ढ": "dh", "ढ़": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d",
    "ध": "dh", "न": "n", "प": "p", "फ": "ph", "फ़": "f", "ब": "b",
    "भ": "bh", "म": "m", "य": "y", "य़": "y", "र": "r", "ल": "l",
    "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}


def devanagari_to_roman(text: str) -> str:
    """Offline transliteration of Devanagari Hindi/Punjabi script to natural Roman/Hinglish."""
    if not any("\u0900" <= ch <= "\u097F" for ch in text):
        return text

    out_words: list[str] = []
    for token in text.split():
        if not any("\u0900" <= ch <= "\u097F" for ch in token):
            out_words.append(token)
            continue

        parts: list[str] = []
        n = len(token)
        i = 0
        # Track syllable indices where inherent schwa 'a' was inserted
        schwa_positions: list[int] = []
        while i < n:
            ch = token[i]
            nxt = token[i + 1] if (i + 1) < n else ""
            # Handle consonant + nukta digraph
            if nxt == "\u093c" and (ch + nxt) in _DEV_CONSONANTS:
                ch = ch + nxt
                i += 1
                nxt = token[i + 1] if (i + 1) < n else ""

            if ch in _DEV_VOWELS:
                parts.append(_DEV_VOWELS[ch])
                i += 1
            elif ch in _DEV_CONSONANTS:
                parts.append(_DEV_CONSONANTS[ch])
                if nxt == "\u094d":  # halant suppresses inherent schwa
                    i += 2
                elif nxt in _DEV_MATRAS:
                    parts.append(_DEV_MATRAS[nxt])
                    i += 2
                else:
                    # Add inherent 'a'; may be dropped word-finally per Hindi schwa deletion
                    parts.append("a")
                    schwa_positions.append(len(parts) - 1)
                    i += 1
            elif ch in {"\u0902", "\u0901"}:  # anusvara / candrabindu
                parts.append("n")
                i += 1
            elif ch == "\u0903":  # visarga
                parts.append("h")
                i += 1
            elif ch == "\u093c":
                i += 1
            elif ch in {"।", "॥"}:
                i += 1
            else:
                parts.append(ch)
                i += 1

        # Hindi/Punjabi schwa deletion: drop trailing inherent 'a' when word has >= 2 letters
        if len(parts) >= 3 and schwa_positions and schwa_positions[-1] == len(parts) - 1:
            parts.pop()
        elif len(parts) >= 4 and len(schwa_positions) >= 1 and parts[-1] == "n" and schwa_positions[-1] == len(parts) - 2:
            # Word-final anusvara nasalization after inherent schwa: e.g. सों/में-like endings kept; leave "n"
            pass

        word = "".join(parts)
        # Drop word-final trailing 'a' only after consonant when a previous vowel exists? Done above.
        out_words.append(word)
    return " ".join(out_words)


def normalize_hinglish_comparison(text: str) -> str:
    """Transliterate Devanagari if needed, fold punctuation/feat, and normalize common Hinglish vowels."""
    roman = devanagari_to_roman(text)
    stripped = strip_feat_and_version_words(roman)
    norm = normalize_music_text(stripped or roman)
    # Normalize common Hinglish & English STT spelling variants
    norm = re.sub(r"\bfeat(?:uring)?\b|\bft\b", " ", norm)
    norm = re.sub(r"singh?\b", "singh", norm)
    norm = norm.replace("oo", "u").replace("ee", "i").replace("aa", "a")
    norm = norm.replace("ph", "f").replace("w", "v")
    return " ".join(norm.split())


def accent_fold(text: str) -> str:
    """Remove diacritics/accents so Unicode artist/track names compare cleanly."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_music_text(text: str) -> str:
    """Accent-fold, lowercase, normalize punctuation, and collapse whitespace."""
    folded = accent_fold(text).lower()
    folded = folded.replace("\u2019", "'").replace("\u2018", "'")
    cleaned = re.sub(r"[^a-z0-9\s]", " ", folded)
    return " ".join(cleaned.split())


def strip_feat_suffix(title: str) -> str:
    """Strip '(feat. ...)' / '(with ...)' credits while keeping subtitles like '(Call Me By Your Name)'."""
    current = title.strip()
    while True:
        updated = _FEAT_SUFFIX_RE.sub("", current).strip()
        if updated == current:
            break
        current = updated
    return current


def strip_feat_and_version_words(title: str) -> str:
    """Remove feat/remix/version tags for base title matching while preserving real subtitles."""
    current = strip_feat_suffix(title)
    while True:
        updated = _VERSION_TAG_RE.sub("", current).strip()
        updated = strip_feat_suffix(updated)
        if updated == current:
            break
        current = updated
    return current


def phonetic_key(text: str) -> str:
    """Compute a Hinglish/Punjabi-tolerant phonetic consonant key for fuzzy track matching."""
    norm = normalize_music_text(text)
    if not norm:
        return ""

    rules: tuple[tuple[str, str], ...] = (
        ("ph", "f"),
        ("bh", "b"),
        ("dh", "d"),
        ("th", "t"),
        ("kh", "k"),
        ("gh", "g"),
        ("sh", "s"),
        ("ch", "c"),
        ("zh", "z"),
        ("ck", "k"),
        ("qu", "k"),
        ("aa", "a"),
        ("ee", "i"),
        ("oo", "u"),
        ("ai", "e"),
        ("au", "o"),
        ("w", "v"),
    )
    out_words: list[str] = []
    for word in norm.split():
        w = word
        for src, dst in rules:
            w = w.replace(src, dst)
        deduped: list[str] = []
        for ch in w:
            if not deduped or deduped[-1] != ch:
                deduped.append(ch)
        w = "".join(deduped)
        if len(w) <= 2:
            out_words.append(w)
            continue
        head = w[0]
        tail = "".join(c for c in w[1:] if c not in "aeiouyh")
        out_words.append((head + tail) or head)
    return " ".join(out_words)


def is_non_title_phrase(query: str) -> bool:
    """Return True for playlist fragments or truncated junk phrases like 'from my playlist' or 'it solo'."""
    norm = normalize_music_text(query)
    if not norm or norm in _NON_TITLE_PHRASES:
        return True
    alnum = re.sub(r"[^a-z0-9]", "", norm)
    if len(alnum) < 2:
        return True
    if re.match(r"^(?:from|in|on)\s+(?:my|the)\s+playlist$", norm):
        return True
    return False


def _extract_artist_names(item: dict[str, Any]) -> list[str]:
    if "artist" in item and isinstance(item["artist"], str):
        return [p.strip() for p in re.split(r"[,&]", item["artist"]) if p.strip()]
    out: list[str] = []
    for a in (item.get("artists") or []):
        if isinstance(a, dict) and a.get("name"):
            out.append(str(a["name"]).strip())
    return out


def _extract_artist_ids(item: dict[str, Any]) -> list[str]:
    return [
        str(a["id"]).strip()
        for a in (item.get("artists") or [])
        if isinstance(a, dict) and a.get("id")
    ]


def dedupe_spotify_items(
    raw_items: list[dict[str, Any]],
    library_track_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """
    Collapse duplicate identical (normalized title + normalized artists) tracks into one entry,
    preferring album versions over singles/compilations and recording search rank + merge counts.
    Returns (deduped_items, total_duplicates_collapsed).
    """
    lib_ids = library_track_ids or set()
    buckets: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}

    for rank_idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or item.get("name") or "").strip()
        uri = str(item.get("uri") or "").strip()
        if not title or not uri:
            continue
        artist_names = _extract_artist_names(item)
        key = (normalize_music_text(title), normalize_music_text(" ".join(artist_names)))
        buckets.setdefault(key, []).append((rank_idx, item))

    def _pref_key(pair: tuple[int, dict[str, Any]]) -> tuple[int, int, int, int]:
        idx, it = pair
        album_obj = it.get("album")
        album_type = str(album_obj.get("album_type") or "").lower() if isinstance(album_obj, dict) else ""
        type_tier = 3 if album_type == "album" else (2 if album_type == "single" else 1)
        tid = str(it.get("id") or it.get("track_id") or "").strip()
        in_lib = 1 if tid in lib_ids else 0
        pop = int(it.get("popularity") or 0)
        return (type_tier, in_lib, pop, -idx)

    deduped: list[dict[str, Any]] = []
    collapsed_total = 0
    for group in buckets.values():
        best_rank = min(idx for idx, _ in group)
        _, best_item = max(group, key=_pref_key)
        copy_item = dict(best_item)
        merged_here = len(group) - 1
        collapsed_total += merged_here
        copy_item["_merged_count"] = merged_here
        # Preserve caller-supplied _search_rank if explicitly attached, else use earliest merged position
        copy_item["_search_rank"] = min(int(it.get("_search_rank", idx)) for idx, it in group)
        copy_item["_first_seen_order"] = best_rank
        deduped.append(copy_item)

    deduped.sort(key=lambda it: (int(it.get("_search_rank", 99)), int(it.get("_first_seen_order", 99))))
    return deduped, collapsed_total


@dataclass(slots=True)
class CandidateScore:
    """Detailed ranking breakdown (including raw rapidfuzz subscores) for one track candidate."""

    track_id: str
    uri: str
    title: str
    artist: str
    album: str = ""
    album_type: str = ""
    popularity: int = 0
    search_rank: int = 0
    merged_count: int = 0
    full_ratio: float = 0.0
    wratio: float = 0.0
    token_set_ratio: float = 0.0
    partial_ratio: float = 0.0
    exact_bonus: float = 0.0
    title_sim: float = 0.0
    phonetic_sim: float = 0.0
    popularity_score: float = 0.0
    rank_bonus: float = 0.0
    album_bonus: float = 0.0
    artist_pop_bonus: float = 0.0
    top_artist_bonus: float = 0.0
    artist_delta: float = 0.0
    library_boost: float = 0.0
    memory_boost: float = 0.0
    uploader_penalty: float = 0.0
    penalty: float = 0.0
    penalty_tags: list[str] = field(default_factory=list)
    total_score: float = 0.0


def _requested_variant_terms(raw_query: str) -> set[str]:
    q_norm = normalize_music_text(raw_query)
    requested: set[str] = set()
    for term in _PENALTY_TERMS:
        if term in q_norm:
            requested.add(term)
    if "lo fi" in requested or "lofi" in requested:
        requested.add("lofi")
        requested.add("lo fi")
    if "slowed" in requested:
        requested.add("reverb")
    if "reverb" in requested:
        requested.add("slowed")
    return requested


def _matched_variant_terms(title: str, artist: str, album: str) -> list[str]:
    haystack = normalize_music_text(f"{title} {artist} {album}")
    matched: list[str] = []
    for term in _PENALTY_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", haystack):
            if term == "lo fi" and "lofi" in matched:
                continue
            matched.append(term)
    return matched


def _compute_artist_delta(requested_artist: str | None, candidate_artist: str) -> float:
    if not requested_artist:
        return 0.0
    req_norm = normalize_music_text(requested_artist)
    if not req_norm:
        return 0.0

    parts = [normalize_music_text(p) for p in re.split(r"[,&]|\band\b|\bfeat\.?\b|\bft\.?\b", candidate_artist)]
    parts = [p for p in parts if p] + [normalize_music_text(candidate_artist)]

    req_phon = phonetic_key(req_norm)
    best = 0.0
    for part in parts:
        sim = float(fuzz.ratio(req_norm, part))
        w_sim = float(fuzz.WRatio(req_norm, part)) * 0.92
        phon_sim = float(fuzz.ratio(req_phon, phonetic_key(part))) if req_phon else 0.0
        best = max(best, sim, w_sim, phon_sim * 0.95)

    if best >= 80.0:
        return 25.0
    if best >= 68.0:
        return 10.0
    if best < 55.0:
        return -35.0
    return 0.0


def _artist_matches_set(candidate_artist: str, top_artists_norm: set[str]) -> bool:
    if not top_artists_norm:
        return False
    parts = [normalize_music_text(p) for p in re.split(r"[,&]|\band\b|\bfeat\.?\b|\bft\.?\b", candidate_artist)]
    for part in parts:
        if part and part in top_artists_norm:
            return True
    return normalize_music_text(candidate_artist) in top_artists_norm


def score_and_rank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    artist: str | None = None,
    library_track_ids: set[str] | None = None,
    library_uris: set[str] | None = None,
    library_artists_norm: set[str] | None = None,
    top_artists_norm: set[str] | None = None,
    artist_metrics: dict[str, tuple[int, int]] | None = None,
    memory_uri: str | None = None,
    min_title_score: float = 70.0,
) -> list[CandidateScore]:
    """
    Score and rank deduplicated Spotify tracks using strict normalized full-title ratio
    (NOT partial or token-set subset matching) plus Stage 1 tiebreakers & penalties.
    Candidates whose strict title_sim < min_title_score never receive library or memory rescue boosts.
    """
    raw_q_norm = normalize_music_text(query)
    wants_original = bool(re.search(r"\boriginal\b", raw_q_norm))
    clean_query = re.sub(r"\boriginal(?:\s+version|\s+mix)?\b", " ", raw_q_norm).strip() or raw_q_norm
    q_phon = phonetic_key(clean_query)
    requested_terms = _requested_variant_terms(query)
    lib_ids = library_track_ids or set()
    lib_uris = library_uris or set()
    top_art = top_artists_norm or set()
    lib_art = library_artists_norm or set()
    art_metrics = artist_metrics or {}

    deduped, _ = dedupe_spotify_items(candidates, library_track_ids=lib_ids)

    scored: list[CandidateScore] = []
    for idx, item in enumerate(deduped):
        track_id = str(item.get("id") or item.get("track_id") or "").strip()
        uri = str(item.get("uri") or (f"spotify:track:{track_id}" if track_id else "")).strip()
        title = str(item.get("title") or item.get("name") or "").strip()
        if not title or not uri:
            continue

        artist_names = _extract_artist_names(item)
        artist_str = ", ".join(artist_names)
        artist_ids = _extract_artist_ids(item)
        album_obj = item.get("album")
        album_name = str(album_obj.get("name") or "") if isinstance(album_obj, dict) else str(album_obj or "")
        album_type = str(album_obj.get("album_type") or "").lower() if isinstance(album_obj, dict) else ""
        popularity = int(item.get("popularity") or 0)
        search_rank = int(item.get("_search_rank", idx))
        merged_count = int(item.get("_merged_count", 0))

        t_norm_full = normalize_music_text(title)
        t_norm_nofeat = normalize_music_text(strip_feat_suffix(title))
        t_norm_base = normalize_music_text(strip_feat_and_version_words(title))

        # Raw subscores computed explicitly for diagnostics & debugging
        full_ratio_raw = float(fuzz.ratio(clean_query, t_norm_full)) if clean_query and t_norm_full else 0.0
        base_stripped_ratio = float(fuzz.ratio(clean_query, t_norm_base)) if clean_query and t_norm_base else 0.0
        wratio_raw = float(fuzz.WRatio(clean_query, t_norm_full)) if clean_query and t_norm_full else 0.0
        tset_raw = float(fuzz.token_set_ratio(clean_query, t_norm_full)) if clean_query and t_norm_full else 0.0
        part_raw = float(fuzz.partial_ratio(clean_query, t_norm_full)) if clean_query and t_norm_full else 0.0

        # Strict full-title similarity after removing feat/remix/version tags (never uses partial or token_set subset matching)
        strict_title_sim = max(full_ratio_raw, base_stripped_ratio)
        exact_bonus = 10.0 if (t_norm_full == clean_query or t_norm_nofeat == clean_query) else 0.0

        phon_sim = float(fuzz.ratio(q_phon, phonetic_key(t_norm_nofeat))) if q_phon and t_norm_nofeat else 0.0
        phonetic_bonus = 8.0 if (strict_title_sim >= 58.0 and phon_sim >= 82.0) else 0.0

        passes_min_title = strict_title_sim >= float(min_title_score)

        # Popularity (often 0 in Dev Mode) + replacement signals
        pop_score = min(20.0, max(0.0, popularity * 0.20))
        rank_bonus = max(0.0, 14.0 - 1.4 * search_rank)
        album_bonus = 4.0 if album_type == "album" else (-2.0 if album_type == "compilation" else 0.0)

        best_art_pop = 0
        best_followers = 0
        for aid in artist_ids:
            ap, af = art_metrics.get(aid, (0, 0))
            best_art_pop = max(best_art_pop, ap)
            best_followers = max(best_followers, af)
        art_pop_bonus = (best_art_pop * 0.12) + (math.log10(best_followers) if best_followers >= 10 else 0.0)

        top_art_bonus = 20.0 if _artist_matches_set(artist_str, top_art) else 0.0
        art_delta = _compute_artist_delta(artist, artist_str)

        # Hard rule: never let library/memory boost rescue a candidate below min_title_score
        lib_boost = 22.0 if (passes_min_title and (track_id in lib_ids or uri in lib_uris)) else 0.0
        mem_boost = 30.0 if (passes_min_title and memory_uri and uri == memory_uri) else 0.0

        matched_variants = _matched_variant_terms(title, artist_str, album_name)
        penalized = [term for term in matched_variants if term not in requested_terms]
        requested_hits = [term for term in matched_variants if term in requested_terms]
        penalty = 0.0
        if penalized:
            penalty = 45.0 + 15.0 * max(0, len(penalized) - 1)
        requested_variant_bonus = 25.0 if (passes_min_title and requested_hits and not penalized) else 0.0

        total = (
            strict_title_sim
            + exact_bonus
            + phonetic_bonus
            + pop_score
            + rank_bonus
            + album_bonus
            + art_pop_bonus
            + top_art_bonus
            + art_delta
            + lib_boost
            + mem_boost
            + requested_variant_bonus
            - penalty
        )
        scored.append(
            CandidateScore(
                track_id=track_id,
                uri=uri,
                title=title,
                artist=artist_str,
                album=album_name,
                album_type=album_type,
                popularity=popularity,
                search_rank=search_rank,
                merged_count=merged_count,
                full_ratio=round(full_ratio_raw, 2),
                wratio=round(wratio_raw, 2),
                token_set_ratio=round(tset_raw, 2),
                partial_ratio=round(part_raw, 2),
                exact_bonus=round(exact_bonus, 2),
                title_sim=round(strict_title_sim, 2),
                phonetic_sim=round(phon_sim, 2),
                popularity_score=round(pop_score, 2),
                rank_bonus=round(rank_bonus, 2),
                album_bonus=round(album_bonus, 2),
                artist_pop_bonus=round(art_pop_bonus, 2),
                top_artist_bonus=round(top_art_bonus, 2),
                artist_delta=round(art_delta, 2),
                library_boost=round(lib_boost, 2),
                memory_boost=round(mem_boost, 2),
                penalty=round(penalty, 2),
                penalty_tags=penalized,
                total_score=round(total, 2),
            )
        )

    # Penalize unknown uploaders whose title duplicates an established/top-artist/album track
    title_groups: dict[str, list[CandidateScore]] = {}
    for sc in scored:
        if sc.title_sim >= min_title_score and not sc.penalty_tags:
            title_groups.setdefault(normalize_music_text(strip_feat_suffix(sc.title)), []).append(sc)

    for grp in title_groups.values():
        if len(grp) < 2:
            continue
        known_members = [
            c
            for c in grp
            if (
                c.top_artist_bonus > 0
                or c.library_boost > 0
                or _artist_matches_set(c.artist, lib_art)
                or c.popularity >= 50
                or c.artist_pop_bonus >= 8.0
                or (c.album_type == "album" and c.search_rank <= 2)
            )
        ]
        if not known_members:
            continue
        best_known_rank = min(c.search_rank for c in known_members)
        for cand in grp:
            if cand in known_members:
                continue
            if cand.library_boost == 0 and cand.memory_boost == 0 and (
                cand.album_type != "album" or cand.search_rank > best_known_rank + 1
            ):
                cand.uploader_penalty = 30.0
                cand.total_score = round(cand.total_score - 30.0, 2)

    if wants_original:
        clean_only = [c for c in scored if not c.penalty_tags]
        if clean_only:
            scored = clean_only

    scored.sort(key=lambda c: (c.total_score, -c.search_rank, c.title_sim), reverse=True)
    return scored


@dataclass(slots=True)
class LibraryTrack:
    """Cached Spotify user library track record stored in data/music.db."""

    track_id: str
    uri: str
    title: str
    artist: str
    popularity: int = 0
    source_flags: str = ""
    match_score: float = 0.0


class MusicStore:
    """SQLite cache in data/music.db for user library tracks, top artists, sync status, and song memory."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=5.0)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS library_tracks (
                    track_id TEXT PRIMARY KEY,
                    uri TEXT NOT NULL,
                    title TEXT NOT NULL,
                    artist TEXT NOT NULL,
                    norm_title TEXT NOT NULL,
                    norm_artist TEXT NOT NULL,
                    phonetic_title TEXT NOT NULL,
                    phonetic_artist TEXT NOT NULL,
                    popularity INTEGER NOT NULL DEFAULT 0,
                    source_flags TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS top_artists (
                    artist_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    norm_name TEXT NOT NULL,
                    popularity INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS song_memory (
                    heard_norm TEXT PRIMARY KEY,
                    track_uri TEXT NOT NULL,
                    track_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    artist TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sync_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def upsert_top_artists(self, artists: list[dict[str, Any]]) -> int:
        now = time.time()
        count = 0
        with self._connect() as conn:
            for item in artists:
                if not isinstance(item, dict):
                    continue
                aid = str(item.get("id") or item.get("name") or "").strip()
                name = str(item.get("name") or "").strip()
                if not aid or not name:
                    continue
                pop = int(item.get("popularity") or 0)
                conn.execute(
                    """
                    INSERT INTO top_artists (artist_id, name, norm_name, popularity, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(artist_id) DO UPDATE SET
                        name=excluded.name,
                        norm_name=excluded.norm_name,
                        popularity=excluded.popularity,
                        updated_at=excluded.updated_at
                    """,
                    (aid, name, normalize_music_text(name), pop, now),
                )
                count += 1
            conn.commit()
        return count

    def get_top_artists(self) -> list[tuple[str, str]]:
        """Return list of (display_name, norm_name) ordered by latest sync/popularity."""
        with self._connect() as conn:
            rows = conn.execute("SELECT name, norm_name FROM top_artists ORDER BY popularity DESC, name ASC").fetchall()
        return [(str(r[0]), str(r[1])) for r in rows]

    def upsert_library_tracks(self, items: list[dict[str, Any]], source_tag: str) -> int:
        """Insert or merge track items into library_tracks with normalized & phonetic keys."""
        now = time.time()
        count = 0
        with self._connect() as conn:
            for item in items:
                track_obj = item.get("track") if isinstance(item.get("track"), dict) else item
                if not isinstance(track_obj, dict):
                    continue
                track_id = str(track_obj.get("id") or "").strip()
                uri = str(track_obj.get("uri") or (f"spotify:track:{track_id}" if track_id else "")).strip()
                title = str(track_obj.get("name") or track_obj.get("title") or "").strip()
                if not title or not track_id or not uri:
                    continue

                artist = ", ".join(_extract_artist_names(track_obj))
                pop = int(track_obj.get("popularity") or 0)
                existing = conn.execute(
                    "SELECT source_flags FROM library_tracks WHERE track_id = ?",
                    (track_id,),
                ).fetchone()
                flags = set(str(existing[0]).split(",")) if existing and existing[0] else set()
                flags.discard("")
                flags.add(source_tag)
                flags_str = ",".join(sorted(flags))

                conn.execute(
                    """
                    INSERT INTO library_tracks (
                        track_id, uri, title, artist, norm_title, norm_artist,
                        phonetic_title, phonetic_artist, popularity, source_flags, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(track_id) DO UPDATE SET
                        uri=excluded.uri,
                        title=excluded.title,
                        artist=excluded.artist,
                        norm_title=excluded.norm_title,
                        norm_artist=excluded.norm_artist,
                        phonetic_title=excluded.phonetic_title,
                        phonetic_artist=excluded.phonetic_artist,
                        popularity=MAX(library_tracks.popularity, excluded.popularity),
                        source_flags=excluded.source_flags,
                        updated_at=excluded.updated_at
                    """,
                    (
                        track_id,
                        uri,
                        title,
                        artist,
                        normalize_music_text(title),
                        normalize_music_text(artist),
                        phonetic_key(title),
                        phonetic_key(artist),
                        pop,
                        flags_str,
                        now,
                    ),
                )
                count += 1
            conn.commit()
        return count

    def get_library_track_keys(self) -> tuple[set[str], set[str], set[str]]:
        """Return (track_ids, track_uris, normalized_library_artist_names)."""
        with self._connect() as conn:
            rows = conn.execute("SELECT track_id, uri, norm_artist FROM library_tracks").fetchall()
        ids = {str(r[0]) for r in rows}
        uris = {str(r[1]) for r in rows}
        artists: set[str] = set()
        for _, _, a_norm in rows:
            for part in str(a_norm).split():
                if len(part) >= 2:
                    artists.add(part)
            if a_norm:
                artists.add(str(a_norm))
        return ids, uris, artists

    def search_library(
        self,
        query: str,
        artist: str | None = None,
        min_title_score: float = 70.0,
        limit: int = 5,
    ) -> list[LibraryTrack]:
        """Strict library matcher (full-title fuzz.ratio + gated phonetic key, NEVER WRatio)."""
        q_norm = re.sub(r"\boriginal(?:\s+version|\s+mix)?\b", " ", normalize_music_text(query)).strip()
        if not q_norm:
            return []
        q_words = q_norm.split()
        q_phon = phonetic_key(q_norm)
        a_norm = normalize_music_text(artist or "")
        a_phon = phonetic_key(a_norm) if a_norm else ""

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT track_id, uri, title, artist, norm_title, norm_artist, "
                "phonetic_title, phonetic_artist, popularity, source_flags FROM library_tracks"
            ).fetchall()

        hits: list[LibraryTrack] = []
        for track_id, uri, title, cand_artist, n_title, n_artist, p_title, p_artist, pop, flags in rows:
            n_nofeat = normalize_music_text(strip_feat_suffix(str(title)))
            full_sim = max(
                float(fuzz.ratio(q_norm, n_title)) if n_title else 0.0,
                float(fuzz.ratio(q_norm, n_nofeat)) if n_nofeat else 0.0,
            )
            phon_sim = float(fuzz.ratio(q_phon, p_title)) if q_phon and p_title else 0.0
            t_words = n_nofeat.split()
            word_gap_ok = abs(len(q_words) - len(t_words)) <= 2

            # Phonetic similarity only promotes when word lengths align and base title ratio isn't garbage
            phon_qualifies = (phon_sim >= 82.0) and word_gap_ok and (full_sim >= 58.0)
            combined = full_sim
            if phon_qualifies:
                combined = max(full_sim, phon_sim * 0.96)
            if n_title == q_norm or n_nofeat == q_norm:
                combined = min(100.0, combined + 8.0)

            if full_sim < min_title_score and not phon_qualifies:
                continue

            if a_norm:
                art_sim = max(
                    float(fuzz.ratio(a_norm, n_artist)) if n_artist else 0.0,
                    float(fuzz.ratio(a_phon, p_artist)) * 0.95 if a_phon and p_artist else 0.0,
                )
                combined = combined * 0.72 + art_sim * 0.28

            if combined >= float(min_title_score):
                hits.append(
                    LibraryTrack(
                        track_id=track_id,
                        uri=uri,
                        title=title,
                        artist=cand_artist,
                        popularity=int(pop),
                        source_flags=flags,
                        match_score=round(combined, 2),
                    )
                )

        hits.sort(key=lambda h: (h.match_score, h.popularity), reverse=True)
        return hits[:limit]

    def get_memory(self, heard_text: str) -> LibraryTrack | None:
        key = normalize_music_text(heard_text)
        if not key:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT track_uri, track_id, title, artist FROM song_memory WHERE heard_norm = ?",
                (key,),
            ).fetchone()
        if not row:
            return None
        return LibraryTrack(track_id=row[1], uri=row[0], title=row[2], artist=row[3], match_score=100.0)

    def save_memory(self, heard_text: str, track_uri: str, track_id: str, title: str, artist: str) -> None:
        key = normalize_music_text(heard_text)
        if not key or not track_uri:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO song_memory (heard_norm, track_uri, track_id, title, artist, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(heard_norm) DO UPDATE SET
                    track_uri=excluded.track_uri,
                    track_id=excluded.track_id,
                    title=excluded.title,
                    artist=excluded.artist,
                    updated_at=excluded.updated_at
                """,
                (key, track_uri, track_id, title, artist, time.time()),
            )
            conn.commit()

    def clear_memory(self) -> int:
        """Delete all learned heard-text -> track URI entries from song_memory."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM song_memory")
            conn.commit()
            return int(cur.rowcount or 0)

    def get_known_artist_names(self) -> set[str]:
        """Return normalized known artist names from top_artists and library_tracks."""
        artists: set[str] = {norm for _, norm in self.get_top_artists() if norm}
        with self._connect() as conn:
            rows = conn.execute("SELECT artist FROM library_tracks").fetchall()
        for (raw_art,) in rows:
            for part in re.split(r"[,&]|\band\b|\bfeat\.?\b|\bft\.?\b", str(raw_art or "")):
                norm = normalize_music_text(part)
                if len(norm) >= 2:
                    artists.add(norm)
        return artists

    def get_all_artists(self) -> list[tuple[str, str]]:
        """Return unique (display_name, norm_name) pairs from top_artists and library_tracks."""
        by_norm: dict[str, str] = {}
        for display, norm in self.get_top_artists():
            if norm and norm not in by_norm:
                by_norm[norm] = display
        with self._connect() as conn:
            rows = conn.execute("SELECT artist FROM library_tracks").fetchall()
        for (raw_art,) in rows:
            for part in re.split(r"[,&]|\band\b|\bfeat\.?\b|\bft\.?\b", str(raw_art or "")):
                disp = part.strip()
                norm = normalize_music_text(disp)
                if len(norm) >= 2 and norm not in by_norm:
                    by_norm[norm] = disp
        return [(disp, norm) for norm, disp in by_norm.items()]

    def resolve_artist(
        self,
        phrase: str,
        artist_aliases: dict[str, str] | None = None,
    ) -> tuple[str, float] | None:
        """Resolve an artist phrase via artist_aliases and fuzzy+phonetic matching on data/music.db."""
        norm = normalize_music_text(phrase)
        if not norm:
            return None
        bare = re.sub(r"^the\s+", "", norm).strip() or norm

        if artist_aliases:
            for key, target in artist_aliases.items():
                k_norm = normalize_music_text(str(key))
                k_bare = re.sub(r"^the\s+", "", k_norm).strip() or k_norm
                if norm == k_norm or bare == k_bare:
                    return target.strip(), 100.0

        artists = self.get_all_artists()
        if not artists:
            return None

        phon_q = phonetic_key(norm)
        phon_q_bare = phonetic_key(bare)
        best_name: str | None = None
        best_score = 0.0

        for disp, a_norm in artists:
            a_bare = re.sub(r"^the\s+", "", a_norm).strip() or a_norm
            r1 = float(fuzz.ratio(norm, a_norm))
            r2 = float(fuzz.ratio(bare, a_bare))
            phon_a = phonetic_key(a_norm)
            phon_a_bare = phonetic_key(a_bare)
            p1 = float(fuzz.ratio(phon_q, phon_a)) if phon_q and phon_a else 0.0
            p2 = float(fuzz.ratio(phon_q_bare, phon_a_bare)) if phon_q_bare and phon_a_bare else 0.0
            p_max = max(p1, p2)
            base_r = max(r1, r2)
            score = base_r
            if base_r >= 55.0 and p_max >= 78.0:
                score = max(score, p_max * 0.96)
            if norm == a_norm or bare == a_bare:
                score = 100.0
            if score > best_score:
                best_score = score
                best_name = disp

        if best_name is not None and best_score >= 74.0:
            return best_name, round(best_score, 2)
        return None

    def get_tracks_by_artist(self, artist_name: str, limit: int = 10) -> list[LibraryTrack]:
        """Return up to `limit` tracks by artist_name ordered most played (top/recent/liked) first."""
        a_norm = normalize_music_text(artist_name)
        if not a_norm:
            return []
        a_bare = re.sub(r"^the\s+", "", a_norm).strip() or a_norm
        a_phon = phonetic_key(a_bare)

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT track_id, uri, title, artist, norm_artist, phonetic_artist, popularity, source_flags "
                "FROM library_tracks"
            ).fetchall()

        ranked: list[tuple[int, int, float, LibraryTrack]] = []
        for track_id, uri, title, raw_art, n_art, _p_art, pop, flags in rows:
            parts = [
                normalize_music_text(p)
                for p in re.split(r"[,&]|\band\b|\bfeat\.?\b|\bft\.?\b", str(raw_art or ""))
            ]
            parts = [p for p in parts if p] or ([str(n_art)] if n_art else [])
            best_art_sim = 0.0
            for part in parts:
                p_bare = re.sub(r"^the\s+", "", part).strip() or part
                r = max(float(fuzz.ratio(a_norm, part)), float(fuzz.ratio(a_bare, p_bare)))
                ph = float(fuzz.ratio(a_phon, phonetic_key(p_bare))) if a_phon else 0.0
                sim = max(r, ph * 0.96 if r >= 55.0 else 0.0)
                if sim > best_art_sim:
                    best_art_sim = sim
            if best_art_sim < 80.0:
                continue

            flag_set = set(str(flags or "").split(","))
            tier_score = 0
            if "top" in flag_set:
                tier_score += 300
            if "recent" in flag_set:
                tier_score += 150
            if "liked" in flag_set:
                tier_score += 120
            ranked.append(
                (
                    tier_score,
                    int(pop or 0),
                    best_art_sim,
                    LibraryTrack(
                        track_id=str(track_id),
                        uri=str(uri),
                        title=str(title),
                        artist=str(raw_art),
                        popularity=int(pop or 0),
                        source_flags=str(flags or ""),
                        match_score=round(best_art_sim, 2),
                    ),
                )
            )

        ranked.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [item[3] for item in ranked[:limit]]

    def get_known_title_norms(self) -> set[str]:
        """Return normalized known track titles from library_tracks."""
        with self._connect() as conn:
            rows = conn.execute("SELECT norm_title, title FROM library_tracks").fetchall()
        out: set[str] = set()
        for n_title, raw_title in rows:
            if n_title:
                out.add(str(n_title))
            base = normalize_music_text(strip_feat_and_version_words(str(raw_title or "")))
            if base:
                out.add(base)
        return out

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sync_meta (key, value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (key, value, time.time()),
            )
            conn.commit()

    def get_meta(self, key: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM sync_meta WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row else None

    def get_library_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            track_count = conn.execute("SELECT COUNT(*) FROM library_tracks").fetchone()[0]
            artist_count = conn.execute("SELECT COUNT(*) FROM top_artists").fetchone()[0]
            mem_count = conn.execute("SELECT COUNT(*) FROM song_memory").fetchone()[0]
            meta_rows = conn.execute("SELECT key, value FROM sync_meta").fetchall()
        meta = {str(k): str(v) for k, v in meta_rows}
        return {
            "tracks": int(track_count),
            "top_artists": int(artist_count),
            "memory": int(mem_count),
            "meta": meta,
        }
