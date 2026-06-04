"""Phase 1 — YouTube data collection and gender inference.

Wraps the YouTube Data API v3 to search for informative short-form videos,
collect their metadata and top-level comments, and infer the (binary, proxy)
gender of each commenter from their display name using ``gender-guesser`` with
a ``genderize.io`` fallback.

The public entry point is the :class:`YouTubeCollector` class. Every step is
also exposed as an independently callable method so the notebook can run the
pipeline piece by piece. Running this module as a script
(``python -m src.collector``) performs a full collection using the parameters
in :mod:`config`.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Iterable

import gender_guesser.detector as gender_detector
import pandas as pd
import requests
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

import config

# Split a handle into chunks on any run of non-alphabetic characters
# (digits, underscores, hyphens, dots, spaces).
_NONALPHA_RE = re.compile(r"[^A-Za-z]+")
# Insert a boundary at lowercase->uppercase transitions to split camelCase
# handles (e.g. "ZaidMustafa" -> "Zaid", "Mustafa").
_CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")


class YouTubeCollector:
    """Collect YouTube videos, comments, and inferred commenter gender.

    The collector tracks estimated quota usage across all API calls and caches
    ``genderize.io`` lookups on disk so reruns do not waste the free-tier
    allowance.

    Args:
        api_key: YouTube Data API v3 key. Defaults to ``config.YOUTUBE_API_KEY``.
        genderize_api_key: Optional genderize.io key. Defaults to
            ``config.GENDERIZE_API_KEY``.

    Raises:
        ValueError: If no YouTube API key is available.
    """

    def __init__(
        self,
        api_key: str | None = None,
        genderize_api_key: str | None = None,
    ) -> None:
        self.api_key: str | None = api_key or config.YOUTUBE_API_KEY
        if not self.api_key:
            raise ValueError(
                "No YouTube API key found. Set YOUTUBE_API_KEY in your .env file "
                "(copy .env.example to .env) or pass api_key= explicitly."
            )
        self.genderize_api_key: str | None = (
            genderize_api_key if genderize_api_key is not None else config.GENDERIZE_API_KEY
        )

        self.youtube = build("youtube", "v3", developerKey=self.api_key, cache_discovery=False)
        self._detector = gender_detector.Detector(case_sensitive=False)

        # Running estimate of consumed quota units (see config for costs).
        self.quota_used: int = 0
        # genderize.io call accounting (free tier is limited per day).
        self.genderize_calls: int = 0

        self._genderize_cache: dict[str, dict[str, Any]] = self._load_genderize_cache()

    # ------------------------------------------------------------------ #
    # Low-level helpers
    # ------------------------------------------------------------------ #
    def _execute_with_retry(self, request: Any) -> dict[str, Any]:
        """Execute a googleapiclient request with exponential-backoff retry.

        Retries on transient HTTP 429 (rate limit) and 503 (service
        unavailable) responses up to ``config.MAX_RETRIES`` times.

        Args:
            request: A googleapiclient request object with an ``execute`` method.

        Returns:
            The parsed JSON response as a dict.

        Raises:
            HttpError: If the request fails with a non-retryable status, or
                retries are exhausted.
        """
        backoff = config.INITIAL_BACKOFF_SECONDS
        for attempt in range(1, config.MAX_RETRIES + 1):
            try:
                return request.execute()
            except HttpError as exc:
                status = getattr(exc.resp, "status", None)
                if status in (429, 503) and attempt < config.MAX_RETRIES:
                    print(
                        f"  [retry {attempt}/{config.MAX_RETRIES}] HTTP {status}; "
                        f"backing off {backoff:.1f}s"
                    )
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                raise

    def _log_progress(self, n_videos: int, n_comments: int) -> None:
        """Print a one-line progress summary including estimated quota usage.

        Args:
            n_videos: Number of videos collected so far.
            n_comments: Number of comments collected so far.
        """
        print(
            f"Collected {n_videos} videos, {n_comments} comments "
            f"(quota used: ~{self.quota_used} units)"
        )

    # ------------------------------------------------------------------ #
    # Video search
    # ------------------------------------------------------------------ #
    def search_videos(
        self,
        query: str,
        max_videos: int = config.MAX_VIDEOS_PER_QUERY,
    ) -> list[str]:
        """Search for short informative videos matching a query.

        Paginates through ``search.list`` results collecting video IDs until
        ``max_videos`` is reached or no further pages are available. Filters to
        short-form (< 4 min) videos of type ``video``.

        Args:
            query: The topic search string.
            max_videos: Maximum number of video IDs to collect for this query.

        Returns:
            A list of unique video ID strings (at most ``max_videos``).
        """
        video_ids: list[str] = []
        page_token: str | None = None

        while len(video_ids) < max_videos:
            request = self.youtube.search().list(
                q=query,
                part="id",
                type=config.SEARCH_TYPE,
                videoDuration=config.VIDEO_DURATION,
                maxResults=config.MAX_RESULTS_PER_PAGE,
                relevanceLanguage=config.RELEVANCE_LANGUAGE,
                regionCode=config.SEARCH_REGION_CODE,
                pageToken=page_token,
            )
            response = self._execute_with_retry(request)
            self.quota_used += config.SEARCH_COST

            for item in response.get("items", []):
                vid = item.get("id", {}).get("videoId")
                if vid:
                    video_ids.append(vid)

            page_token = response.get("nextPageToken")
            if not page_token:
                break

        # Deduplicate while preserving order, then trim to the requested cap.
        seen: set[str] = set()
        unique = [v for v in video_ids if not (v in seen or seen.add(v))]
        return unique[:max_videos]

    def fetch_video_details(self, video_ids: Iterable[str], query: str = "") -> list[dict[str, Any]]:
        """Fetch full metadata for a collection of video IDs.

        Batches IDs in groups of 50 (the ``videos.list`` maximum) and extracts
        snippet, statistics, and content-details fields.

        Args:
            video_ids: Iterable of YouTube video IDs.
            query: The search query that surfaced these videos (stored for
                later topic-level analysis).

        Returns:
            A list of dicts, one per video, with the metadata columns described
            in the project spec.
        """
        ids = list(video_ids)
        records: list[dict[str, Any]] = []

        for start in range(0, len(ids), 50):
            batch = ids[start : start + 50]
            request = self.youtube.videos().list(
                part="snippet,statistics,contentDetails",
                id=",".join(batch),
                maxResults=50,
            )
            response = self._execute_with_retry(request)
            self.quota_used += config.VIDEO_DETAILS_COST

            for item in response.get("items", []):
                snippet = item.get("snippet", {})
                stats = item.get("statistics", {})
                content = item.get("contentDetails", {})
                records.append(
                    {
                        "video_id": item.get("id"),
                        "search_query": query,
                        "title": snippet.get("title"),
                        "description": snippet.get("description"),
                        "channel_id": snippet.get("channelId"),
                        "channel_title": snippet.get("channelTitle"),
                        "publish_date": snippet.get("publishedAt"),
                        # statistics are strings and may be absent (e.g. likes hidden)
                        "view_count": int(stats["viewCount"]) if "viewCount" in stats else None,
                        "like_count": int(stats["likeCount"]) if "likeCount" in stats else None,
                        "comment_count": int(stats["commentCount"]) if "commentCount" in stats else None,
                        "duration": content.get("duration"),
                        "tags": "|".join(snippet.get("tags", [])) if snippet.get("tags") else "",
                        "category_id": snippet.get("categoryId"),
                    }
                )
        return records

    # ------------------------------------------------------------------ #
    # Comment collection
    # ------------------------------------------------------------------ #
    def fetch_comments(
        self,
        video_id: str,
        max_comments: int = config.MAX_COMMENTS_PER_VIDEO,
    ) -> list[dict[str, Any]]:
        """Fetch up to ``max_comments`` top-level comments for one video.

        Paginates ``commentThreads.list``. Videos with comments disabled raise
        ``HttpError 403`` and are silently skipped (an empty list is returned).

        Args:
            video_id: The YouTube video ID.
            max_comments: Maximum number of top-level comments to collect.

        Returns:
            A list of comment record dicts (possibly empty).
        """
        comments: list[dict[str, Any]] = []
        page_token: str | None = None

        while len(comments) < max_comments:
            request = self.youtube.commentThreads().list(
                part="snippet",
                videoId=video_id,
                maxResults=min(config.MAX_RESULTS_PER_PAGE * 2, 100),
                textFormat="plainText",
                order="relevance",
                pageToken=page_token,
            )
            try:
                response = self._execute_with_retry(request)
            except HttpError as exc:
                status = getattr(exc.resp, "status", None)
                if status == 403:
                    # Comments disabled for this video -- skip it quietly.
                    return comments
                if status == 404:
                    return comments
                raise
            self.quota_used += config.COMMENT_THREADS_COST

            for item in response.get("items", []):
                top = item.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
                comments.append(
                    {
                        "comment_id": item.get("id"),
                        "video_id": video_id,
                        "author_display_name": top.get("authorDisplayName"),
                        "author_channel_id": (top.get("authorChannelId") or {}).get("value"),
                        "text_original": top.get("textOriginal"),
                        "like_count": top.get("likeCount"),
                        "reply_count": item.get("snippet", {}).get("totalReplyCount"),
                        "published_at": top.get("publishedAt"),
                        "updated_at": top.get("updatedAt"),
                    }
                )
                if len(comments) >= max_comments:
                    break

            page_token = response.get("nextPageToken")
            if not page_token:
                break

        return comments[:max_comments]

    # ------------------------------------------------------------------ #
    # Gender inference
    # ------------------------------------------------------------------ #
    def _load_genderize_cache(self) -> dict[str, dict[str, Any]]:
        """Load the on-disk genderize.io cache, or start an empty one.

        Returns:
            A dict mapping lowercased first name -> genderize result dict.
        """
        path = config.GENDERIZE_CACHE_JSON
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def _save_genderize_cache(self) -> None:
        """Persist the genderize.io cache to disk."""
        config.GENDERIZE_CACHE_JSON.write_text(
            json.dumps(self._genderize_cache, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _extract_first_name(display_name: str | None) -> str | None:
        """Extract a candidate first name from a display name or @handle.

        Modern YouTube display names are almost always ``@handles`` (e.g.
        ``@ZaidMustafa-lu9pc``, ``@john_doe_92``). This splits the handle into
        chunks on any non-alphabetic separator (digits, ``_``, ``-``, ``.``,
        spaces) and on camelCase boundaries, then returns the first chunk of at
        least two letters as the candidate first name. Returns ``None`` if
        nothing usable remains.

        Args:
            display_name: The commenter's display name.

        Returns:
            A lowercased first-name candidate, or ``None``.

        Examples:
            ``"@ZaidMustafa-lu9pc"`` -> ``"zaid"``;
            ``"@john_doe_92"`` -> ``"john"``;
            ``"@SMUGUY"`` -> ``"smuguy"``.
        """
        if not isinstance(display_name, str) or not display_name:
            return None
        name = display_name.strip().lstrip("@")
        for chunk in _NONALPHA_RE.split(name):
            if not chunk:
                continue
            for piece in _CAMEL_RE.split(chunk):
                if len(piece) >= 2 and piece.isalpha():
                    return piece.lower()
        return None

    def _guess_with_library(self, first_name: str) -> tuple[str, str]:
        """Infer gender from a first name using ``gender-guesser``.

        Maps the library's six-way output onto the project's binary scheme with
        a confidence label.

        Args:
            first_name: A lowercased candidate first name.

        Returns:
            A ``(gender, confidence)`` tuple where gender is
            ``"male"``/``"female"``/``"unknown"`` and confidence is
            ``"high"``/``"low"``/``"none"``.
        """
        # gender-guesser expects a capitalized name for best results.
        raw = self._detector.get_gender(first_name.capitalize())
        if raw == "male":
            return "male", "high"
        if raw == "female":
            return "female", "high"
        if raw == "mostly_male":
            return "male", "low"
        if raw == "mostly_female":
            return "female", "low"
        return "unknown", "none"

    def _guess_with_genderize(self, first_name: str) -> tuple[str, str] | None:
        """Infer gender from a first name using the genderize.io API.

        Results are cached to disk to conserve the free-tier daily allowance.

        Args:
            first_name: A lowercased candidate first name.

        Returns:
            A ``(gender, confidence)`` tuple, or ``None`` if the lookup failed or
            the daily limit was reached. Confidence is ``"high"`` when the API
            probability is >= 0.7, otherwise ``"low"``; an undetermined result
            yields ``("unknown", "none")``.
        """
        if first_name in self._genderize_cache:
            cached = self._genderize_cache[first_name]
        else:
            if self.genderize_calls >= config.GENDERIZE_DAILY_LIMIT:
                return None
            params: dict[str, str] = {"name": first_name}
            if self.genderize_api_key:
                params["apikey"] = self.genderize_api_key
            try:
                resp = requests.get(config.GENDERIZE_API_URL, params=params, timeout=10)
                self.genderize_calls += 1
                if resp.status_code != 200:
                    return None
                cached = resp.json()
                self._genderize_cache[first_name] = cached
            except (requests.RequestException, ValueError):
                return None

        gender = cached.get("gender")
        probability = cached.get("probability") or 0.0
        if gender in ("male", "female"):
            confidence = "high" if probability >= 0.7 else "low"
            return gender, confidence
        return "unknown", "none"

    def infer_gender(self, display_name: str | None) -> dict[str, str]:
        """Infer a commenter's (proxy) gender from their display name.

        Tries ``gender-guesser`` first; if that returns ``unknown``, falls back
        to ``genderize.io``.

        Args:
            display_name: The commenter's display name.

        Returns:
            A dict with keys ``inferred_gender`` (male/female/unknown),
            ``gender_confidence`` (high/low/none), and ``gender_method``
            (``"name_guesser"``/``"genderize_api"``/``"unknown"``).
        """
        first_name = self._extract_first_name(display_name)
        if not first_name:
            return {
                "inferred_gender": "unknown",
                "gender_confidence": "none",
                "gender_method": "unknown",
            }

        gender, confidence = self._guess_with_library(first_name)
        if gender != "unknown":
            return {
                "inferred_gender": gender,
                "gender_confidence": confidence,
                "gender_method": "name_guesser",
            }

        # Fallback to genderize.io for names the library cannot resolve.
        genderize_result = self._guess_with_genderize(first_name)
        if genderize_result is not None:
            gender, confidence = genderize_result
            if gender != "unknown":
                return {
                    "inferred_gender": gender,
                    "gender_confidence": confidence,
                    "gender_method": "genderize_api",
                }

        return {
            "inferred_gender": "unknown",
            "gender_confidence": "none",
            "gender_method": "unknown",
        }

    def annotate_comments_with_gender(
        self, comments: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Add inferred gender columns to a list of comment records in place.

        Args:
            comments: Comment record dicts (each with ``author_display_name``).

        Returns:
            The same list, with ``inferred_gender``, ``gender_confidence`` and
            ``gender_method`` keys added to each record.
        """
        for comment in comments:
            comment.update(self.infer_gender(comment.get("author_display_name")))
        # Persist any newly fetched genderize results.
        self._save_genderize_cache()
        return comments

    # ------------------------------------------------------------------ #
    # Orchestration
    # ------------------------------------------------------------------ #
    def collect(
        self,
        queries: list[str] | None = None,
        max_videos_per_query: int = config.MAX_VIDEOS_PER_QUERY,
        max_comments_per_video: int = config.MAX_COMMENTS_PER_VIDEO,
        save: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Run the full collection pipeline across all topic queries.

        For each query: search videos -> fetch details -> for each video fetch
        comments -> infer gender. Progress (with quota estimate) is printed as
        the run proceeds, and a warning is issued if the daily quota is exceeded.

        Args:
            queries: Topic queries to run. Defaults to ``config.SEARCH_QUERIES``.
            max_videos_per_query: Cap on videos collected per query.
            max_comments_per_video: Cap on comments collected per video.
            save: If True, write the two raw CSVs to ``data/raw/``.

        Returns:
            A ``(videos_df, comments_df)`` tuple.
        """
        queries = queries or config.SEARCH_QUERIES
        all_videos: list[dict[str, Any]] = []
        all_comments: list[dict[str, Any]] = []

        for q_index, query in enumerate(queries, start=1):
            print(f"\n=== Query {q_index}/{len(queries)}: '{query}' ===")
            video_ids = self.search_videos(query, max_videos=max_videos_per_query)
            videos = self.fetch_video_details(video_ids, query=query)
            all_videos.extend(videos)
            print(f"  Found {len(videos)} videos for this query.")

            for v_index, video in enumerate(videos, start=1):
                comments = self.fetch_comments(
                    video["video_id"], max_comments=max_comments_per_video
                )
                self.annotate_comments_with_gender(comments)
                all_comments.extend(comments)

                if v_index % 10 == 0 or v_index == len(videos):
                    self._log_progress(len(all_videos), len(all_comments))

                if self.quota_used >= config.DAILY_QUOTA:
                    print(
                        f"\n!! Estimated quota ({self.quota_used} units) reached the daily "
                        f"limit of {config.DAILY_QUOTA}. Stopping early."
                    )
                    break
            if self.quota_used >= config.DAILY_QUOTA:
                break

        videos_df = pd.DataFrame(all_videos).drop_duplicates(subset="video_id")
        comments_df = pd.DataFrame(all_comments).drop_duplicates(subset="comment_id")

        if save:
            self.save(videos_df, comments_df)

        print("\n=== Collection complete ===")
        self._log_progress(len(videos_df), len(comments_df))
        self._summarize_gender(comments_df)
        return videos_df, comments_df

    @staticmethod
    def _summarize_gender(comments_df: pd.DataFrame) -> None:
        """Print a breakdown of inferred-gender labels in the comment set.

        Args:
            comments_df: The collected comments dataframe.
        """
        if comments_df.empty or "inferred_gender" not in comments_df.columns:
            print("No comments collected; nothing to summarize.")
            return
        counts = comments_df["inferred_gender"].value_counts()
        total = len(comments_df)
        print("Inferred gender breakdown:")
        for label in ("male", "female", "unknown"):
            n = int(counts.get(label, 0))
            print(f"  {label:<8}: {n:>6} ({100 * n / total:.1f}%)")

    @staticmethod
    def save(videos_df: pd.DataFrame, comments_df: pd.DataFrame) -> None:
        """Write the videos and comments dataframes to their raw CSV paths.

        Args:
            videos_df: One row per video.
            comments_df: One row per comment (with gender columns).
        """
        videos_df.to_csv(config.VIDEOS_RAW_CSV, index=False, encoding="utf-8")
        comments_df.to_csv(config.COMMENTS_RAW_CSV, index=False, encoding="utf-8")
        print(f"Saved {len(videos_df)} videos -> {config.VIDEOS_RAW_CSV}")
        print(f"Saved {len(comments_df)} comments -> {config.COMMENTS_RAW_CSV}")


    def reinfer_gender_csv(
        self, comments_csv: Path | None = None, save: bool = True
    ) -> pd.DataFrame:
        """Recompute gender columns on an already-collected comments CSV.

        Useful after improving name extraction or topping up the genderize.io
        allowance, since it re-runs only the (free) gender inference step and
        consumes **no YouTube API quota**.

        Args:
            comments_csv: Path to the comments CSV. Defaults to
                ``config.COMMENTS_RAW_CSV``.
            save: If True, overwrite the CSV in place with the new gender columns.

        Returns:
            The comments dataframe with refreshed ``inferred_gender``,
            ``gender_confidence`` and ``gender_method`` columns.
        """
        path = comments_csv or config.COMMENTS_RAW_CSV
        df = pd.read_csv(path)
        records = df.to_dict("records")
        self.annotate_comments_with_gender(records)
        df = pd.DataFrame(records)
        if save:
            df.to_csv(path, index=False, encoding="utf-8")
            print(f"Re-inferred gender for {len(df)} comments -> {path}")
        self._summarize_gender(df)
        return df


def run_collection() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience entry point: build a collector and run a full collection.

    Returns:
        A ``(videos_df, comments_df)`` tuple.
    """
    collector = YouTubeCollector()
    return collector.collect()


if __name__ == "__main__":
    run_collection()
