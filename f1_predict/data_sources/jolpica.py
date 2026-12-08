from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import httpx


@dataclass(frozen=True)
class JolpicaClient:
    """Adapter around Jolpica-F1's Ergast-compatible REST API."""

    base_url: str = "https://api.jolpi.ca/ergast/f1"
    user_agent: str = "F1PredictPlatform/0.1"
    request_delay_seconds: float = 1.0
    max_retries: int = 4

    def _get_json(
        self,
        client: httpx.Client,
        path: str,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Fetch one Jolpica page, retrying rate-limit responses with backoff."""
        url = f"{self.base_url}/{path.lstrip('/')}"
        params = {"limit": limit, "offset": offset}
        for attempt in range(self.max_retries + 1):
            if self.request_delay_seconds > 0:
                time.sleep(self.request_delay_seconds)
            response = client.get(
                url, params=params, headers={"User-Agent": self.user_agent}
            )
            if response.status_code != 429:
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict):
                    raise TypeError(f"Unexpected Jolpica response from {url}")
                return payload
            if attempt == self.max_retries:
                response.raise_for_status()
            retry_after = response.headers.get("Retry-After")
            delay = min(2 ** (attempt + 1), 120)
            if retry_after and retry_after.isdigit():
                delay = max(delay, float(retry_after))
            print(
                f"Jolpica rate limit (429) for {path} offset={offset}; "
                f"retry {attempt + 1}/{self.max_retries} in {delay:.0f}s",
                flush=True,
            )
            time.sleep(delay)
        raise RuntimeError("Unreachable Jolpica retry state")

    @staticmethod
    def _page_item_count(path: str, page_races: list[dict[str, Any]]) -> int:
        """Count provider records represented by a page, including nested records."""
        if path.endswith("/results/"):
            key = "Results"
        elif path.endswith("/qualifying/"):
            key = "QualifyingResults"
        elif path.endswith("/pitstops/"):
            key = "PitStops"
        elif path.endswith("/laps/"):
            return sum(
                len(lap.get("Timings", []))
                for race in page_races
                for lap in race.get("Laps", [])
                if isinstance(lap, dict) and isinstance(lap.get("Timings", []), list)
            )
        else:
            return len(page_races)
        return sum(
            len(race.get(key, []))
            for race in page_races
            if isinstance(race.get(key, []), list)
        )

    @staticmethod
    def _event_key(race: dict[str, Any]) -> tuple[str, str]:
        season, round_number = race.get("season"), race.get("round")
        if season in (None, "") or round_number in (None, ""):
            raise ValueError("Jolpica race fragment is missing season/round identity")
        return str(season), str(round_number)

    @staticmethod
    def _assert_event_metadata(
        target: dict[str, Any],
        fragment: dict[str, Any],
        collection_key: str,
        event_key: tuple[str, str],
    ) -> None:
        stable_target = {k: v for k, v in target.items() if k != collection_key}
        stable_fragment = {k: v for k, v in fragment.items() if k != collection_key}
        if stable_target != stable_fragment:
            raise ValueError(f"Conflicting Jolpica event metadata for {event_key}")

    @staticmethod
    def _driver_id(record: dict[str, Any], event_key: tuple[str, str]) -> str:
        driver_id = (record.get("Driver") or {}).get("driverId")
        if not driver_id:
            raise ValueError(f"Jolpica record missing Driver.driverId for {event_key}")
        return str(driver_id)

    @staticmethod
    def _merge_race_pages(
        path: str, race_pages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Merge event fragments while rejecting conflicting or duplicate records."""
        suffix_to_key = {
            "/results/": "Results",
            "/qualifying/": "QualifyingResults",
            "/laps/": "Laps",
            "/pitstops/": "PitStops",
        }
        suffix = next((s for s in suffix_to_key if path.endswith(s)), None)
        if suffix is None:
            return race_pages

        collection = suffix_to_key[suffix]
        merged: dict[tuple[str, str], dict[str, Any]] = {}
        seen: dict[tuple[str, str], set[tuple[str, ...]]] = {}

        for fragment in race_pages:
            event = JolpicaClient._event_key(fragment)
            records = fragment.get(collection, [])
            if not isinstance(records, list):
                raise TypeError(f"Expected {collection} list for event {event}")
            if event not in merged:
                merged[event] = dict(fragment)
                merged[event][collection] = []
                seen[event] = set()
            else:
                JolpicaClient._assert_event_metadata(
                    merged[event], fragment, collection, event
                )

            target = merged[event][collection]
            if collection in ("Results", "QualifyingResults"):
                for record in records:
                    driver = JolpicaClient._driver_id(record, event)
                    identity = (driver,)
                    if identity in seen[event]:
                        raise ValueError(
                            f"Duplicate {collection} driver={driver} for {event}"
                        )
                    seen[event].add(identity)
                    target.append(record)

            elif collection == "Laps":
                by_lap = {str(lap["number"]): lap for lap in target}
                for lap in records:
                    if not isinstance(lap, dict) or lap.get("number") in (None, ""):
                        raise ValueError(f"Invalid lap record for {event}")
                    lap_number = str(lap["number"])
                    timings = lap.get("Timings", [])
                    if not isinstance(timings, list):
                        raise TypeError(f"Invalid Timings list for {event}, lap {lap_number}")
                    if lap_number not in by_lap:
                        item = dict(lap)
                        item["Timings"] = []
                        by_lap[lap_number] = item
                        target.append(item)
                    else:
                        item = by_lap[lap_number]
                        left = {k: v for k, v in item.items() if k != "Timings"}
                        right = {k: v for k, v in lap.items() if k != "Timings"}
                        if left != right:
                            raise ValueError(
                                f"Conflicting lap metadata for {event}, lap {lap_number}"
                            )
                    for timing in timings:
                        driver = timing.get("driverId") if isinstance(timing, dict) else None
                        if not driver:
                            raise ValueError(
                                f"Lap timing missing driverId for {event}, lap {lap_number}"
                            )
                        identity = (lap_number, str(driver))
                        if identity in seen[event]:
                            raise ValueError(
                                f"Duplicate lap timing driver={driver} for {event}, "
                                f"lap {lap_number}"
                            )
                        seen[event].add(identity)
                        by_lap[lap_number]["Timings"].append(timing)

            else:
                for record in records:
                    if not isinstance(record, dict):
                        raise TypeError(f"Invalid pit-stop record for {event}")
                    driver, stop = record.get("driverId"), record.get("stop")
                    if driver in (None, "") or stop in (None, ""):
                        raise ValueError(f"Pit-stop missing driverId/stop for {event}")
                    identity = (str(driver), str(stop))
                    if identity in seen[event]:
                        raise ValueError(
                            f"Duplicate pit-stop driver={driver}, stop={stop} for {event}"
                        )
                    seen[event].add(identity)
                    target.append(record)

        output = list(merged.values())
        if collection == "Laps":
            for race in output:
                race["Laps"].sort(key=lambda lap: int(lap["number"]))
        output.sort(key=lambda race: (int(race["season"]), int(race["round"])))
        return output

    def _get_all(self, path: str) -> dict[str, Any]:
        """Fetch all pages, validate provider totals, then merge event fragments."""
        pages: list[dict[str, Any]] = []
        audit: list[dict[str, int]] = []
        first_payload: dict[str, Any] | None = None
        provider_total: int | None = None
        offset, requested_limit = 0, 100

        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            while True:
                payload = self._get_json(
                    client, path, limit=requested_limit, offset=offset
                )
                if first_payload is None:
                    first_payload = payload
                mrdata = payload.get("MRData", {})
                if not isinstance(mrdata, dict):
                    raise TypeError(f"Unexpected MRData payload from {path}")
                races = mrdata.get("RaceTable", {}).get("Races", [])
                if not isinstance(races, list):
                    raise TypeError(f"Unexpected RaceTable.Races payload from {path}")
                try:
                    total = int(mrdata["total"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Missing or invalid Jolpica total for {path}") from exc
                if provider_total is None:
                    provider_total = total
                elif total != provider_total:
                    raise ValueError(
                        f"Jolpica total changed across pages for {path}: "
                        f"{provider_total} != {total}"
                    )
                count = self._page_item_count(path, races)
                if count <= 0 and offset < total:
                    raise RuntimeError(
                        f"Jolpica pagination made no progress for {path} at {offset}/{total}"
                    )
                if offset + count > total:
                    raise ValueError(
                        f"Jolpica page exceeds provider total for {path}: "
                        f"{offset}+{count}>{total}"
                    )
                pages.extend(races)
                audit.append({"offset": offset, "limit": requested_limit, "records": count})
                if offset + count >= total:
                    break
                offset += count

        if first_payload is None or provider_total is None:
            raise RuntimeError(f"Jolpica returned no response for {path}")
        merged = self._merge_race_pages(path, pages)
        result = dict(first_payload)
        result["MRData"] = dict(first_payload["MRData"])
        result["MRData"]["RaceTable"] = dict(first_payload["MRData"]["RaceTable"])
        result["MRData"]["RaceTable"]["Races"] = merged
        result["F1PredictIngestion"] = {
            "pagination": {
                "requested_limit": requested_limit,
                "provider_total_records": provider_total,
                "retrieved_records": sum(page["records"] for page in audit),
                "page_count": len(audit),
                "pages": audit,
            },
            "reconstruction": {
                "event_identity": ["season", "round"],
                "event_count": len(merged),
                "duplicate_records_rejected": True,
                "event_metadata_conflicts_rejected": True,
            },
        }
        return result


    def _get_catalogue(self, path: str, table_key: str, records_key: str) -> dict[str, Any]:
        """Fetch a paginated top-level entity catalogue (not a RaceTable)."""
        pages: list[dict[str, Any]] = []
        first_payload: dict[str, Any] | None = None
        provider_total: int | None = None
        offset, requested_limit = 0, 100

        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            while True:
                payload = self._get_json(client, path, limit=requested_limit, offset=offset)
                if first_payload is None:
                    first_payload = payload
                mrdata = payload.get("MRData", {})
                if not isinstance(mrdata, dict):
                    raise TypeError(f"Unexpected MRData payload from {path}")
                table = mrdata.get(table_key, {})
                if not isinstance(table, dict):
                    raise TypeError(f"Unexpected {table_key} payload from {path}")
                records = table.get(records_key, [])
                if not isinstance(records, list):
                    raise TypeError(f"Expected {records_key} list from {path}")
                try:
                    total = int(mrdata["total"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Missing or invalid Jolpica total for {path}") from exc
                if provider_total is None:
                    provider_total = total
                elif total != provider_total:
                    raise ValueError(f"Jolpica total changed across pages for {path}: {provider_total} != {total}")
                if len(records) == 0 and offset < total:
                    raise RuntimeError(f"Jolpica catalogue pagination made no progress for {path} at {offset}/{total}")
                if offset + len(records) > total:
                    raise ValueError(f"Jolpica catalogue page exceeds provider total for {path}")
                pages.extend(records)
                if offset + len(records) >= total:
                    break
                offset += len(records)

        if first_payload is None or provider_total is None:
            raise RuntimeError(f"Jolpica returned no response for {path}")
        identifiers = []
        id_key = "driverId" if records_key == "Drivers" else "constructorId"
        for record in pages:
            identifier = record.get(id_key) if isinstance(record, dict) else None
            if not identifier:
                raise ValueError(f"Jolpica {records_key} record missing {id_key}")
            identifiers.append(str(identifier))
        if len(identifiers) != len(set(identifiers)):
            raise ValueError(f"Duplicate {id_key} in Jolpica {records_key} catalogue")
        if len(pages) != provider_total:
            raise ValueError(f"Incomplete Jolpica {records_key} catalogue: {len(pages)} != {provider_total}")

        result = dict(first_payload)
        result["MRData"] = dict(first_payload["MRData"])
        result["MRData"][table_key] = dict(first_payload["MRData"][table_key])
        result["MRData"][table_key][records_key] = pages
        result["F1PredictIngestion"] = {
            "catalogue": {
                "endpoint": path,
                "provider_total_records": provider_total,
                "retrieved_records": len(pages),
                "page_count": (provider_total + requested_limit - 1) // requested_limit,
                "duplicate_ids_rejected": True,
            }
        }
        return result

    def get_driver_catalogue(self) -> dict[str, Any]:
        """Return the independent all-time driver identity catalogue."""
        return self._get_catalogue("drivers/", "DriverTable", "Drivers")

    def get_constructor_catalogue(self) -> dict[str, Any]:
        """Return the independent all-time constructor identity catalogue."""
        return self._get_catalogue("constructors/", "ConstructorTable", "Constructors")

    def get_season_schedule(self, year: int) -> dict[str, Any]:
        """Return all races scheduled in a season."""
        return self._get_all(f"{year}/races/")

    def get_season_results(self, year: int) -> dict[str, Any]:
        """Return all driver race results for a season."""
        return self._get_all(f"{year}/results/")

    def get_season_qualifying(self, year: int) -> dict[str, Any]:
        """Return all qualifying results for a season."""
        return self._get_all(f"{year}/qualifying/")

    def get_race_laps(self, year: int, round_number: int) -> dict[str, Any]:
        """Return lap-by-lap timing for one race."""
        return self._get_all(f"{year}/{round_number}/laps/")

    def get_race_pitstops(self, year: int, round_number: int) -> dict[str, Any]:
        """Return pit-stop records for one race."""
        return self._get_all(f"{year}/{round_number}/pitstops/")
