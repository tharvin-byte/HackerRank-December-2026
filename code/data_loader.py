"""Deterministic SQLite & brief loader with strict as_of and effective_on cutoffs.

Rules enforced here:
- NEVER returns any row with reported_on > as_of.
- Active ad_limit requires BOTH reported_on <= as_of AND effective_on <= as_of.
- Future-effective limits that were already reported (reported_on <= as_of < effective_on)
  are kept separately as upcoming_limits so they cannot accidentally override today's cap.
- Deduplicates multi-snapshot outcome_reports and secondary_reports to the latest
  reported_on <= as_of per (delivery_id, event/metric).
- Harvests explicit IDs referenced in question text (including peer deliveries on
  case_id IS NULL scopes).
"""

from __future__ import annotations

import csv
import glob
import os
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from schemas import ActiveLimitInfo


ID_PATTERNS = {
    "delivery_ids": re.compile(r"\bdelivery_\d+\b"),
    "ad_ids": re.compile(r"\bad_\d+\b"),
    "scope_ids": re.compile(r"\bscope_\d+\b"),
    "ab_test_ids": re.compile(r"\bab-test_\d+\b"),
    "limit_ids": re.compile(r"\bad-limit_\d+\b"),
}


@dataclass
class CaseBundle:
    """All strictly pre-cutoff evidence harvested deterministically for one case_id."""
    request: Dict[str, Any]
    brief_path: Optional[str]
    brief_text: str
    scopes: List[Dict[str, Any]]
    ads: Dict[str, Dict[str, Any]]  # ad_id -> ad row (campaign + peer)
    deliveries: List[Dict[str, Any]]  # deliveries in this case's scopes
    outcome_reports: Dict[str, Dict[str, Dict[str, Any]]]  # delivery_id -> event -> latest row <= as_of
    secondary_reports: Dict[str, Dict[str, Dict[str, Any]]]  # delivery_id -> metric -> latest row <= as_of
    ad_limits: Dict[Tuple[str, str], ActiveLimitInfo]  # (scope_id, ad_id) -> ActiveLimitInfo
    ab_tests: Dict[str, List[Dict[str, Any]]]  # comparison_id -> rows <= as_of
    video_segments: Dict[str, List[Dict[str, Any]]]  # delivery_id -> rows <= as_of
    referenced_peer_deliveries: List[Dict[str, Any]] = field(default_factory=list)
    referenced_peer_scopes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    referenced_peer_outcomes: Dict[str, Dict[str, Dict[str, Any]]] = field(default_factory=dict)
    referenced_peer_secondary: Dict[str, Dict[str, Dict[str, Any]]] = field(default_factory=dict)
    explicit_ids_in_question: Dict[str, List[str]] = field(default_factory=dict)


class DatasetLoader:
    """Read-only deterministic accessor for the HackerRank Orchestrate dataset."""

    def __init__(self, dataset_dir: str) -> None:
        self.dataset_dir = os.path.abspath(dataset_dir)
        self._brief_index: Dict[str, Tuple[str, str]] = self._index_briefs()

    def _connect(self, db_name: str) -> sqlite3.Connection:
        path = os.path.join(self.dataset_dir, db_name)
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def _query(self, db_name: str, sql: str, params: Tuple[Any, ...] = ()) -> List[Dict[str, Any]]:
        conn = self._connect(db_name)
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def _index_briefs(self) -> Dict[str, Tuple[str, str]]:
        idx: Dict[str, Tuple[str, str]] = {}
        pat = re.compile(r"`(campaign_\d+)`")
        for path in sorted(glob.glob(os.path.join(self.dataset_dir, "campaign_briefs", "*.md"))):
            with open(path, encoding="utf-8") as f:
                text = f.read()
            m = pat.search(text)
            if m:
                idx[m.group(1)] = (path, text)
        return idx

    def load_requests(self, filename: str = "marketing_requests.csv") -> List[Dict[str, Any]]:
        path = os.path.join(self.dataset_dir, filename)
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    @staticmethod
    def _extract_explicit_ids(question: str) -> Dict[str, List[str]]:
        return {k: sorted(set(pat.findall(question or ""))) for k, pat in ID_PATTERNS.items()}

    @staticmethod
    def _dedupe_latest_by_reported_on(
        rows: List[Dict[str, Any]],
        key_fn,
        id_col: str,
    ) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Keep the latest snapshot <= as_of per (delivery_id, subkey).

        Ties on reported_on break deterministically by numeric suffix of id_col.
        """
        grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}

        def _id_num(val: str) -> int:
            m = re.search(r"(\d+)$", val or "")
            return int(m.group(1)) if m else 0

        for row in rows:
            k = key_fn(row)
            prev = grouped.get(k)
            if prev is None:
                grouped[k] = row
            else:
                cur_rank = (row["reported_on"], _id_num(row[id_col]))
                prev_rank = (prev["reported_on"], _id_num(prev[id_col]))
                if cur_rank > prev_rank:
                    grouped[k] = row

        nested: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for (did, subk), row in grouped.items():
            nested.setdefault(did, {})[subk] = row
        return nested

    @staticmethod
    def _resolve_ad_limits(
        rows: List[Dict[str, Any]],
        as_of: str,
    ) -> Dict[Tuple[str, str], ActiveLimitInfo]:
        """Resolve active ad_limit per (scope_id, ad_id) using BOTH reported_on and effective_on.

        - Rows with reported_on > as_of are strictly ignored (never loaded).
        - Active rows satisfy reported_on <= as_of AND effective_on <= as_of.
        - Among active rows, pick the latest by (effective_on, reported_on, numeric limit_id).
        - Earlier active rows are preserved in superseded_limits.
        - Rows with reported_on <= as_of AND effective_on > as_of are stored in upcoming_limits.
        """
        def _id_num(val: str) -> int:
            m = re.search(r"(\d+)$", val or "")
            return int(m.group(1)) if m else 0

        by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for r in rows:
            if r["reported_on"] > as_of:
                continue  # defense-in-depth cutoff guard
            by_pair.setdefault((r["scope_id"], r["ad_id"]), []).append(r)

        resolved: Dict[Tuple[str, str], ActiveLimitInfo] = {}
        for (sid, aid), pair_rows in by_pair.items():
            eligible_now = [r for r in pair_rows if r["effective_on"] <= as_of]
            upcoming = sorted(
                [r for r in pair_rows if r["effective_on"] > as_of],
                key=lambda r: (r["effective_on"], r["reported_on"], _id_num(r["limit_id"])),
            )
            eligible_now.sort(
                key=lambda r: (r["effective_on"], r["reported_on"], _id_num(r["limit_id"]))
            )
            active = eligible_now[-1] if eligible_now else None
            superseded = eligible_now[:-1] if len(eligible_now) > 1 else []
            resolved[(sid, aid)] = ActiveLimitInfo(
                scope_id=sid,
                ad_id=aid,
                active_limit=active,
                superseded_limits=superseded,
                upcoming_limits=upcoming,
            )
        return resolved

    def _fetch_reports_for_deliveries(
        self, delivery_ids: List[str], as_of: str
    ) -> Tuple[
        Dict[str, Dict[str, Dict[str, Any]]],
        Dict[str, Dict[str, Dict[str, Any]]],
    ]:
        if not delivery_ids:
            return {}, {}
        ph = ",".join("?" * len(delivery_ids))
        out_rows = self._query(
            "outcome_reports.sqlite",
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({ph}) AND reported_on <= ?",
            (*delivery_ids, as_of),
        )
        sec_rows = self._query(
            "secondary_reports.sqlite",
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({ph}) AND reported_on <= ?",
            (*delivery_ids, as_of),
        )
        outcomes = self._dedupe_latest_by_reported_on(
            out_rows, key_fn=lambda r: (r["delivery_id"], r["event"]), id_col="report_id"
        )
        secondary = self._dedupe_latest_by_reported_on(
            sec_rows, key_fn=lambda r: (r["delivery_id"], r["metric"]), id_col="report_id"
        )
        return outcomes, secondary

    def load_case(self, request: Dict[str, Any]) -> CaseBundle:
        case_id = request["case_id"]
        campaign_id = request["campaign_id"]
        as_of = request["as_of"]
        question = request.get("question", "")

        brief_path, brief_text = self._brief_index.get(campaign_id, (None, ""))
        explicit_ids = self._extract_explicit_ids(question)

        # 1. Scopes for this case_id
        scopes = self._query(
            "case_scopes.sqlite",
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        )
        scope_ids = [s["scope_id"] for s in scopes]

        # 2. Ads for this campaign (both campaign and peer)
        ad_rows = self._query(
            "ads.sqlite",
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
            (campaign_id,),
        )
        ads: Dict[str, Dict[str, Any]] = {a["ad_id"]: a for a in ad_rows}

        # 3. Deliveries for this case's scopes (delivery_date <= as_of)
        deliveries: List[Dict[str, Any]] = []
        if scope_ids:
            ph = ",".join("?" * len(scope_ids))
            deliveries = self._query(
                "delivery_report.sqlite",
                f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
                (*scope_ids, as_of),
            )
        delivery_ids = [d["delivery_id"] for d in deliveries]

        # Ensure any ad referenced by a delivery is in ads dict
        missing_ads = [d["ad_id"] for d in deliveries if d["ad_id"] not in ads]
        if missing_ads:
            ph_a = ",".join("?" * len(missing_ads))
            for a in self._query("ads.sqlite", f"SELECT * FROM ads WHERE ad_id IN ({ph_a})", tuple(missing_ads)):
                ads[a["ad_id"]] = a

        # 4. Outcome & secondary reports strictly <= as_of
        outcome_reports, secondary_reports = self._fetch_reports_for_deliveries(delivery_ids, as_of)

        # 5. Ad limits strictly reported_on <= as_of, then resolved with effective_on <= as_of
        ad_limits: Dict[Tuple[str, str], ActiveLimitInfo] = {}
        if scope_ids:
            ph = ",".join("?" * len(scope_ids))
            limit_rows = self._query(
                "ad_limits.sqlite",
                f"SELECT * FROM ad_limits WHERE scope_id IN ({ph}) AND reported_on <= ?",
                (*scope_ids, as_of),
            )
            ad_limits = self._resolve_ad_limits(limit_rows, as_of)

        # 6. Completed A/B tests strictly reported_on <= as_of
        ab_tests: Dict[str, List[Dict[str, Any]]] = {}
        if delivery_ids:
            ph_d = ",".join("?" * len(delivery_ids))
            ab_rows = self._query(
                "ab_tests.sqlite",
                f"SELECT * FROM ab_tests WHERE delivery_id IN ({ph_d}) AND reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id",
                (*delivery_ids, as_of),
            )
            for r in ab_rows:
                ab_tests.setdefault(r["comparison_id"], []).append(r)

        # 7. Video segment metrics strictly reported_on <= as_of
        video_segments: Dict[str, List[Dict[str, Any]]] = {}
        if delivery_ids:
            ph_d = ",".join("?" * len(delivery_ids))
            vs_rows = self._query(
                "video_segment_metrics.sqlite",
                f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({ph_d}) AND reported_on <= ? ORDER BY delivery_id, segment_start_ms",
                (*delivery_ids, as_of),
            )
            for r in vs_rows:
                video_segments.setdefault(r["delivery_id"], []).append(r)

        # 8. Harvest explicit peer deliveries referenced in question (or peer ads for campaign)
        extra_dids = [d for d in explicit_ids["delivery_ids"] if d not in delivery_ids]
        peer_ad_ids = [a["ad_id"] for a in ads.values() if a["ad_source"] == "peer"]
        ref_peer_deliveries: List[Dict[str, Any]] = []
        ref_peer_scopes: Dict[str, Dict[str, Any]] = {}
        seen_peer_dids = set()

        if extra_dids:
            ph_ed = ",".join("?" * len(extra_dids))
            for d in self._query(
                "delivery_report.sqlite",
                f"SELECT * FROM delivery_report WHERE delivery_id IN ({ph_ed}) AND delivery_date <= ?",
                (*extra_dids, as_of),
            ):
                if d["delivery_id"] not in seen_peer_dids:
                    ref_peer_deliveries.append(d)
                    seen_peer_dids.add(d["delivery_id"])

        if peer_ad_ids:
            ph_pa = ",".join("?" * len(peer_ad_ids))
            for d in self._query(
                "delivery_report.sqlite",
                f"SELECT * FROM delivery_report WHERE ad_id IN ({ph_pa}) AND delivery_date <= ? ORDER BY delivery_id",
                (*peer_ad_ids, as_of),
            ):
                if d["delivery_id"] not in seen_peer_dids and d["delivery_id"] not in delivery_ids:
                    ref_peer_deliveries.append(d)
                    seen_peer_dids.add(d["delivery_id"])

        peer_sids = sorted({d["scope_id"] for d in ref_peer_deliveries})
        if peer_sids:
            ph_ps = ",".join("?" * len(peer_sids))
            for s in self._query(
                "case_scopes.sqlite",
                f"SELECT * FROM case_scopes WHERE scope_id IN ({ph_ps})",
                tuple(peer_sids),
            ):
                ref_peer_scopes[s["scope_id"]] = s

        peer_dids = [d["delivery_id"] for d in ref_peer_deliveries]
        peer_outcomes, peer_secondary = self._fetch_reports_for_deliveries(peer_dids, as_of)

        return CaseBundle(
            request=request,
            brief_path=brief_path,
            brief_text=brief_text,
            scopes=scopes,
            ads=ads,
            deliveries=deliveries,
            outcome_reports=outcome_reports,
            secondary_reports=secondary_reports,
            ad_limits=ad_limits,
            ab_tests=ab_tests,
            video_segments=video_segments,
            referenced_peer_deliveries=ref_peer_deliveries,
            referenced_peer_scopes=ref_peer_scopes,
            referenced_peer_outcomes=peer_outcomes,
            referenced_peer_secondary=peer_secondary,
            explicit_ids_in_question=explicit_ids,
        )
