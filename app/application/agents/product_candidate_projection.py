# -*- coding: utf-8 -*-
"""本轮商品投影：精确多 ID 合并保序，普通检索以本轮已核验候选与最终推荐对齐。"""
from __future__ import annotations

import copy
import re

_IDENTIFIER = re.compile(r"(?<![A-Za-z0-9])P\d{4,}(?:-S\d+)?(?![A-Za-z0-9-])")
_SENTENCE_SPLIT = re.compile(r"[。；;!！]+")
_COMMA_SPLIT = re.compile(r"[，,]+")
_BOLD_HEADING = re.compile(r"^\*\*[^*\n]{1,48}\*\*[:：]?$")
_EXCLUDED_SECTION_MARKERS = (
    "被约束", "被过滤", "不可售", "不满足", "暂不推荐", "不推荐", "已排除",
    "not recommended", "excluded", "filtered out",
)
_NEGATIVE_CLAUSE_MARKERS = (
    "不推荐", "不建议", "未推荐", "未入选", "略过", "排除", "不考虑", "不符合",
    "不予推荐", "暂不考虑", "不作为推荐", "被约束", "被过滤", "不可售", "不满足",
    "不属于", "不适合", "超预算",
    "not recommended", "excluded", "filtered out", "does not match", "skipped",
)


def _extract_recommended_product_ids(final_text: str, verified_ids: set[str]) -> list[str]:
    in_excluded_section = False
    recommended: list[str] = []
    seen: set[str] = set()
    for raw_line in final_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        is_heading = line.startswith("#") or _BOLD_HEADING.match(line) is not None
        if is_heading:
            lowered_heading = line.casefold()
            in_excluded_section = any(marker in lowered_heading for marker in _EXCLUDED_SECTION_MARKERS)
            continue
        if in_excluded_section:
            continue
        for sentence in _SENTENCE_SPLIT.split(line):
            grouped: list[tuple[list[str], str]] = []
            for part in _COMMA_SPLIT.split(sentence):
                chunk = part.strip()
                if not chunk:
                    continue
                pids = [token.split("-S", 1)[0] for token in _IDENTIFIER.findall(chunk.upper())]
                if pids:
                    grouped.append((pids, chunk))
                elif grouped:
                    prev_pids, prev_text = grouped[-1]
                    grouped[-1] = (prev_pids, f"{prev_text}，{chunk}")
            for pids, clause in grouped:
                verified_in_clause = [pid for pid in pids if pid in verified_ids]
                if not verified_in_clause:
                    continue
                lowered_clause = clause.casefold()
                if any(marker in lowered_clause for marker in _NEGATIVE_CLAUSE_MARKERS):
                    continue
                for pid in verified_in_clause:
                    if pid not in seen:
                        seen.add(pid)
                        recommended.append(pid)
    return recommended


def _apply_result_refs(result: dict, refs: list[str]) -> None:
    merged = list(dict.fromkeys(refs))
    # 合并结果没有单个原工具引用能代表全部事实，不能误指最后完成的那张卡。
    result.pop("result_ref", None)
    if merged:
        result["result_refs"] = merged
        if len(merged) == 1:
            result["result_ref"] = merged[0]
    else:
        result.pop("result_refs", None)


class ProductCandidateProjection:
    def __init__(self, raw_query: str):
        self.identifiers = list(dict.fromkeys(_IDENTIFIER.findall(raw_query.upper())))
        self._product_order = list(dict.fromkeys(identifier.split("-S", 1)[0] for identifier in self.identifiers))
        self._has_specific_sku = any("-S" in identifier for identifier in self.identifiers)
        self._merge_exact = len(self._product_order) > 1
        self._cards: dict[str, dict] = {}
        self._references: dict[str, list[str]] = {}
        self._verified_pool: dict[str, dict] = {}
        self._verified_refs: dict[str, list[str]] = {}
        self.has_result = False
        self.result: dict | None = None

    def _evict_filtered_out(self, payload: dict) -> None:
        for rejected in payload.get("filtered_out", []):
            if isinstance(rejected, dict):
                product = str(rejected.get("product_id", "")).upper()
                self._cards.pop(product, None)
                self._references.pop(product, None)
                self._verified_pool.pop(product, None)
                self._verified_refs.pop(product, None)

    def _rank(self, card):
        product = card["product_id"].upper()
        identifiers = [identifier for identifier in self.identifiers if identifier.split("-S", 1)[0] == product]
        specific = [identifier for identifier in identifiers if "-S" in identifier]
        # 指定 SKU 时不能把同商品默认 SKU 的价格和图片口径冒充为请求的规格。
        if specific:
            selected = str(card.get("default_sku_id") or "").upper()
            return self.identifiers.index(selected) if selected in specific else None
        return self.identifiers.index(product) if product in identifiers else None

    def apply(self, payload: dict) -> bool:
        """只消费完整 product_search_tool.result；无命中信息的错误不伪装成空检索。"""
        if not isinstance(payload, dict) or payload.get("tool") != "product_search_tool":
            return False
        hits = payload.get("hits")
        if not isinstance(hits, list) or any(not isinstance(card, dict) or not isinstance(card.get("product_id"), str) for card in hits):
            return False
        self.has_result = True
        result = copy.deepcopy(payload)
        result.pop("tool", None)
        refs = [ref for ref in [payload.get("result_ref"), *payload.get("result_refs", [])] if isinstance(ref, str) and ref]
        self._evict_filtered_out(payload)
        if not self._merge_exact and self._has_specific_sku and payload.get("recall_strategy") == "exact_id_lookup":
            hits = [card for card in hits if self._rank(card) is not None]
            result["hits"] = copy.deepcopy(hits)
            result["hit_count"] = len(hits)
            result["total_candidates"] = len(hits)
        for card in hits:
            product = card["product_id"].upper()
            self._verified_pool[product] = copy.deepcopy(card)
            self._verified_refs[product] = list(dict.fromkeys(refs))
        if not self._merge_exact or payload.get("recall_strategy") != "exact_id_lookup" or not hits:
            # 流式展示按最新结果即时刷新；本轮已核验非空候选留在 _verified_pool 供最终回答对齐。
            self._cards.clear()
            self._references.clear()
            self.result = result
            return True

        accepted = [card for card in hits if self._rank(card) is not None]
        if not accepted:
            self._cards.clear()
            self._references.clear()
        for card in accepted:
            product = card["product_id"].upper()
            old = self._cards.get(product)
            if old is not None and self._rank(old) < self._rank(card):
                continue
            self._cards[product] = copy.deepcopy(card)
            self._references[product] = list(dict.fromkeys(refs))
        ordered = [product for product in self._product_order if product in self._cards]
        result["hits"] = [copy.deepcopy(self._cards[product]) for product in ordered]
        result["hit_count"] = len(ordered)
        result["total_candidates"] = len(ordered)
        result["requested_identifiers"] = list(self.identifiers)
        _apply_result_refs(result, [ref for product in ordered for ref in self._references.get(product, [])])
        self.result = result
        return True

    def reconcile_with_reply(self, final_text: str) -> bool:
        """按最终回答中正向推荐的已核验商品 ID 对齐展示卡片，避免并行检索覆盖造成图文不符。"""
        if not self.has_result or self.result is None or self._merge_exact or not final_text or not self._verified_pool:
            return False
        recommended = _extract_recommended_product_ids(final_text, set(self._verified_pool))
        if not recommended:
            return False
        aligned = [copy.deepcopy(self._verified_pool[pid]) for pid in recommended]
        self.result["hits"] = aligned
        self.result["hit_count"] = len(aligned)
        self.result["total_candidates"] = len(aligned)
        _apply_result_refs(self.result, [ref for pid in recommended for ref in self._verified_refs.get(pid, [])])
        return True
