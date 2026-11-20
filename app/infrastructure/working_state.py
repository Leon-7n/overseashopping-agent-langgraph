from __future__ import annotations

import hashlib
import json
import re

from app.infrastructure.agent_types import UserMsg
from app.infrastructure.context import ShoppingContext

POLICY_VERSION = 'layered-v4'


def governance(agent):
    state = agent.state.middle_context.setdefault('globex_context', {})
    if state.get('policy_version') != POLICY_VERSION:
        state.update(policy_version=POLICY_VERSION, failures=0)
    return state


def _turn_user_names(messages) -> set[str]:
    ctx = ShoppingContext.current()
    names = {ctx.buyer_id} if ctx else {'buyer'}
    if any(getattr(m, 'role', None) == 'user' and getattr(m, 'name', None) in names for m in messages):
        return names
    if any(getattr(m, 'role', None) == 'user' and getattr(m, 'name', None) == 'commerce_concierge' for m in messages):
        return {'commerce_concierge'}
    return names


def working_hint(work):
    return UserMsg('shopping_state', '<shopping-state>' + json.dumps(work, ensure_ascii=False, separators=(',', ':')) + '</shopping-state>')


_AFTER_SYSTEM_FALLBACK_INDEX = 1


def _anchor_insert_position(messages, source_id: str | None) -> int:
    return next((i + 1 for i, m in enumerate(messages) if m.id == source_id), _AFTER_SYSTEM_FALLBACK_INDEX)


def project_working_hint(messages, work):
    hint = working_hint(work)
    if any(m.name == hint.name and m.get_text_content() == hint.get_text_content() for m in messages):
        return messages
    position = _anchor_insert_position(messages, work.get('source_message_id'))
    return [*messages[:position], hint, *messages[position:]]


def requirement_statements(source):
    statements = []
    for sentence in re.findall(r'[^。；;\n！？!?]+[。；;\n！？!?]?', source):
        questioning = re.search(r'什么|多少|是否|是不是|要不要|能否|哪(?:些|个|一)|回顾|复述|[？?]|吗[。\s]*$', sentence)
        if not questioning:
            statements.append(sentence)
            continue
        for clause in re.split('[，,]', sentence):
            if re.search(r'改为|改成|调整为|提高到|降低到|本次要求', clause) and not re.search(r'什么|多少|是否|是不是|要不要|能否|[？?]|吗', clause):
                statements.append(clause)
    return '；'.join(statements)


def update_working_state(agent, inputs):
    ctx = ShoppingContext.current()
    if ctx is None:
        return
    state = governance(agent)
    work = state.setdefault('working', {'constraints': {}, 'selected': [], 'excluded': [], 'comparisons': [], 'pending': []})
    names = _turn_user_names(inputs)
    buyer_entries = []
    for msg in inputs:
        if getattr(msg, 'name', None) not in names or getattr(msg, 'role', None) != 'user':
            continue
        source = msg.get_text_content()
        if not source:
            continue
        source_id = getattr(msg, 'id', None) or hashlib.sha256(source.encode()).hexdigest()
        buyer_entries.append((source, source_id))
    if not buyer_entries:
        return
    latest_seen = state.get('latest_user_id')
    if latest_seen is not None:
        seen_pos = next((idx for idx, (_, sid) in enumerate(buyer_entries) if sid == latest_seen), None)
        if seen_pos is not None:
            buyer_entries = buyer_entries[seen_pos + 1:]
            if not buyer_entries:
                return
    for source, source_id in buyer_entries:
        state['latest_user_id'] = source_id
        requirements = requirement_statements(source)
        if not work.get('goal') or re.search(r'换个需求|换一类|新的需求|另外买|重新开始|现在想买|接下来买', requirements):
            work.update(goal=source, constraints={}, selected=[], excluded=[], comparisons=[], pending=[])
            work.pop('exclusion_reasons', None)
        work['latest_request'] = source
        work['source_message_id'] = source_id
        budget = re.search(r'(?:预算|不超过|控制在|最多)\s*(?:改为|改成|调整为|提高到|降低到)?\s*(\d+(?:\.\d+)?)\s*(元|人民币|美元|美金|日元|欧元|CNY|USD|JPY|EUR)?', requirements, re.I)
        if budget and (budget.group(2) or budget.group(0).startswith('预算')):
            unit = budget.group(2)
            currency = {'元': 'CNY', '人民币': 'CNY', '美元': 'USD', '美金': 'USD', '日元': 'JPY', '欧元': 'EUR'}.get(unit, unit.upper() if unit else None)
            work['constraints']['budget'] = {'value': budget.group(1), 'currency': currency or '待确认', 'scope': '本次选购', 'source': budget.group(0), 'message_id': source_id}
        country = re.search(r'(?:收货国家|寄到|配送至|发往)\s*(?:[：:]|改为|改成|调整为)?\s*(中国|美国|日本|德国|英国|CN|US|JP|DE|GB)', requirements, re.I)
        if country:
            work['constraints']['destination'] = {'value': {'中国': 'CN', '美国': 'US', '日本': 'JP', '德国': 'DE', '英国': 'GB'}.get(country.group(1), country.group(1).upper()), 'scope': '本次选购', 'source': country.group(0), 'message_id': source_id}
        clauses = [s.strip() for s in re.split('[，,。；;\n]', requirements) if s.strip()]
        attribute_patterns = {
            'capacity': r'\d.*(?:升|[lL]\b)|容量', 'color': r'颜色|黑色|蓝色|深色|浅色',
            'purpose': r'通勤|出差|登山|露营|用途', 'weight': r'轻便|轻量|重量|耐用|抗造',
            'quantity': r'数量|\d+\s*件',
            'material_leather': r'真皮|皮革', 'material_plastic': r'塑料|合成聚合物',
            'material_wool': r'羊毛', 'material_metal': r'金属', 'waterproof': r'防水|防泼水',
        }
        for attribute, pattern in attribute_patterns.items():
            relevant = [clause for clause in clauses if re.search(pattern, clause)]
            if relevant:
                work['constraints'][attribute] = {'source': '；'.join(relevant), 'excerpts': relevant,
                    'message_id': source_id, 'scope': '本次选购；以最新原文为准'}
        ids = re.findall(r'(?<![A-Za-z0-9])P\d+(?:-S\d+)?(?![A-Za-z0-9])', source)
        work['referenced'] = list(dict.fromkeys(ids))
        decision_boundary = r'[。；;\n]|[，,]\s*(?=(?:排除|淘汰|不选|不要|选中|选择|就要|就选|改选|比较|对比)\s*P\d)'
        for clause in re.split(decision_boundary, requirements):
            clause_ids = re.findall(r'(?<![A-Za-z0-9])P\d+(?:-S\d+)?(?![A-Za-z0-9])', clause)
            if not clause_ids:
                continue
            if re.search(r'排除|淘汰|不选|不要\s*P\d', clause):
                work['excluded'] = list(dict.fromkeys([*work.get('excluded', []), *clause_ids]))
                work['selected'] = [x for x in work.get('selected', []) if not any(x == y or x.startswith(y + '-') for y in clause_ids)]
                for identifier in clause_ids:
                    work.setdefault('exclusion_reasons', {})[identifier] = {'source': clause, 'message_id': source_id}
            elif re.search(r'比较|对比', clause):
                work['comparisons'] = clause_ids
            elif re.search(r'(?:选中|选择|就要|就选|改选)\s*P\d', clause):
                previous = [] if re.search(r'改选\s*P\d', clause) else work.get('selected', [])
                work['selected'] = list(dict.fromkeys([*previous, *clause_ids]))
                work['excluded'] = [x for x in work.get('excluded', []) if not any(x == y or y.startswith(x + '-') for y in clause_ids)]
        work['pending'] = ['需按当前工具/账本核验，摘要不构成授权']
