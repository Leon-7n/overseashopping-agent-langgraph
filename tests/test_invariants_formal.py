from __future__ import annotations

import pytest

from scripts import verify_invariants as vi

Z3_PROVED_CASES = [
    vi.prove_inv01_permission_partition,
    vi.prove_inv02_confirmation_bijection,
    vi.prove_inv03_loop_soft_before_hard,
    vi.prove_inv04_money_arithmetic,
    vi.prove_inv05_prompt_rollout_monotonicity,
    vi.prove_inv06_response_contract_soundness,
    vi.prove_inv07_confirmation_state_machine,
    vi.prove_inv08_search_spec_bounds,
]

LIVE_INVARIANT_CASES = [
    vi.check_inv09_confirmation_agent_state_cancel,
    vi.check_inv10_streaming_guard_whitespace_padding_leak,
    vi.check_inv11_streaming_guard_overswallow_benign_text,
    vi.check_inv12_audit_output_cjk_word_boundary,
    vi.check_inv13_audit_output_empty_user_redis_url,
    vi.check_inv14_sequencing_reset_resurrection,
    vi.check_inv15_sequencing_first_step_create_order,
    vi.check_inv16_loop_detector_empty_streak_early_return,
    vi.check_inv17_drift_reset_resurrection_and_zero_interval,
    vi.check_inv18_money_constructor_bypass,
    vi.check_inv19_projection_single_sku_bypass,
    vi.check_inv20_permission_allow_rules_behavior_check,
    vi.check_inv21_content_filter_json_and_attr_tag,
]


@pytest.mark.parametrize("check_fn", Z3_PROVED_CASES, ids=lambda fn: fn.__name__)
def test_formal_z3_invariants_proved(check_fn) -> None:
    result = check_fn()
    assert result.status == "PROVED", f"{result.id}: {result.detail}"


@pytest.mark.parametrize("check_fn", LIVE_INVARIANT_CASES, ids=lambda fn: fn.__name__)
def test_live_invariants_proved(check_fn) -> None:
    result = check_fn()
    assert result.status == "PROVED", f"{result.id}: {result.detail} | witness={result.witness}"


def test_verify_invariants_cli_strict_passes() -> None:
    assert vi.main([]) == 0
    assert vi.main(["--strict"]) == 0
