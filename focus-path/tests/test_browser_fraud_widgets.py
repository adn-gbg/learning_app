"""The six fraud widgets. Each pure function is checked against the spec's acceptance value (5.4),
then the widget itself is used in a real browser. All data in them is synthetic."""

import pytest
from playwright.sync_api import expect

from tests.test_browser_widgets import call, open_widget

pytestmark = pytest.mark.browser


# ---------- F-10 follow-the-money ----------


def test_mule_20m_in_and_19_8m_out_gives_99_percent(page, live_server):
    assert call(
        page, live_server, "follow-the-money", "passThroughRatio", 20, 19.8
    ) == pytest.approx(0.99)


def test_money_is_never_created_or_lost_while_it_hops(page, live_server):
    for step in range(4):
        result = call(page, live_server, "follow-the-money", "simulate", step, {})
        assert sum(result["where"].values()) == pytest.approx(20)
    first = call(page, live_server, "follow-the-money", "simulate", 1, {})
    assert first["sentOut"]["m1"] == pytest.approx(19.8)
    assert call(page, live_server, "follow-the-money", "simulate", 0, {})["gone"] == 0


def test_money_reaches_the_cash_out_after_three_hops_unless_frozen_in_time(page, live_server):
    module = "follow-the-money"
    assert call(page, live_server, module, "simulate", 3, {})["gone"] == pytest.approx(
        19.4, abs=0.05
    )
    early = call(page, live_server, module, "simulate", 3, {"m1": 0})
    assert early["gone"] == 0 and early["stillInAccounts"] == pytest.approx(20)
    middle = call(page, live_server, module, "simulate", 3, {"m4": 2})
    assert middle["gone"] == 0
    too_late = call(page, live_server, module, "simulate", 3, {"m4": 3})
    assert too_late["gone"] > 19


def test_follow_the_money_widget_steps_freezes_and_resets(page, live_server):
    widget = open_widget(page, live_server, "F-10")
    readout = widget.locator(".widget-readout")
    expect(readout).to_contain_text("Step 0 of 3")
    widget.get_by_role("button", name="Step", exact=True).click()
    expect(readout).to_contain_text("pass-through 99%")
    widget.get_by_label("Account to freeze").select_option("m4")
    widget.get_by_role("button", name="Step", exact=True).click()
    widget.get_by_role("button", name="Freeze").click()
    expect(readout).to_contain_text("Frozen: Mule 4")
    widget.get_by_role("button", name="Step", exact=True).click()
    expect(readout).to_contain_text("Cashed out and gone: Rp0m")
    widget.get_by_role("button", name="Reset").click()
    expect(readout).to_contain_text("Step 0 of 3")
    expect(readout).not_to_contain_text("Frozen")


def test_follow_the_money_play_runs_to_the_end_by_itself(page, live_server):
    widget = open_widget(page, live_server, "F-10")
    widget.get_by_role("button", name="Play").click()
    expect(widget.locator(".widget-readout")).to_contain_text("Step 3 of 3", timeout=6000)
    expect(widget.get_by_role("button", name="Play")).to_be_visible()


# ---------- F-20 rule-lab ----------

RULE_A = {"newPayee": True, "newDevice": False, "night": False, "minAmount": 5_000_000}
RULE_B = {"newPayee": False, "newDevice": True, "night": True, "minAmount": 0}


def test_a_rule_with_20_frauds_18_also_caught_by_the_other_has_unique_catch_2(page, live_server):
    # Built by hand: 20 frauds that rule A flags, 18 of which rule B also flags.
    rows = [
        {
            "newPayee": True,
            "newDevice": index < 18,
            "night": index < 18,
            "amount": 6_000_000,
            "fraud": True,
        }
        for index in range(20)
    ]
    result = call(page, live_server, "rule-lab", "ruleStats", rows, RULE_A, RULE_B)
    assert result["a"]["frauds"] == 20 and result["overlap"] == 18
    assert result["a"]["uniqueCatch"] == 2 and result["b"]["uniqueCatch"] == 0


def test_the_bundled_table_gives_the_cards_example_for_the_starting_rules(page, live_server):
    rows = call(page, live_server, "rule-lab", "ROWS")
    result = call(page, live_server, "rule-lab", "ruleStats", rows, RULE_A, RULE_B)
    assert (result["a"]["alerts"], result["a"]["frauds"]) == (200, 20)
    assert result["a"]["precision"] == pytest.approx(0.10)
    assert result["a"]["uniqueCatch"] == 2 and result["overlap"] == 18
    assert (result["b"]["alerts"], result["b"]["frauds"]) == (54, 24)
    assert result["totalFraud"] == 34


def test_a_rule_with_no_alerts_has_no_precision_and_a_looser_limit_flags_more(page, live_server):
    rows = call(page, live_server, "rule-lab", "ROWS")
    nothing = {**RULE_A, "minAmount": 20_000_000}
    assert (
        call(page, live_server, "rule-lab", "ruleStats", rows, nothing, RULE_B)["a"]["precision"]
        is None
    )
    looser = {**RULE_A, "minAmount": 0}
    assert (
        call(page, live_server, "rule-lab", "ruleStats", rows, looser, RULE_B)["a"]["alerts"] > 200
    )


def test_the_bundled_amounts_stay_in_their_ranges(page, live_server):
    amounts = [row["amount"] for row in call(page, live_server, "rule-lab", "ROWS")]
    assert min(amounts) >= 50_000 and max(amounts) <= 9_900_000


def test_rule_lab_widget_shows_the_starting_numbers_and_follows_the_edits(page, live_server):
    widget = open_widget(page, live_server, "F-20")
    readout = widget.locator(".widget-readout")
    expect(readout).to_contain_text("Rule A: 200 alerts, 20 fraud, precision 10%, unique catch 2.")
    expect(widget.locator("tbody tr").first).to_contain_text("200")
    widget.get_by_label("Payee is new").uncheck()
    expect(readout).to_contain_text("Rule A: 300 alerts")
    widget.get_by_label("Rule to edit").select_option("B")
    expect(widget.get_by_label("Device is new")).to_be_checked()
    widget.get_by_label("Device is new").uncheck()
    expect(readout).to_contain_text("Rule B: ")
    widget.get_by_role("button", name="Reset").click()
    expect(readout).to_contain_text("Rule A: 200 alerts, 20 fraud, precision 10%, unique catch 2.")
    expect(widget.get_by_label("Rule to edit")).to_have_value("A")


# ---------- F-23 rare-fraud ----------


def test_fraud_rate_point_one_percent_gives_never_fraud_accuracy_99_9_percent(page, live_server):
    assert call(page, live_server, "rare-fraud", "neverFraudAccuracy", 0.001) == pytest.approx(
        0.999
    )


def test_beta_point_one_and_score_point_five_correct_to_about_point_09(page, live_server):
    corrected = call(page, live_server, "rare-fraud", "correctedProbability", 0.1, 0.5)
    assert corrected == pytest.approx(0.0909, abs=0.0005)
    assert round(corrected, 2) == 0.09


def test_keeping_every_genuine_case_changes_nothing(page, live_server):
    assert call(page, live_server, "rare-fraud", "correctedProbability", 1, 0.37) == pytest.approx(
        0.37
    )


def test_the_slider_scale_is_logarithmic_and_precision_collapses_as_fraud_gets_rarer(
    page, live_server
):
    assert call(page, live_server, "rare-fraud", "rateFromSlider", -3) == pytest.approx(0.001)
    common = call(page, live_server, "rare-fraud", "precision", 0.10, 0.8, 0.01)
    rare = call(page, live_server, "rare-fraud", "precision", 0.0001, 0.8, 0.01)
    assert common > 0.85 and rare < 0.01


def test_rare_fraud_widget_shows_the_starting_values_and_follows_the_sliders(page, live_server):
    widget = open_widget(page, live_server, "F-23")
    readout = widget.locator(".widget-readout")
    expect(readout).to_contain_text("Fraud rate 0.1%")
    expect(readout).to_contain_text("99.9% accurate")
    expect(readout).to_contain_text("real probability of about 0.09")
    widget.get_by_label("Fraud rate").fill("-1")
    expect(readout).to_contain_text("Fraud rate 10%")
    expect(readout).to_contain_text("90% accurate")
    widget.get_by_role("button", name="Reset").click()
    expect(readout).to_contain_text("Fraud rate 0.1%")


# ---------- F-24 alert-budget ----------


def test_60_of_100_frauds_worth_300m_of_1bn_gives_recall_60_and_value_30(page, live_server):
    cases = call(page, live_server, "alert-budget", "RANKED_CASES")
    stats = call(page, live_server, "alert-budget", "alertBudgetStats", cases, 300)
    assert (stats["caught"], stats["totalFraud"]) == (60, 100)
    assert stats["caughtAmount"] == 300_000_000 and stats["totalAmount"] == 1_000_000_000
    assert stats["recall"] == pytest.approx(0.60)
    assert stats["valueDetection"] == pytest.approx(0.30)
    assert stats["precision"] == pytest.approx(0.20)


def test_a_bigger_review_budget_never_catches_less_and_all_cases_catch_everything(
    page, live_server
):
    cases = call(page, live_server, "alert-budget", "RANKED_CASES")
    stats = [
        call(page, live_server, "alert-budget", "alertBudgetStats", cases, n)
        for n in (50, 300, 1000, 2000)
    ]
    recalls = [item["recall"] for item in stats]
    assert recalls == sorted(recalls) and recalls[-1] == pytest.approx(1.0)
    assert stats[-1]["valueDetection"] == pytest.approx(1.0)
    assert stats[-1]["precision"] == pytest.approx(0.05)


def test_the_fixture_has_2000_cases_and_no_negative_amounts(page, live_server):
    cases = call(page, live_server, "alert-budget", "RANKED_CASES")
    assert len(cases) == 2000
    assert all(item["amount"] > 0 for item in cases if item["fraud"])


def test_alert_budget_widget_shows_recall_60_value_30_and_follows_the_slider(page, live_server):
    widget = open_widget(page, live_server, "F-24")
    readout = widget.locator(".widget-readout")
    expect(readout).to_contain_text("catches 60 of 100 frauds")
    expect(readout).to_contain_text("recall 60%")
    expect(readout).to_contain_text("a value detection rate of 30%")
    expect(readout).to_contain_text("Rp300m of Rp1,000m")
    widget.get_by_label("Reviews per day").fill("2000")
    expect(readout).to_contain_text("value detection rate of 100%")
    widget.get_by_role("button", name="Reset").click()
    expect(readout).to_contain_text("recall 60%")


# ---------- F-25 policy-tuner ----------


def test_cost_5000_effect_80_percent_p_point_001_checks_10m_and_approves_100k(page, live_server):
    module = "policy-tuner"
    large = call(page, live_server, module, "decide", 10_000_000, 0.001, 5000, 0.8)
    assert large["benefit"] == pytest.approx(8000) and large["action"] == "check"
    small = call(page, live_server, module, "decide", 100_000, 0.001, 5000, 0.8)
    assert small["benefit"] == pytest.approx(80) and small["action"] == "approve"


def test_break_even_amount_is_where_benefit_equals_cost(page, live_server):
    module = "policy-tuner"
    amount = call(page, live_server, module, "breakEvenAmount", 5000, 0.001, 0.8)
    assert amount == pytest.approx(6_250_000)
    assert call(page, live_server, module, "expectedBenefit", amount, 0.001, 0.8) == pytest.approx(
        5000
    )


def test_a_thousand_times_the_amount_is_a_thousand_times_the_benefit(page, live_server):
    module = "policy-tuner"
    small = call(page, live_server, module, "expectedBenefit", 50_000, 0.002, 0.8)
    large = call(page, live_server, module, "expectedBenefit", 50_000_000, 0.002, 0.8)
    assert large == pytest.approx(small * 1000)


def test_policy_tuner_widget_checks_ten_million_then_approves_a_hundred_thousand(page, live_server):
    widget = open_widget(page, live_server, "F-25")
    readout = widget.locator(".widget-readout")
    verdict = widget.locator(".widget-verdict")
    expect(readout).to_contain_text("= Rp8,000")
    expect(verdict).to_have_text("Check it.")
    widget.get_by_label("Payment amount (Rp)").fill("100000")
    expect(readout).to_contain_text("= Rp80")
    expect(verdict).to_have_text("Approve it.")
    widget.get_by_label("Chance of fraud (%)").fill("150")
    expect(readout).to_contain_text("must be between 0 and 100")
    widget.get_by_role("button", name="Reset").click()
    expect(verdict).to_have_text("Check it.")
    expect(widget.get_by_label("Payment amount (Rp)")).to_have_value("10000000")


# ---------- F-30 latency-budget ----------


def test_60_10_30_50_ms_of_a_200_ms_budget_leaves_50(page, live_server):
    assert call(page, live_server, "latency-budget", "timeLeft", [60, 10, 30, 50], 200) == 50
    assert call(page, live_server, "latency-budget", "totalTime", [60, 10, 30, 50]) == 150


def test_the_card_example_is_the_starting_state(page, live_server):
    stages = call(page, live_server, "latency-budget", "STAGES")
    assert [stage["milliseconds"] for stage in stages] == [60, 10, 30, 50]
    assert call(page, live_server, "latency-budget", "BUDGET_MILLISECONDS") == 200


def test_going_over_budget_is_negative_and_called_too_slow(page, live_server):
    left = call(page, live_server, "latency-budget", "timeLeft", [120, 10, 30, 50], 200)
    assert left == -10
    lines = call(
        page,
        live_server,
        "latency-budget",
        "outcome",
        {"left": left, "modelDown": False, "policy": "open"},
    )
    assert len(lines) == 1 and lines[0].startswith("Too slow")


def test_fail_open_lets_the_payment_through_and_fail_closed_stops_it(page, live_server):
    module = "latency-budget"
    open_lines = call(
        page, live_server, module, "outcome", {"left": 50, "modelDown": True, "policy": "open"}
    )
    closed_lines = call(
        page, live_server, module, "outcome", {"left": 50, "modelDown": True, "policy": "closed"}
    )
    assert "goes through" in open_lines[0] and "stopped" in closed_lines[0]
    fine = call(
        page, live_server, module, "outcome", {"left": 50, "modelDown": False, "policy": "open"}
    )
    assert fine == ["The decision is made in time and the payment is judged by rules and model."]


def test_latency_budget_widget_leaves_50_then_goes_over_and_handles_a_failure(page, live_server):
    widget = open_widget(page, live_server, "F-30")
    readout = widget.locator(".widget-readout")
    expect(readout).to_contain_text("Total 150 of 200 ms, leaving 50 ms.")
    widget.get_by_label("Features time").fill("120")
    expect(readout).to_contain_text("10 ms over budget")
    expect(widget.locator(".widget-verdict")).to_contain_text("Too slow")
    widget.get_by_role("button", name="Reset").click()
    widget.get_by_label("Model service is down").check()
    expect(widget.locator(".widget-verdict")).to_contain_text("fail closed")
    widget.get_by_label("If the model fails").select_option("open")
    expect(widget.locator(".widget-verdict")).to_contain_text("goes through")
    widget.get_by_role("button", name="Reset").click()
    expect(readout).to_contain_text("leaving 50 ms")
    expect(widget.get_by_label("If the model fails")).to_have_value("closed")
    expect(widget.get_by_label("Model service is down")).not_to_be_checked()


# ---------- shared checks for the six ----------


@pytest.mark.parametrize(
    ("card_id", "expected_values"),
    [
        ("F-23", [-3, 0.1, 0.5]),
        ("F-24", [300]),
        ("F-30", [60, 30, 10, 50]),
    ],
)
def test_every_fraud_slider_starts_at_its_default(page, live_server, card_id, expected_values):
    """A browser snaps a slider to the nearest step if value is set before min and step."""
    widget = open_widget(page, live_server, card_id)
    if card_id == "F-30":
        widget.get_by_text("More settings").click()
    values = [
        float(widget.locator("input[type=range]").nth(i).input_value())
        for i in range(len(expected_values))
    ]
    assert sorted(values) == pytest.approx(sorted(expected_values))


def test_fraud_widgets_load_only_after_try_it(page, live_server):
    requested = []
    page.on("request", lambda request: requested.append(request.url))
    page.goto(f"{live_server}/card/F-23")
    assert not any("rare-fraud" in url for url in requested)
    page.get_by_role("button", name="Try it").click()
    expect(page.locator("#widget-root .widget-instruction")).to_be_visible()
    assert any("rare-fraud" in url for url in requested)


def test_a_fraud_card_without_a_widget_shows_its_lab_idea_and_no_button(page, live_server):
    page.goto(f"{live_server}/card/F-01")
    assert page.get_by_role("button", name="Try it").count() == 0
    expect(page.get_by_text("Lab idea")).to_be_visible()
    expect(page.get_by_text("Sort the case")).to_be_visible()
