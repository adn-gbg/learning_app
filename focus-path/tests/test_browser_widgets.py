"""The 12 AI widgets (the fraud ones: test_browser_fraud_widgets.py). Each pure function is
checked against the spec's acceptance value (5.2), then the widget is used in a real browser."""

import re

import pytest
from playwright.sync_api import expect

from app.widgets import WIDGET_SLUGS

pytestmark = pytest.mark.browser


def call(page, live_server, slug, function_name, *arguments):
    """Run one exported function of a widget module in the browser and return its result."""
    if not page.url.startswith(live_server):
        page.goto(f"{live_server}/")
    return page.evaluate(
        """async ([slug, functionName, functionArguments]) => {
            const module = await import(`/static/js/widgets/${slug}.js`);
            const exported = module[functionName];
            return typeof exported === "function" ? exported(...functionArguments) : exported;
        }""",
        [slug, function_name, list(arguments)],
    )


def open_widget(page, live_server, card_id):
    page.goto(f"{live_server}/card/{card_id}")
    page.get_by_role("button", name="Try it").click()
    widget = page.locator("#widget-root")
    expect(widget).to_be_visible()
    expect(widget.locator(".widget-readout")).not_to_be_empty()
    return widget


# ---------- M-09 gradient-ball ----------


def test_gradient_one_step_from_zero_at_rate_point_one_gives_point_six(page, live_server):
    assert call(page, live_server, "gradient-ball", "gradientStep", 0, 0.1) == pytest.approx(0.6)


def test_gradient_rate_one_point_one_diverges(page, live_server):
    path = call(page, live_server, "gradient-ball", "walk", 0, 1.1, 15)
    distances = [abs(x - 3) for x in path]
    assert all(later > earlier for earlier, later in zip(distances, distances[1:], strict=False))
    assert call(page, live_server, "gradient-ball", "walk", 0, 0.1, 15)[-1] == pytest.approx(
        3, abs=0.2
    )


def test_gradient_widget_steps_and_says_when_it_diverges(page, live_server):
    widget = open_widget(page, live_server, "M-09")
    widget.get_by_role("button", name="Step", exact=True).click()
    expect(widget.locator(".widget-readout")).to_contain_text("Step 1: x = 0.6")
    widget.locator("input[type=range]").fill("1.1")
    widget.get_by_role("button", name="Run 15 steps").click()
    expect(widget.locator(".widget-readout")).to_contain_text("Diverging")
    widget.get_by_role("button", name="Reset").click()
    expect(widget.locator(".widget-readout")).to_contain_text("Step 0: x = 0")


# ---------- M-12 base-rate-dots ----------


def test_base_rate_point_one_percent_recall_99_false_alarms_1_gives_about_9_percent(
    page, live_server
):
    result = call(page, live_server, "base-rate-dots", "precision", 0.001, 0.99, 0.01)
    assert result == pytest.approx(0.090, abs=0.001)


def test_base_rate_dots_add_up_to_1000(page, live_server):
    counts = call(page, live_server, "base-rate-dots", "dotCounts", 0.001, 0.99, 0.01)
    assert (
        counts["caught"] + counts["missed"] + counts["falseAlarms"] + counts["healthyCleared"]
        == 1000
    )
    assert (counts["caught"], counts["falseAlarms"]) == (1, 10)


def test_base_rate_widget_shows_about_9_percent_and_a_grid_of_1000_dots(page, live_server):
    widget = open_widget(page, live_server, "M-12")
    expect(widget.locator(".widget-readout")).to_contain_text("precision) is 9%")
    assert widget.locator("svg circle, svg rect").count() == 1000


# ---------- M-15 eval-confidence ----------


def test_eval_confidence_40_of_50_gives_point_80_plus_or_minus_point_11(page, live_server):
    result = call(page, live_server, "eval-confidence", "interval", 40, 50)
    assert result["rate"] == pytest.approx(0.80)
    assert round(result["margin"], 2) == 0.11


def test_eval_confidence_overlap_says_cannot_tell_and_gap_says_clear(page, live_server):
    module = "eval-confidence"
    close = [call(page, live_server, module, "interval", c, 50) for c in (40, 35)]
    far = [call(page, live_server, module, "interval", c, 500) for c in (400, 350)]
    assert call(page, live_server, module, "compare", *close) == "cannot tell yet"
    assert call(page, live_server, module, "compare", *far) == "clear difference"


def test_eval_confidence_widget_updates_the_verdict(page, live_server):
    widget = open_widget(page, live_server, "M-15")
    expect(widget.locator(".widget-readout")).to_contain_text("A 0.80 \u00b1 0.11")
    expect(widget.locator(".widget-verdict")).to_have_text("Cannot tell yet.")
    for label, value in [
        ("Model A total", "500"),
        ("Model A correct", "400"),
        ("Model B total", "500"),
        ("Model B correct", "350"),
    ]:
        widget.get_by_label(label).fill(value)
    expect(widget.locator(".widget-verdict")).to_have_text("Clear difference.")
    widget.get_by_label("Model A correct").fill("900")
    expect(widget.locator(".widget-readout")).to_contain_text("Correct must be between")


# ---------- E-01 request-conveyor ----------


def test_conveyor_stepping_reaches_every_stage_then_loops_back_to_the_model(page, live_server):
    module = "request-conveyor"
    stages = call(page, live_server, module, "STAGES")
    position = {"stage": 0, "round": 0}
    seen = [position["stage"]]
    for _ in range(len(stages) - 1):
        position = call(page, live_server, module, "nextPosition", position)
        seen.append(position["stage"])
    assert seen == list(range(len(stages)))
    after_loop = call(page, live_server, module, "nextPosition", position)
    assert after_loop == {"stage": 3, "round": 1}


def test_conveyor_widget_steps_through_with_keyboard(page, live_server):
    widget = open_widget(page, live_server, "E-01")
    expect(widget.locator("[aria-current=step]")).to_have_text("Text")
    step = widget.get_by_role("button", name="Step", exact=True)
    step.focus()
    for expected in ["Template", "Tokens", "Model", "Probabilities", "Pick", "Loop"]:
        page.keyboard.press("Enter")
        expect(widget.locator("[aria-current=step]")).to_have_text(expected)
    expect(widget.locator(".conveyor-panel")).to_contain_text("Text is now")
    widget.get_by_role("button", name="Reset").click()
    expect(widget.locator("[aria-current=step]")).to_have_text("Text")


def test_conveyor_play_moves_by_itself_and_pause_stops_it(page, live_server):
    widget = open_widget(page, live_server, "E-01")
    widget.get_by_role("button", name="Play").click()
    expect(widget.locator("[aria-current=step]")).not_to_have_text("Text")
    widget.get_by_role("button", name="Pause").click()
    page.wait_for_timeout(1800)
    stage_after_pause = widget.locator("[aria-current=step]").inner_text()
    page.wait_for_timeout(1800)
    assert widget.locator("[aria-current=step]").inner_text() == stage_after_pause


# ---------- E-07 sampling-playground ----------


def test_sampling_scores_2_1_0_at_temperature_1_give_067_024_009(page, live_server):
    result = call(page, live_server, "sampling-playground", "softmax", [2, 1, 0], 1)
    assert [round(p, 2) for p in result] == [0.67, 0.24, 0.09]


def test_sampling_low_temperature_sharpens_and_high_flattens(page, live_server):
    cold = call(page, live_server, "sampling-playground", "softmax", [2, 1, 0], 0.2)
    hot = call(page, live_server, "sampling-playground", "softmax", [2, 1, 0], 2)
    assert cold[0] > 0.99
    assert hot[0] < 0.55


def test_sampling_top_k_and_top_p_remove_the_tail_and_the_rest_adds_to_1(page, live_server):
    module = "sampling-playground"
    top_two = call(page, live_server, module, "finalProbabilities", [2, 1, 0], 1, 2, 1)
    assert top_two[2] == 0
    assert sum(top_two) == pytest.approx(1)
    # 0.67 alone is below 0.8, 0.67 + 0.24 reaches it: two words are kept.
    nucleus = call(page, live_server, module, "finalProbabilities", [2, 1, 0], 1, 3, 0.8)
    assert nucleus[2] == 0 and nucleus[1] > 0
    only_best = call(page, live_server, module, "finalProbabilities", [2, 1, 0], 1, 1, 1)
    assert only_best == [1, 0, 0]


def test_sampling_pick_follows_the_random_number(page, live_server):
    module = "sampling-playground"
    assert call(page, live_server, module, "sampleOnce", [0.5, 0.3, 0.2], 0.1) == 0
    assert call(page, live_server, module, "sampleOnce", [0.5, 0.3, 0.2], 0.6) == 1
    assert call(page, live_server, module, "sampleOnce", [0.5, 0.3, 0.2], 0.95) == 2


def test_sampling_widget_shows_the_bars_and_the_spread_of_100(page, live_server):
    widget = open_widget(page, live_server, "E-07")
    expect(widget.locator(".widget-readout")).to_contain_text("cat 0.67, dog 0.24, fish 0.09")
    widget.get_by_role("button", name="Sample 100 times").click()
    expect(widget.locator(".widget-readout")).to_contain_text("In 100 samples")
    widget.get_by_label("Top-k (words kept)").fill("1")
    expect(widget.locator(".widget-readout")).to_contain_text("cat 1.00, dog 0.00, fish 0.00")
    expect(widget.locator(".widget-readout")).not_to_contain_text("In 100 samples")


def test_every_slider_starts_at_the_value_its_label_shows(page, live_server):
    """A browser snaps a slider's value to the nearest step: the label and thumb must agree."""
    for card_id in ["M-09", "M-12", "E-07"]:
        widget = open_widget(page, live_server, card_id)
        sliders = widget.locator("input[type=range]")
        for index in range(sliders.count()):
            slider = sliders.nth(index)
            shown = slider.evaluate("input => input.closest('label').querySelector('output').value")
            assert float(slider.input_value()) == pytest.approx(float(shown.rstrip("%"))), (
                card_id,
                shown,
            )


# ---------- E-08 rag-xray ----------


def test_rag_chunking_keeps_every_word_and_the_best_chunk_holds_the_answer(page, live_server):
    module = "rag-xray"
    corpus = call(page, live_server, module, "CORPUS")
    chunks = call(page, live_server, module, "chunkWords", corpus, 20)
    assert " ".join(chunks) == corpus
    for question, answer_text in [
        ("How many days do I have to return a bike?", "30 days"),
        ("How long are batteries under warranty?", "2 years"),
        ("How much does express delivery cost?", "15 dollars"),
    ]:
        found = call(page, live_server, module, "retrieve", question, chunks, 1)
        assert answer_text in chunks[found["chosen"][0]], question


def test_rag_keywords_ignore_small_words_and_unmatched_questions_find_nothing(page, live_server):
    module = "rag-xray"
    assert call(page, live_server, module, "keywords", "How much does express delivery cost?") == [
        "express",
        "delivery",
        "cost",
    ]
    chunks = call(page, live_server, module, "chunkWords", "alpha beta gamma delta", 2)
    assert call(page, live_server, module, "retrieve", "zebra?", chunks, 2)["chosen"] == []


def test_rag_widget_shows_chunks_scores_and_the_prompt(page, live_server):
    widget = open_widget(page, live_server, "E-08")
    expect(widget.locator(".rag-chunk").first).to_be_visible()
    expect(widget.locator(".rag-chunk.is-kept")).to_have_count(2)
    expect(widget.locator(".bar-number").first).to_have_text(re.compile(r"\d\.\d\d"))
    expect(widget.locator(".rag-prompt")).to_contain_text("Question: How many days")
    widget.get_by_label("Question").select_option(index=2)
    expect(widget.locator(".rag-prompt")).to_contain_text("express delivery cost")
    widget.get_by_label("Chunks to keep (k)").fill("1")
    expect(widget.locator(".rag-chunk.is-kept")).to_have_count(1)


# ---------- E-09 attention-lines ----------


@pytest.mark.parametrize("head", [1, 2])
@pytest.mark.parametrize("mask", [False, True])
def test_attention_rows_add_up_to_1(page, live_server, head, mask):
    weights = call(page, live_server, "attention-lines", "attentionWeights", head, mask)
    assert len(weights) == 6
    for row in weights:
        assert sum(row) == pytest.approx(1)


@pytest.mark.parametrize("head", [1, 2])
def test_attention_causal_mask_zeroes_later_words(page, live_server, head):
    weights = call(page, live_server, "attention-lines", "attentionWeights", head, True)
    for row_index, row in enumerate(weights):
        assert all(value == 0 for value in row[row_index + 1 :])


def test_attention_widget_click_a_word_toggle_mask_and_switch_head(page, live_server):
    widget = open_widget(page, live_server, "E-09")
    widget.get_by_role("button", name="mat").click()
    expect(widget.locator(".widget-readout")).to_contain_text('"mat" looks at')
    expect(widget.get_by_role("button", name="mat")).to_have_attribute("aria-pressed", "true")
    widget.get_by_label("Causal mask").check()
    widget.get_by_role("button", name="The", exact=True).click()
    expect(widget.locator(".widget-readout")).to_contain_text("The 1.00, cat 0.00")
    widget.get_by_label("Head 2").check()
    widget.get_by_role("button", name="cat").click()
    expect(widget.locator(".widget-readout")).to_contain_text("The 0.20, cat 0.80")


# ---------- E-12 kv-cache-meter ----------


def test_kv_cache_32_layers_8_heads_128_2_bytes_8000_tokens_1_user_is_about_1_gb(page, live_server):
    size = call(
        page,
        live_server,
        "kv-cache-meter",
        "cacheBytes",
        {
            "layers": 32,
            "kvHeads": 8,
            "headSize": 128,
            "bytesPerValue": 2,
            "tokens": 8000,
            "users": 1,
        },
    )
    assert size == 2 * 32 * 8 * 128 * 2 * 8000 * 1
    assert size / 1e9 == pytest.approx(1.05, abs=0.01)


def test_kv_cache_widget_turns_red_when_the_card_is_full(page, live_server):
    widget = open_widget(page, live_server, "E-12")
    expect(widget.locator(".widget-readout")).to_contain_text("KV cache: 1.05 GB")
    expect(widget.locator(".widget-readout")).to_contain_text("It fits.")
    widget.get_by_label("Users at once").fill("8")
    expect(widget.locator(".widget-readout")).to_contain_text("It does not fit.")
    expect(widget.locator("svg .svg-bad")).to_have_count(1)
    widget.get_by_role("button", name="Reset").click()
    expect(widget.locator(".widget-readout")).to_contain_text("It fits.")


# ---------- R-02 backprop-graph ----------


def test_backprop_w2_x3_y5_gives_gradient_6(page, live_server):
    module = "backprop-graph"
    assert call(page, live_server, module, "forward", 2, 3, 5) == {
        "product": 6,
        "error": 1,
        "loss": 1,
    }
    gradients = call(page, live_server, module, "backward", 2, 3, 5)
    assert gradients["dLoss_dW"] == 6
    assert gradients["dLoss_dX"] == 4
    assert gradients["dLoss_dY"] == -2


def test_backprop_gradient_matches_a_tiny_nudge_of_w(page, live_server):
    module = "backprop-graph"
    nudge = 1e-6
    loss_before = call(page, live_server, module, "forward", 2, 3, 5)["loss"]
    loss_after = call(page, live_server, module, "forward", 2 + nudge, 3, 5)["loss"]
    slope = (loss_after - loss_before) / nudge
    assert slope == pytest.approx(
        call(page, live_server, module, "backward", 2, 3, 5)["dLoss_dW"], abs=1e-3
    )


def test_backprop_widget_goes_forward_then_back_one_node_per_click(page, live_server):
    widget = open_widget(page, live_server, "R-02")
    expect(widget.locator(".graph-forward")).to_have_count(3)  # only the inputs
    expect(widget.locator(".graph-backward")).to_have_count(0)
    next_step = widget.get_by_role("button", name="Next step")
    for _ in range(3):
        next_step.click()
    expect(widget.locator(".graph-forward")).to_have_count(6)
    expect(widget.locator(".graph-backward")).to_have_count(0)
    for _ in range(4):
        next_step.click()
    expect(widget.locator(".widget-readout")).to_contain_text("dL/dw = 6")
    expect(next_step).to_be_disabled()
    widget.get_by_label("w", exact=True).fill("3")
    expect(widget.locator(".widget-readout")).to_contain_text("Step 0 of 7")


# ---------- R-20 lora-builder ----------


def test_lora_4096_rank_16_gives_131072_trainable_numbers(page, live_server):
    assert call(page, live_server, "lora-builder", "adapterParameters", 4096, 16) == 131_072
    assert call(page, live_server, "lora-builder", "fullParameters", 4096) == 16_777_216


def test_lora_widget_shows_the_counts_and_follows_the_rank(page, live_server):
    widget = open_widget(page, live_server, "R-20")
    expect(widget.locator(".widget-readout")).to_contain_text("Adapter: 131,072 numbers")
    expect(widget.locator(".widget-readout")).to_contain_text("Full matrix: 16,777,216 numbers")
    widget.get_by_label("Rank r").fill("32")
    expect(widget.locator(".widget-readout")).to_contain_text("Adapter: 262,144 numbers")


# ---------- I-02 will-it-fit ----------


def test_will_it_fit_608_gb_per_s_and_2_5_gb_gives_about_240_tokens_per_second(page, live_server):
    ceiling = call(page, live_server, "will-it-fit", "tokensPerSecondCeiling", 608, 2.5)
    assert ceiling == pytest.approx(243.2)


def test_will_it_fit_weight_and_cache_sizes(page, live_server):
    assert call(page, live_server, "will-it-fit", "weightsGb", 5, 4) == 2.5
    assert call(page, live_server, "will-it-fit", "weightsGb", 7, 16) == 14
    assert call(page, live_server, "will-it-fit", "cacheGb", 8000, 128) == pytest.approx(
        1.05, abs=0.01
    )


def test_will_it_fit_widget_says_fits_then_does_not_fit_on_the_small_card(page, live_server):
    widget = open_widget(page, live_server, "I-02")
    expect(widget.locator(".widget-readout")).to_contain_text("about 243 tokens per second")
    expect(widget.locator(".widget-readout")).to_contain_text("It fits.")
    widget.get_by_label("Bits per weight").fill("16")
    expect(widget.locator(".widget-readout")).to_contain_text("It does not fit.")
    widget.get_by_label("Graphics card").select_option(index=2)
    expect(widget.locator(".widget-readout")).to_contain_text("It fits.")


# ---------- I-09 token-timeline ----------


def test_token_timeline_half_second_20_ms_200_tokens_is_about_4_5_seconds(page, live_server):
    seconds = call(page, live_server, "token-timeline", "endToEndSeconds", 0.5, 20, 200)
    assert seconds == pytest.approx(4.48)


def test_token_timeline_one_token_takes_only_the_first_token_wait(page, live_server):
    assert call(page, live_server, "token-timeline", "endToEndSeconds", 0.5, 20, 1) == 0.5


def test_token_timeline_widget_shows_the_total_and_follows_changes(page, live_server):
    widget = open_widget(page, live_server, "I-09")
    expect(widget.locator(".widget-readout")).to_contain_text("= 4.48 s")
    widget.get_by_label("Output tokens").fill("1000")
    expect(widget.locator(".widget-readout")).to_contain_text("= 20.48 s")


# ---------- the shared contract (spec 5.1), checked for all 18 ----------

ALL_WIDGETS = sorted(WIDGET_SLUGS.items())


def test_every_widget_card_exists_and_has_its_script(all_content):
    from pathlib import Path

    folder = Path(__file__).parent.parent / "app" / "static" / "js" / "widgets"
    assert len(WIDGET_SLUGS) == 18
    assert sum(card_id.startswith("F-") for card_id in WIDGET_SLUGS) == 6
    for card_id, slug in WIDGET_SLUGS.items():
        assert card_id in all_content.cards_by_id
        assert all_content.cards_by_id[card_id]["widget_name"], card_id
        assert (folder / f"{slug}.js").exists(), slug


def test_a_widget_is_loaded_only_after_try_it_is_pressed(page, live_server):
    requested = []
    page.on("request", lambda request: requested.append(request.url))
    page.goto(f"{live_server}/card/M-09")
    assert not any("gradient-ball" in url for url in requested)
    assert page.locator("#widget-root").is_hidden()
    page.get_by_role("button", name="Try it").click()
    expect(page.locator("#widget-root .widget-instruction")).to_be_visible()
    assert any("gradient-ball" in url for url in requested)
    page.get_by_role("button", name="Hide").click()
    expect(page.locator("#widget-root")).to_be_hidden()
    page.get_by_role("button", name="Try it").click()
    expect(page.locator("#widget-root .widget-instruction")).to_be_visible()


def test_a_card_without_a_widget_has_no_try_it_button(page, live_server):
    page.goto(f"{live_server}/card/M-01")
    assert page.get_by_role("button", name="Try it").count() == 0


@pytest.mark.parametrize(("card_id", "slug"), ALL_WIDGETS)
def test_widget_follows_the_shared_contract(page, live_server, card_id, slug):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda message: message.type == "error" and errors.append(message.text))
    widget = open_widget(page, live_server, card_id)

    # One instruction, and at most four controls visible at once.
    expect(widget.locator(".widget-instruction")).to_have_count(1)
    visible_controls = widget.locator(".widget-controls").first.locator(
        "input:visible, select:visible, button:visible"
    )
    assert visible_controls.count() <= 4, (card_id, visible_controls.count())

    # "What should I notice?" is hidden until pressed.
    notice = widget.locator(".widget-notice")
    expect(notice).to_be_hidden()
    toggle = widget.get_by_role("button", name="What should I notice?")
    toggle.click()
    expect(notice).to_be_visible()
    expect(toggle).to_have_attribute("aria-expanded", "true")

    # Every picture has a text alternative, and Reset is there and keeps the widget working.
    for graphic in widget.locator("svg").all():
        label = graphic.get_attribute("aria-label")
        assert label and label.strip(), (card_id, "svg without a text alternative")
    reset_button = widget.get_by_role("button", name="Reset")
    expect(reset_button).to_be_visible()
    reset_button.click()
    expect(widget.locator(".widget-readout")).not_to_be_empty()

    # Simulated numbers are labelled.
    exact_maths = {
        "backprop-graph",
        "lora-builder",
        "eval-confidence",
        "gradient-ball",
        "policy-tuner",
    }
    if slug not in exact_maths:
        expect(widget).to_contain_text("Illustration, not a measurement.")
    assert errors == []


@pytest.mark.parametrize(("card_id", "slug"), ALL_WIDGETS)
def test_widget_fits_a_360_px_screen(browser, live_server, card_id, slug):
    context = browser.new_context(viewport={"width": 360, "height": 800})
    page = context.new_page()
    open_widget(page, live_server, card_id)
    assert page.evaluate(
        "document.documentElement.scrollWidth <= document.documentElement.clientWidth"
    )
    context.close()


def test_arrow_keys_inside_a_widget_do_not_change_the_card(page, live_server):
    widget = open_widget(page, live_server, "M-09")
    widget.locator("input[type=range]").focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowLeft")
    assert page.url.endswith("/card/M-09")
    widget.get_by_role("button", name="Step", exact=True).focus()
    page.keyboard.press("ArrowRight")
    assert page.url.endswith("/card/M-09")
