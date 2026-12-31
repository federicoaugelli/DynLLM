import json
import pytest
from dynllm.core.pseudonyms import Pseudonyms


def mask(table, text, label="private_email"):
    return table.mask(text, [{"start": 0, "end": len(text), "entity_group": label}])


def delta(table, text, index=0, finish=None):
    event = {
        "choices": [
            {"index": index, "delta": {"content": text}, "finish_reason": finish}
        ]
    }
    table.restore(event)
    return event["choices"][0]["delta"]["content"]


def test_merge_offsets_whitespace_and_isolation():
    table = Pseudonyms()
    original = "foo@bar.invalid"
    token = mask(table, original)
    text = "To: " + original + "!"
    assert (
        table.mask(
            text,
            [
                {"start": 3, "end": 11, "entity_group": "private_email"},
                {"start": 11, "end": len(text) - 1, "entity_group": "private_email"},
            ],
        )
        == "To: " + token + "!"
    )
    assert mask(table, "secret-value", "secret") == "[REDACTED]"
    other = Pseudonyms()
    assert mask(other, original) != token
    assert delta(other, token) == token
    assert delta(table, token + token) == original * 2
    table.clear()
    assert delta(table, token) == token


def test_all_sse_splits_and_interleaved_choices():
    table = Pseudonyms()
    token = mask(table, "name")
    for cut in range(1, len(token)):
        assert delta(table, "Hi " + token[:cut]) == "Hi "
        assert delta(table, token[cut:], index=1) == token[cut:]
        assert delta(table, token[cut:] + "!") == "name!"
    assert delta(table, "text [PII_") == "text "
    assert delta(table, "", finish="stop") == "[PII_"
    assert delta(table, "[") == ""
    assert table.flush()[0]["delta"]["content"] == "["


def test_json_output_escapes_values():
    table = Pseudonyms(json_output=True)
    name = 'a"b\\c\nd'
    token = mask(table, name)
    assert json.loads(delta(table, json.dumps({"name": token}))) == {"name": name}
    with pytest.raises(ValueError):
        table.mask("foo", [{"start": 0, "end": 6, "entity_group": "private_person"}])
