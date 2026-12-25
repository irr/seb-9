"""Offline checks for Seb-9B-v2 prompt construction and answer projection."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seb_core import (  # noqa: E402
    CHOICE_KEYS,
    MODEL_DIR_NAME,
    MODEL_ID,
    MODEL_NAME,
    MODEL_REVISION,
    SCORE_KEYS,
    SYSTEM_PROMPT,
    WIDE_CHOICE_KEYS,
    build_prompt,
    encode_candidates,
    prepare_question,
    project_answer,
    validate_request,
    validate_state,
)


class FakeTokenizer:
    """Character tokenizer that knows selected one-token keys at a '|' prefix."""

    def __init__(self, keys=("Y", "N", "A", "B", "C", "D", "0", "1", "2", "AA", "FN")):
        self.key_ids = {key: 5000 + index for index, key in enumerate(keys)}
        self.id_to_key = {value: key for key, value in self.key_ids.items()}

    def _encode(self, text: str) -> list[int]:
        # Model a key as one token only when it is appended at the assistant
        # prefix (the test prompts end with '|' or with the JSON closing '}').
        for key in sorted(self.key_ids, key=len, reverse=True):
            if text.endswith(key) and (
                len(text) == len(key) or text[-len(key) - 1] in "|}"
            ):
                return [ord(char) for char in text[: -len(key)]] + [self.key_ids[key]]
        return [ord(char) for char in text]

    def encode(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        return self._encode(text)

    def decode(self, ids):
        if len(ids) == 1 and ids[0] in self.id_to_key:
            return self.id_to_key[ids[0]]
        return "".join(chr(value) for value in ids)

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["tokenize"] is False
        assert kwargs["add_generation_prompt"] is True
        assert kwargs["enable_thinking"] is False
        assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
        return messages[0]["content"] + "|" + messages[1]["content"]


class IdentityTests(unittest.TestCase):
    def test_model_identity_is_v2(self):
        self.assertEqual(MODEL_NAME, "seb-9b-v2")
        self.assertEqual(MODEL_ID, "ironbcc/Seb-9B-v2")
        self.assertEqual(MODEL_DIR_NAME, "seb-9b-v2")
        self.assertEqual(len(MODEL_REVISION), 40)
        self.assertTrue(MODEL_REVISION.startswith("5dfc2c26"))

    def test_key_schemes_match_v2_reference(self):
        self.assertEqual(len(CHOICE_KEYS), 20)
        self.assertEqual(len(WIDE_CHOICE_KEYS), 160)
        self.assertEqual(WIDE_CHOICE_KEYS[:20], CHOICE_KEYS)
        self.assertEqual(len(set(WIDE_CHOICE_KEYS)), 160)
        self.assertEqual(WIDE_CHOICE_KEYS[20:26], tuple("UVWXYZ"))
        self.assertEqual(WIDE_CHOICE_KEYS[-1], "FN")
        self.assertEqual(SCORE_KEYS, tuple("0123456789"))


class QuestionTests(unittest.TestCase):
    def test_noul_defaults_and_optional_criteria(self):
        spec = prepare_question("q", {"type": "noul", "instructions": "Refund?"})
        self.assertEqual(
            spec.options,
            {"Y": "true: the answer is yes", "N": "false: the answer is no"},
        )
        custom = prepare_question(
            "q",
            {
                "type": "noul",
                "instructions": "Refund?",
                "criteria": {"true": "a refund is requested", "false": "no refund is requested"},
            },
        )
        self.assertEqual(
            custom.options,
            {"Y": "true: a refund is requested", "N": "false: no refund is requested"},
        )
        partial = prepare_question(
            "q",
            {"type": "noul", "instructions": "Refund?", "criteria": {"false": "denied"}},
        )
        self.assertEqual(partial.options["Y"], "true: the answer is yes")
        self.assertEqual(partial.options["N"], "false: denied")
        with self.assertRaisesRegex(ValueError, "only accepts 'true' and 'false'"):
            prepare_question(
                "q",
                {"type": "noul", "instructions": "x", "criteria": {"yes": "y"}},
            )
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            prepare_question(
                "q",
                {"type": "noul", "instructions": "x", "criteria": {"true": " "}},
            )

    def test_choice_maps_wide_keys_and_optional_descriptions(self):
        spec = prepare_question(
            "q",
            {
                "type": "choice",
                "instructions": "Route?",
                "criteria": {"billing": "money", "technical": None, "sales": "new"},
            },
        )
        self.assertEqual(list(spec.options), ["A", "B", "C"])
        self.assertEqual(
            spec.options,
            {"A": "billing: money", "B": "technical", "C": "sales: new"},
        )
        self.assertEqual(spec.labels, ("billing", "technical", "sales"))

        names = [f"opt{i}" for i in range(160)]
        wide = prepare_question(
            "q", {"type": "choice", "instructions": "Pick.", "criteria": names}
        )
        self.assertEqual(len(wide.options), 160)
        self.assertEqual(list(wide.options)[-1], "FN")
        self.assertEqual(wide.options["FN"], "opt159")
        self.assertEqual(wide.labels[-1], "opt159")

    def test_choice_limits_and_validation(self):
        with self.assertRaisesRegex(ValueError, "2-160"):
            prepare_question(
                "q", {"type": "choice", "instructions": "x", "criteria": {"only": "one"}}
            )
        with self.assertRaisesRegex(ValueError, "2-160"):
            prepare_question(
                "q",
                {
                    "type": "choice",
                    "instructions": "x",
                    "criteria": {f"o{i}": None for i in range(161)},
                },
            )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prepare_question(
                "q",
                {"type": "choice", "instructions": "x", "criteria": ["same", "same"]},
            )
        with self.assertRaisesRegex(ValueError, "string or null"):
            prepare_question(
                "q",
                {"type": "choice", "instructions": "x", "criteria": {"a": 1, "b": "two"}},
            )
        list_spec = prepare_question(
            "q", {"type": "choice", "instructions": "x", "criteria": ["first", "second"]}
        )
        self.assertEqual(list_spec.options, {"A": "first", "B": "second"})

    def test_score_is_ordered_and_capped_at_ten(self):
        spec = prepare_question(
            "q", {"type": "score", "instructions": "How urgent?", "criteria": ["low", "mid", "high"]}
        )
        self.assertEqual(
            spec.options, {"0": "0: low", "1": "1: mid", "2": "2: high"}
        )
        self.assertEqual(spec.levels, ("low", "mid", "high"))
        ten = prepare_question(
            "q",
            {"type": "score", "instructions": "x", "criteria": [str(i) for i in range(10)]},
        )
        self.assertEqual(list(ten.options)[-1], "9")
        with self.assertRaisesRegex(ValueError, "2-10"):
            prepare_question(
                "q", {"type": "score", "instructions": "x", "criteria": ["one"]}
            )
        with self.assertRaisesRegex(ValueError, "2-10"):
            prepare_question(
                "q",
                {"type": "score", "instructions": "x", "criteria": [str(i) for i in range(11)]},
            )
        with self.assertRaisesRegex(ValueError, "array"):
            prepare_question(
                "q", {"type": "score", "instructions": "x", "criteria": "low, high"}
            )

    def test_unknown_type_and_empty_instructions(self):
        with self.assertRaisesRegex(ValueError, "type must be one of"):
            prepare_question("q", {"type": "chat", "instructions": "hi"})
        with self.assertRaisesRegex(ValueError, "instructions must be a non-empty string"):
            prepare_question("q", {"type": "noul", "instructions": " "})


class StateAndRequestTests(unittest.TestCase):
    def test_state_validation_matches_reference_types(self):
        validate_state({"message": "hi", "n": 1, "ok": True, "x": None, "list": [1.5, "a"]})
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_state({"x": math.nan})
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_state([math.inf])
        with self.assertRaisesRegex(ValueError, "unsupported state value type tuple"):
            validate_state({"x": (1, 2)})
        with self.assertRaisesRegex(ValueError, "maximum state depth"):
            deeply = "x"
            for _ in range(66):
                deeply = [deeply]
            validate_state(deeply)

    def test_validate_request_returns_prepared_specs(self):
        state, specs = validate_request(
            {
                "state": {"message": "hi"},
                "questions": {
                    "a": {"type": "noul", "instructions": "Happy?"},
                    "b": {"type": "score", "instructions": "How happy?", "criteria": ["low", "high"]},
                },
            }
        )
        self.assertEqual(state, {"message": "hi"})
        self.assertEqual(list(specs), ["a", "b"])
        self.assertEqual(specs["b"].levels, ("low", "high"))

    def test_envelope_errors(self):
        with self.assertRaisesRegex(ValueError, "needs state and questions"):
            validate_request({"questions": {"q": {"type": "noul", "instructions": "x"}}})
        with self.assertRaisesRegex(ValueError, "non-empty object"):
            validate_request({"state": "x", "questions": {}})
        with self.assertRaisesRegex(ValueError, "not supported"):
            validate_request(
                {
                    "state": "x",
                    "images": ["photo.png"],
                    "questions": {"q": {"type": "noul", "instructions": "x"}},
                }
            )
        # Empty media lists are harmless.
        validate_request(
            {"state": "x", "images": [], "videos": [], "questions": {"q": {"type": "noul", "instructions": "x"}}}
        )


class PromptTests(unittest.TestCase):
    def test_prompt_matches_candidate_v2_compact_escaped_json(self):
        spec = prepare_question(
            "q",
            {
                "type": "choice",
                "instructions": "Route?",
                "criteria": {"returns": "Refunds", "billing": None},
            },
        )
        prompt = build_prompt(
            FakeTokenizer(), {"message": "café <tag>"}, spec
        )
        system, user = prompt.split("|", 1)
        self.assertEqual(system, SYSTEM_PROMPT)
        self.assertEqual(
            user,
            '{"task":"general","state":{"message":"caf\\u00e9 \\u003ctag>"},'
            '"question":"Route?","type":"choice",'
            '"options":{"A":"returns: Refunds","B":"billing"}}',
        )
        # Exact compact field order (task first, not alphabetically sorted)
        # and no raw '<'.
        self.assertNotIn("<", user)
        self.assertTrue(user.startswith('{"task":"general","state":'))

    def test_noul_prompt_uses_v2_default_option_meanings(self):
        spec = prepare_question("q", {"type": "noul", "instructions": "Refund?"})
        user = build_prompt(FakeTokenizer(), "review text", spec).split("|", 1)[1]
        payload = json.loads(user)
        self.assertEqual(
            payload["options"],
            {"Y": "true: the answer is yes", "N": "false: the answer is no"},
        )
        self.assertEqual(list(payload), ["task", "state", "question", "type", "options"])


class CandidateEncodingTests(unittest.TestCase):
    def test_keys_are_one_token_at_the_assistant_prefix(self):
        spec = prepare_question(
            "q", {"type": "choice", "instructions": "x", "criteria": ["one", "two"]}
        )
        prompt = build_prompt(FakeTokenizer(), "s", spec)
        prefix, ids = encode_candidates(FakeTokenizer(), prompt, spec.options, "q")
        self.assertEqual(prefix, [ord(char) for char in prompt])
        self.assertEqual(set(ids), {"A", "B"})
        self.assertNotEqual(ids["A"], ids["B"])

        wide = prepare_question(
            "q",
            {"type": "choice", "instructions": "x", "criteria": [f"o{i}" for i in range(160)]},
        )
        _, wide_ids = encode_candidates(
            FakeTokenizer(keys=("AA", "FN", "A")), prompt, {"AA": "x", "FN": "y"}, "q"
        )
        self.assertEqual(set(wide_ids), {"AA", "FN"})
        with self.assertRaisesRegex(ValueError, "not one token at the assistant prefix"):
            encode_candidates(FakeTokenizer(keys=()), prompt, {"AA": "x"}, "q")
        self.assertEqual(len(wide.options), 160)


class ProjectionTests(unittest.TestCase):
    def test_noul_is_p_true_rounded(self):
        spec = prepare_question("q", {"type": "noul", "instructions": "x"})
        answer = project_answer(spec, {"Y": 0.942531, "N": 0.057469})
        self.assertEqual(answer, {"type": "noul", "noul": 0.9425})

    def test_choice_maps_keys_back_to_labels(self):
        spec = prepare_question(
            "q",
            {
                "type": "choice",
                "instructions": "x",
                "criteria": {"billing": "money", "technical": "outages", "sales": "new"},
            },
        )
        answer = project_answer(
            spec, {"A": 0.01344, "B": 0.98039, "C": 0.00617}
        )
        self.assertEqual(
            answer,
            {
                "type": "choice",
                "choice": "technical",
                "confidence": 0.9804,
                "probabilities": {"billing": 0.0134, "technical": 0.9804, "sales": 0.0062},
            },
        )

    def test_score_is_expectation_with_legend_and_probabilities(self):
        spec = prepare_question(
            "q",
            {"type": "score", "instructions": "x", "criteria": ["Can wait", "This week", "Today"]},
        )
        answer = project_answer(spec, {"0": 0.017, "1": 0.0077, "2": 0.9753})
        self.assertEqual(
            answer,
            {
                "type": "score",
                "score": 1.9583,
                "confidence": 0.9753,
                "legend": {"0": "Can wait", "1": "This week", "2": "Today"},
                "probabilities": {"0": 0.017, "1": 0.0077, "2": 0.9753},
            },
        )

    def test_score_supports_ten_levels(self):
        spec = prepare_question(
            "q",
            {"type": "score", "instructions": "x", "criteria": [f"L{i}" for i in range(10)]},
        )
        probs = {str(i): (1.0 if i == 9 else 0.0) for i in range(10)}
        answer = project_answer(spec, probs)
        self.assertEqual(answer["score"], 9.0)
        self.assertEqual(answer["legend"]["9"], "L9")

    def test_invalid_probability_is_rejected(self):
        spec = prepare_question("q", {"type": "noul", "instructions": "x"})
        with self.assertRaisesRegex(ValueError, "invalid probability"):
            project_answer(spec, {"Y": -0.1, "N": 1.1})


if __name__ == "__main__":
    unittest.main()
