"""Response parsing and routing rules from the frozen notebook 07 protocol."""
import json
import re
import unicodedata

VERIFICATION_TYPES = {
    "Polysemy", "Homonymy", "Phonetic similarity", "Collocation",
    "Idiom", "Reference", "Nonce word", "Oxymoron"
}


VERIFICATION_FIELDS = {"verdict", "anchor", "mechanism", "explanation"}


def parse_verification_answer(raw_answer, headline, finish_reason="stop"):
    result = {
        "verification_status": "invalid",
        "verdict": None,
        "anchor": None,
        "mechanism": None,
        "explanation": None,
        "parse_error": None
    }

    if finish_reason != "stop":
        result["parse_error"] = f"finish_reason:{finish_reason}"
        return result

    try:
        data = json.loads(str(raw_answer).strip())
    except (json.JSONDecodeError, TypeError):
        result["parse_error"] = "invalid_json"
        return result

    if not isinstance(data, dict):
        result["parse_error"] = "not_json_object"
        return result

    if set(data.keys()) != VERIFICATION_FIELDS:
        result["parse_error"] = "invalid_fields"
        return result

    verdict = data["verdict"]
    anchor = data["anchor"]
    mechanism = data["mechanism"]
    explanation = data["explanation"]

    if not isinstance(verdict, str) or verdict not in {"yes", "no", "uncertain"}:
        result["parse_error"] = "invalid_verdict"
        return result

    if anchor is not None:
        if not isinstance(anchor, str) or not anchor.strip():
            result["parse_error"] = "invalid_anchor"
            return result

        normalized_anchor = unicodedata.normalize("NFC", anchor)
        normalized_headline = unicodedata.normalize("NFC", str(headline))

        if normalized_anchor not in normalized_headline:
            result["parse_error"] = "anchor_not_in_headline"
            return result

    if mechanism is not None:
        if not isinstance(mechanism, str) or mechanism not in VERIFICATION_TYPES:
            result["parse_error"] = "invalid_mechanism"
            return result

    if not isinstance(explanation, str) or not explanation.strip():
        result["parse_error"] = "invalid_explanation"
        return result

    if verdict == "yes" and (anchor is None or mechanism is None):
        result["parse_error"] = "missing_evidence"
        return result

    if verdict == "no" and mechanism is not None:
        result["parse_error"] = "contradictory_mechanism"
        return result

    result.update({
        "verification_status": "valid",
        "verdict": verdict,
        "anchor": anchor,
        "mechanism": mechanism,
        "explanation": explanation.strip(),
        "parse_error": None
    })

    return result


QUOTE_TRANSLATION = str.maketrans({
    "«": '"', "»": '"', "“": '"',
    "”": '"', "„": '"', "‟": '"'
})


def normalize_anchor_text(text):
    text = unicodedata.normalize("NFC", str(text))
    text = text.translate(QUOTE_TRANSLATION)
    return re.sub(r"\s+", " ", text).strip()


def parse_verification_answer_normalized(raw_answer, headline, finish_reason="stop"):
    original = parse_verification_answer(raw_answer, headline, finish_reason)

    original["anchor_match"] = (
        "exact"
        if original["verification_status"] == "valid" and original["anchor"] is not None
        else None
    )

    if original["parse_error"] != "anchor_not_in_headline":
        return original

    data = json.loads(str(raw_answer).strip())
    raw_anchor = data["anchor"]

    normalized_anchor = normalize_anchor_text(raw_anchor)
    normalized_headline = normalize_anchor_text(headline)

    if not normalized_anchor or normalized_anchor not in normalized_headline:
        return original

    parsed = parse_verification_answer(
        json.dumps({**data, "anchor": normalized_anchor}, ensure_ascii=False),
        normalized_headline,
        finish_reason
    )

    if parsed["verification_status"] == "valid":
        parsed["anchor"] = raw_anchor
        parsed["anchor_match"] = "normalized"
        return parsed

    return original


VALID_ANSWERS = {"да": 1, "нет": 0}


ANSWER_EDGE_CHARS = "\"'«»„“”‘’.,!?…:; "


def normalize_model_answer(raw_answer):
    if not isinstance(raw_answer, str):
        return ""

    answer = unicodedata.normalize("NFC", raw_answer).casefold()
    answer = " ".join(answer.split())

    return answer.strip(ANSWER_EDGE_CHARS)


def parse_binary_answer(raw_answer):
    normalized = normalize_model_answer(raw_answer)

    if normalized in VALID_ANSWERS:
        status = "valid"
    elif normalized == "не знаю":
        status = "unknown"
    else:
        status = "invalid"

    return {
        "raw_answer": raw_answer,
        "normalized_answer": normalized,
        "status": status,
        "parse_ok": status != "invalid",
        "binary_valid": status == "valid",
        "y_pred": VALID_ANSWERS.get(normalized, 0)
    }


def parse_primary(generation, row):
    parsed = parse_verification_answer_normalized(
        generation["raw_answer"],
        row["headline"],
        generation["finish_reason"]
    )

    return {
        **parsed,
        "direct_y_pred": int(
            parsed["verification_status"] == "valid"
            and parsed["verdict"] == "yes"
        ),
        "fallback_required": generation["finish_reason"] == "blacklist"
    }


def parse_extended(generation, row):
    parsed = parse_binary_answer(generation["raw_answer"])

    if generation["finish_reason"] == "blacklist":
        parsed.update(
            status="invalid",
            parse_ok=False,
            binary_valid=False,
            y_pred=0
        )

    return {
        **parsed,
        "fallback_required": generation["finish_reason"] == "blacklist"
    }
