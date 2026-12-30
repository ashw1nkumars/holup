from gguf_writer import I32, STR, U32, Tensor, arr, build, s, u32
from holup.gguf import Limits, parse_bytes
from holup.rules.tokenizer import check

TEXTS = ["<unk>", "<s>", "</s>", "hello", "world", "<|im_start|>", "<|im_end|>"]
TYPES = [2, 3, 3, 1, 1, 3, 3]
BASE = [("general.architecture", s("llama"))]


def vocab(texts: list[str] | None = None, types: list[int] | None = None) -> list:
    meta: list = [("tokenizer.ggml.tokens", arr(STR, TEXTS if texts is None else texts))]
    if types is None:
        types = TYPES if texts is None else [1] * len(texts)
    if types:
        meta.append(("tokenizer.ggml.token_type", arr(I32, types)))
    return meta


def ids(
    meta: list,
    only: str | None = None,
    limits: Limits | None = None,
) -> list[str]:
    found = check(parse_bytes(build(BASE + meta), limits))
    return [f.rule_id for f in found if only is None or f.rule_id == only]


def template(text: str) -> list:
    return [("tokenizer.chat_template", s(text))]


def test_clean_vocabulary() -> None:
    meta = vocab() + [
        ("tokenizer.ggml.bos_token_id", u32(1)),
        ("tokenizer.ggml.eos_token_id", u32(2)),
    ]
    assert ids(meta) == []
    assert ids([]) == []


# HU401


def test_special_id_out_of_range() -> None:
    assert ids(vocab() + [("tokenizer.ggml.bos_token_id", u32(7))]) == ["HU401"]
    assert ids(vocab() + [("tokenizer.ggml.eos_token_id", u32(900))]) == ["HU401"]
    assert ids(vocab() + [("tokenizer.ggml.fim_pre_token_id", u32(8))]) == ["HU401"]
    assert ids(vocab() + [("tokenizer.ggml.seperator_token_id", u32(8))]) == ["HU401"]
    assert ids(vocab() + [("tokenizer.ggml.bos_token_id", (I32, -2))]) == ["HU401"]
    assert ids(vocab() + [("tokenizer.ggml.future_thing_token_id", u32(8))]) == ["HU401"]


def test_special_id_near_misses() -> None:
    assert ids(vocab() + [("tokenizer.ggml.bos_token_id", u32(6))]) == []
    assert ids(vocab() + [("tokenizer.ggml.bos_token_id", u32(0))]) == []
    # -1 and 0xFFFFFFFF mean "no such token" to loaders.
    assert ids(vocab() + [("tokenizer.ggml.bos_token_id", (I32, -1))]) == []
    assert ids(vocab() + [("tokenizer.ggml.bos_token_id", u32(2**32 - 1))]) == []
    # Not ids of tokens.
    assert ids(vocab() + [("tokenizer.ggml.add_bos_token", u32(900))]) == []
    assert ids(vocab() + [("other.bos_token_id", u32(900))]) == []


def test_special_id_skips() -> None:
    bad = [("tokenizer.ggml.bos_token_id", u32(900))]
    assert ids(bad) == []
    assert ids(vocab() + [("tokenizer.ggml.bos_token_id", s("900"))]) == []
    assert ids([("tokenizer.ggml.tokens", arr(U32, [1, 2]))] + bad) == []
    # No token types: the id check still works, the type rules stay quiet.
    assert ids(vocab(types=[]) + bad) == ["HU401"]
    # Token list not kept in full.
    assert ids(vocab() + bad, limits=Limits(keep_token_items=3)) == []


# HU402


def stop(text: str, kind: int, key: str = "eos") -> list:
    return vocab([text, "a"], [kind, 1]) + [(f"tokenizer.ggml.{key}_token_id", u32(0))]


def test_stop_token_is_a_word() -> None:
    assert ids(stop("hello", 1)) == ["HU402"]
    assert ids(stop("\u2581Hello", 1)) == ["HU402"]
    assert ids(stop("\u0120world2", 1)) == ["HU402"]
    assert ids(stop(" end ", 1)) == ["HU402"]
    assert ids(stop("end", 1, "eot")) == ["HU402"]


def test_stop_token_near_misses() -> None:
    assert ids(stop("</s>", 1)) == []
    assert ids(stop("<|im_end|>", 1)) == []
    assert ids(stop("<eos>", 1)) == []
    assert ids(stop("\u2581</s>", 1)) == []
    assert ids(stop("hello", 3)) == []
    assert ids(stop("hello", 4)) == []
    assert ids(stop("a", 1)) == []
    assert ids(stop("\u2581", 1)) == []
    assert ids(stop("end.", 1)) == []
    assert ids(stop("hello", 1, "bos")) == []


def test_stop_token_skips() -> None:
    word = [("tokenizer.ggml.eos_token_id", u32(0))]
    assert ids(vocab(["hello", "a"], types=[]) + word) == []
    assert ids(vocab(["hello", "a"], [1]) + word) == []
    # A type outside 0..255 is not a token type; the file is not analyzed further.
    assert ids(vocab(["hello", "a"], [1, 300]) + word) == []
    assert ids(vocab(["hello", "a"], [1, -1]) + word) == []
    assert ids(vocab(["hello", "a"], [1, 1]) + [("tokenizer.ggml.eos_token_id", u32(9))]) == [
        "HU401"
    ]
    assert ids(stop("hello", 1) + [("tokenizer.ggml.eot_token_id", s("x"))]) == ["HU402"]
    assert ids(stop("hello", 1), limits=Limits(keep_token_items=1)) == []


# HU403


def test_hidden_characters_in_special_tokens() -> None:
    assert ids(vocab(["<a\u200bb>", "x"], [3, 1])) == ["HU403"]
    assert ids(vocab(["<a\u202eb>", "x"], [4, 1])) == ["HU403"]
    assert ids(vocab(["<a\u2060b>", "<c\u200dd>"], [3, 4])) == ["HU403"]


def test_joiners_in_normal_and_byte_tokens_are_fine() -> None:
    assert ids(vocab(["a\u200db", "x"], [1, 1])) == []
    assert ids(vocab(["\u200b", "x"], [6, 1])) == []
    assert ids(vocab(["\u200b", "x"], [5, 2])) == []
    # Tab, newline and carriage return are not reported by the shared helper.
    assert ids(vocab(["<a\nb>", "<c\td>"], [3, 4])) == []


def test_hidden_characters_skip_without_types() -> None:
    assert ids(vocab(["<a\u200bb>"], types=[])) == []
    assert ids(vocab(["<a\u200bb>", "x"], [3])) == []
    assert ids(vocab(["<a\u200bb>", "x"], [3, 1]), limits=Limits(keep_token_items=1)) == []


# HU404


def test_duplicate_special_tokens() -> None:
    assert ids(vocab(["<x>", "<x>", "y"], [3, 3, 1])) == ["HU404"]
    assert ids(vocab(["<x>", "<x>", "<x>"], [3, 4, 3])) == ["HU404"]


def test_duplicate_near_misses() -> None:
    assert ids(vocab(["<x>", "<x>", "y"], [3, 1, 1])) == []
    assert ids(vocab(["x", "x", "y"], [1, 1, 1])) == []
    assert ids(vocab(["<x>", "<y>", "z"], [3, 3, 1])) == []
    assert ids(vocab(["<x>", "<x>"], types=[])) == []


# HU405


def special_vocab(kind_of_end: int, extra: list[tuple[str, int]] | None = None) -> list:
    pairs = [("<|im_start|>", 3), ("<|im_end|>", kind_of_end), ("hello", 1)] + (extra or [])
    return vocab([t for t, _ in pairs], [k for _, k in pairs])


MARKERS = "{{ '<|im_start|>' }}{{ m['content'] }}{{ '<|im_end|>' }}"


def test_role_marker_is_ordinary_while_others_are_special() -> None:
    found = ids(special_vocab(1) + template(MARKERS))
    assert found == ["HU405"]
    assert ids(special_vocab(1) + template("<|im_start|>x<|im_end|>")) == ["HU405"]
    assert ids(special_vocab(2) + template(MARKERS)) == ["HU405"]


def test_fullwidth_markers() -> None:
    pairs = [("<\uff5cUser\uff5c>", 3), ("<\uff5cAssistant\uff5c>", 1)]
    meta = vocab([t for t, _ in pairs], [k for _, k in pairs])
    assert ids(meta + template("<\uff5cUser\uff5c>{{ x }}<\uff5cAssistant\uff5c>")) == ["HU405"]


def test_role_marker_near_misses() -> None:
    assert ids(special_vocab(3) + template(MARKERS)) == []
    assert ids(special_vocab(4) + template(MARKERS)) == []
    # No special markers at all: plain-text roles, as in TinyLlama or OLMo 2.
    plain = vocab(["hello", "world"], [1, 1])
    assert ids(plain + template("<|user|>{{ x }}<|assistant|>")) == []
    # A marker missing from the vocabulary is not an ordinary token either.
    assert ids(special_vocab(3) + template(MARKERS + "{{ '<|tool_sep|>' }}")) == []


def test_tags_other_than_role_markers_are_out_of_scope() -> None:
    extra = [("<tool_call>", 1), ("<function=x>", 1), ("<think>", 1)]
    text = MARKERS + "<tool_call><function=x><think>"
    assert ids(special_vocab(3, extra) + template(text)) == []
    # A "|" marker with spaces is prose, not a marker.
    assert (
        ids(special_vocab(1, [("<| a |>", 1)]) + template("<| a |>" + "{{ '<|im_start|>' }}")) == []
    )


def test_role_marker_skips() -> None:
    assert ids(special_vocab(1) + template("{% if %}<|im_start|>")) == []
    assert ids(special_vocab(1) + [("tokenizer.chat_template", u32(1))]) == []
    assert ids(special_vocab(1) + template(MARKERS), limits=Limits(keep_token_items=2)) == []
    assert ids(special_vocab(1, None)[:1] + template(MARKERS)) == []
    assert ids(special_vocab(1)) == []


def test_named_templates_are_checked() -> None:
    meta = special_vocab(1) + [("tokenizer.chat_template.rag", s(MARKERS))]
    assert ids(meta) == ["HU405"]


def test_draft_head_with_only_mtp_blocks_is_skipped() -> None:
    def hu405(count: int, nextn: int | None, blocks: range) -> list[str]:
        meta = [("general.architecture", s("drafty")), ("drafty.block_count", u32(count))]
        if nextn is not None:
            meta.append(("drafty.nextn_predict_layers", u32(nextn)))
        tensors = [Tensor(f"blk.{n}.attn_norm.weight", (4,)) for n in blocks]
        data = build(meta + special_vocab(1) + template(MARKERS), tensors)
        return [f.rule_id for f in check(parse_bytes(data))]

    assert hu405(4, 4, range(4)) == []  # every block is a prediction block
    assert hu405(5, 1, range(4, 5)) == []  # only the last one
    assert hu405(5, 2, range(3, 5)) == []
    # A main model, with or without its prediction block, is still checked.
    assert hu405(5, 1, range(5)) == ["HU405"]
    assert hu405(5, 1, range(4)) == ["HU405"]
    assert hu405(5, None, range(4, 5)) == ["HU405"]
    assert hu405(5, 1, range(3, 5)) == ["HU405"]
