from regllm.text import find_definitions, negate_obligation, obligation_sentences, split_sentences


def test_split_sentences_keeps_abbreviations():
    text = "A U.S. broker shall file. It must keep, e.g. ledgers.\n\n(b) Each firm shall act."
    assert split_sentences(text) == [
        "A U.S. broker shall file.",
        "It must keep, e.g. ledgers.",
        "(b) Each firm shall act.",
    ]


def test_obligation_sentences():
    text = "This part applies to brokers. A broker shall file a report. Records are kept."
    assert obligation_sentences(text) == ["A broker shall file a report."]


def test_find_definitions_formats():
    text = (
        "(b)(1) Access device means a card. (e) Consumer means a natural person. "
        'The term "dealer" means any person who buys. "Broker" shall mean an agent.'
    )
    terms = [d.term for d in find_definitions(text)]
    assert terms == ["Access device", "Consumer", "dealer", "Broker"]


def test_find_definitions_typographic_quotes():
    text = (
        "(a)(1) \u201cAccess device\u201d means a card. "
        "(1) \u2018investment firm\u2019 means a firm defined in the Directive."
    )
    terms = [d.term for d in find_definitions(text)]
    assert terms == ["Access device", "investment firm"]


def test_negate_obligation():
    assert negate_obligation("A firm shall file.") == "A firm shall not file."
    assert negate_obligation("A firm shall not file.") == "A firm shall file."
    assert negate_obligation("A firm must report.") == "A firm need not report."
    assert negate_obligation("It shall be unlawful to lie.") == "It shall not be unlawful to lie."
    assert negate_obligation("No person shall lie.") is None
    assert negate_obligation("Records are kept.") is None


def test_negate_obligation_preserves_case():
    assert (
        negate_obligation("(2) Shall retain each record for five years.")
        == "(2) Shall not retain each record for five years."
    )
    assert (
        negate_obligation("Each dealer MUST retain each record.")
        == "Each dealer NEED NOT retain each record."
    )
    assert (
        negate_obligation("Each dealer must retain each record.")
        == "Each dealer need not retain each record."
    )
    assert negate_obligation("Must not destroy records.") == "Must destroy records."
    assert negate_obligation("(2) No person shall lie.") is None
