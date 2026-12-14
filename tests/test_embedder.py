import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from steadyvec import Embedder, embedding_model, translation_model


class Server:
    """A pretend embedding model that can be told to fail."""

    def __init__(self, name, vector):
        self.name, self.vector = name, vector
        self.error = None
        self.calls = 0
        self.model = embedding_model(name)(self.answer)

    def answer(self, texts):
        self.calls += 1
        if self.error:
            raise self.error
        return [self.vector for _ in texts]


@pytest.fixture
def main():
    return Server("our-main", [1, 0])


@pytest.fixture
def backup():
    return Server("our-backup", [0, 1])


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("steadyvec.embedder.monotonic", lambda: now[0])
    return now


@pytest.fixture
def embed(main, backup, clock):
    negate = translation_model("our-backup", "our-main")(lambda vectors: -vectors)
    return Embedder(main.model, backup.model, negate, retry_after=60)


def test_normal_days_go_straight_to_the_main_model(embed, backup):
    vectors = embed(["a", "b"])
    assert vectors == [[1, 0], [1, 0]]
    assert (vectors.model, vectors.translated) == ("our-main", False)
    assert json.dumps(vectors) == "[[1.0, 0.0], [1.0, 0.0]]"
    assert backup.calls == 0


def test_switches_and_comes_back(embed, main, backup, clock, caplog):
    main.error = TimeoutError("no answer")
    vectors = embed(["a"])
    assert vectors == [[0, -1]]
    assert (vectors.model, vectors.translated) == ("our-backup", True)

    clock[0] += 59
    embed(["a"])
    assert main.calls == 1

    clock[0] += 1
    assert embed(["a"]).model == "our-backup"
    assert main.calls == 2

    main.error = None
    clock[0] += 60
    assert embed(["a"]).model == "our-main"
    assert embed(["a"]).model == "our-main"
    assert backup.calls == 3
    assert [r.message for r in caplog.records] == [
        "our-main failed, switching to our-backup: no answer",
        "our-main failed, switching to our-backup: no answer",
        "our-main is working again",
    ]


def test_mistakes_are_raised_without_switching(embed, main, backup):
    main.error = ValueError("text is too long")
    with pytest.raises(ValueError, match="too long"):
        embed(["a"])
    assert backup.calls == 0


def test_when_both_fail_the_main_error_is_raised(embed, main, backup):
    main.error, backup.error = TimeoutError("main"), ConnectionError("backup")
    with pytest.raises(TimeoutError, match="main") as raised:
        embed(["a"])
    assert raised.value.__cause__ is backup.error


def test_if_the_backup_fails_the_main_model_is_tried_early(embed, main, backup):
    main.error = TimeoutError()
    embed(["a"])
    main.error, backup.error = None, ConnectionError()
    assert embed(["a"]).model == "our-main"
    assert embed(["a"]).model == "our-main"
    assert backup.calls == 2


def test_only_one_call_tests_the_main_model(embed, main, clock):
    main.error = TimeoutError()
    embed(["a"])
    clock[0] += 60
    together = Barrier(8)

    def call(_):
        together.wait()
        return embed(["a"]).model

    with ThreadPoolExecutor(8) as pool:
        assert set(pool.map(call, range(8))) == {"our-backup"}
    assert main.calls == 2


def test_your_own_rule_for_outages(main, backup):
    same = translation_model("our-backup", "our-main")(lambda vectors: vectors)
    embed = Embedder(main.model, backup.model, same, outage=lambda error: "quota" in str(error))
    main.error = ValueError("quota exceeded")
    assert embed(["a"]).model == "our-backup"


def test_same_model_elsewhere_is_not_translated(main):
    elsewhere = Server("our-main", [0, 5])
    embed = Embedder(main.model, elsewhere.model)
    main.error = TimeoutError()
    vectors = embed(["a"])
    assert vectors == [[0, 5]]
    assert not vectors.translated
