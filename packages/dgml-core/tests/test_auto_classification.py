# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

""":mod:`dgml_core.auto_classification`: classify-and-assign as a library.

The batch path (:func:`prepare_bulk_classify` + :func:`classify_bulk_batch`)
must write, for every file, the ``classification`` block the synchronous
:func:`auto_classify` writes in assign-only mode — in one wave.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from dgml_core import auto_classify, classify_bulk_batch, prepare_bulk_classify
from dgml_core.auto_classification import apply_classification, classification_block, soft_error
from dgml_core.batch import FakeBackend, fake_model_response, provider_of, register_backend
from dgml_core.batch import registry as batch_registry
from dgml_core.classification import (
    ClassificationConfig,
    ClassificationDecision,
    ClassifyMode,
    DecisionKind,
)
from dgml_core.docsets import DocSetStore
from dgml_core.errors import BatchUnavailable, ClassificationFailed
from dgml_core.files import AddFileResult, FileStore
from dgml_core.models import DocSet
from dgml_core.storage import Workspace

from .test_classification import DEFAULT_TEST_MODEL, _tool_call_response
from .test_classification_batch import _seed_many


@pytest.fixture(autouse=True)
def _registry() -> Iterator[None]:
    saved = dict(batch_registry._REGISTRY)
    try:
        yield
    finally:
        batch_registry._REGISTRY.clear()
        batch_registry._REGISTRY.update(saved)


def _ws(root: Path) -> Workspace:
    ws = Workspace(root=root)
    ws.root.mkdir(parents=True, exist_ok=True)
    return ws


def _added(ws: Workspace, fids: list[str]) -> list[AddFileResult]:
    files = FileStore(ws)
    return [AddFileResult(record=files.get(fid), created=True) for fid in fids]


def _neutral(blocks: list[dict[str, Any]], docset_id: str) -> Any:
    return json.loads(json.dumps(blocks).replace(docset_id, "<ds>"))


def test_batch_blocks_match_sync_assign_only(tmp_path: Path, capture_kwargs: Any) -> None:
    cfg = ClassificationConfig(model=DEFAULT_TEST_MODEL)

    ws_s = _ws(tmp_path / "sync")
    invoices_s, fids = _seed_many(ws_s, 3)
    docsets_s = DocSetStore(ws_s).list_all()
    capture_kwargs(
        lambda _k: _tool_call_response("assign_to_existing_docset", {"docset_id": invoices_s})
    )
    sync = [
        auto_classify(ws_s, res, config=cfg, docsets=docsets_s, mode=ClassifyMode.EXISTING)
        for res in _added(ws_s, fids)
    ]

    ws_b = _ws(tmp_path / "batch")
    invoices_b, fids_b = _seed_many(ws_b, 3)
    assert fids_b == fids
    backend = FakeBackend(
        lambda _r: _tool_call_response("assign_to_existing_docset", {"docset_id": invoices_b}),
        provider=provider_of(DEFAULT_TEST_MODEL),
    )
    register_backend(provider_of(DEFAULT_TEST_MODEL), lambda _cfg: backend)
    docsets_b = DocSetStore(ws_b).list_all()
    state = prepare_bulk_classify(ws_b, config=cfg, docsets=docsets_b, poll_interval_s=0)
    assert state.classifier is not None and state.grounded is None  # no schema anywhere
    entries: list[dict[str, Any]] = [{} for _ in fids]
    state.pending.extend(zip(entries, _added(ws_b, fids), strict=True))
    stats = classify_bulk_batch(
        ws_b, state, config=cfg, docsets=docsets_b, mode=ClassifyMode.EXISTING
    )

    assert [len(wave) for wave in backend.submitted] == [3]  # one wave
    assert list(stats) == ["classification"]
    batch = [e["classification"] for e in entries]
    assert _neutral(batch, invoices_b) == _neutral(sync, invoices_s)
    assert DocSetStore(ws_b).list_files(invoices_b) == DocSetStore(ws_s).list_files(invoices_s)


def test_batch_declines_match_sync(tmp_path: Path, capture_kwargs: Any) -> None:
    # `existing` can leave a file unassigned; the batch block says so exactly
    # as the sync one does (decision "none", the LLM's reason, no DocSet).
    cfg = ClassificationConfig(model=DEFAULT_TEST_MODEL)

    def respond(blob: str, docset_id: str) -> Any:
        if "fake-1" in _decoded(blob):
            return _tool_call_response("no_matching_docset", {"reason": "not an invoice"})
        return _tool_call_response("assign_to_existing_docset", {"docset_id": docset_id})

    ws_s = _ws(tmp_path / "sync")
    invoices_s, fids = _seed_many(ws_s, 2)
    docsets_s = DocSetStore(ws_s).list_all()
    capture_kwargs(lambda k: respond(str(k["messages"]), invoices_s))
    sync = [
        auto_classify(ws_s, res, config=cfg, docsets=docsets_s, mode=ClassifyMode.EXISTING)
        for res in _added(ws_s, fids)
    ]

    ws_b = _ws(tmp_path / "batch")
    invoices_b, _ = _seed_many(ws_b, 2)
    backend = FakeBackend(
        lambda r: respond(str(r.kwargs["messages"]), invoices_b),
        provider=provider_of(DEFAULT_TEST_MODEL),
    )
    register_backend(provider_of(DEFAULT_TEST_MODEL), lambda _cfg: backend)
    docsets_b = DocSetStore(ws_b).list_all()
    state = prepare_bulk_classify(ws_b, config=cfg, docsets=docsets_b, poll_interval_s=0)
    entries: list[dict[str, Any]] = [{} for _ in fids]
    state.pending.extend(zip(entries, _added(ws_b, fids), strict=True))
    classify_bulk_batch(ws_b, state, config=cfg, docsets=docsets_b, mode=ClassifyMode.EXISTING)

    batch = [e["classification"] for e in entries]
    assert _neutral(batch, invoices_b) == _neutral(sync, invoices_s)
    assert [b["decision"] for b in batch] == ["existing", "none"]
    assert batch[1]["docset_id"] is None and batch[1]["decline_reason"] == "not an invoice"
    assigned = DocSetStore(ws_b).list_files(invoices_b)
    assert fids[0] in assigned and fids[1] not in assigned


def _decoded(blob: str) -> str:
    """The seeded PNG bytes travel base64-encoded in a data URL."""
    import base64
    import re

    return " ".join(
        base64.b64decode(chunk).decode("latin-1")
        for chunk in re.findall(r"base64,([A-Za-z0-9+/=]+)", blob)
    )


def test_an_existing_file_is_reported_not_classified(tmp_path: Path) -> None:
    ws = _ws(tmp_path / "ws")
    _invoices, fids = _seed_many(ws, 1)
    (res,) = _added(ws, fids)
    res.created = False
    assert auto_classify(ws, res, config=ClassificationConfig(model=DEFAULT_TEST_MODEL)) == {
        "performed": False,
        "reason": "file already existed; classification skipped",
    }


def test_prepare_rejects_a_model_whose_classification_request_cannot_batch(
    tmp_path: Path,
) -> None:
    """gpt-5.6 has a batch backend, but classification sends tools, which dgml
    sends to the Responses API for that model: refused before any file is added."""
    ws = _ws(tmp_path / "ws")
    _seed_many(ws, 1)
    with pytest.raises(
        BatchUnavailable,
        match=r"stage 'classification' \(model 'openai/gpt-5.6-terra'\).* with tools",
    ):
        prepare_bulk_classify(
            ws,
            config=ClassificationConfig(model="openai/gpt-5.6-terra"),
            docsets=DocSetStore(ws).list_all(),
        )


def test_prepare_rejects_a_model_with_no_batch_backend(tmp_path: Path) -> None:
    ws = _ws(tmp_path / "ws")
    _seed_many(ws, 1)
    with pytest.raises(BatchUnavailable):
        prepare_bulk_classify(
            ws,
            config=ClassificationConfig(model="ollama/llama3"),
            docsets=DocSetStore(ws).list_all(),
        )


def test_prepare_accepts_the_anthropic_google_light_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The anthropic_google family classifies with a Gemini model, which now
    has a batch backend: ``file add --batch`` is no longer refused for it."""
    from dgml_core.batch.gemini import GeminiBatchBackend
    from dgml_core.default_config import PROVIDER_MODELS

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    ws = _ws(tmp_path / "ws")
    _seed_many(ws, 1)
    state = prepare_bulk_classify(
        ws,
        config=ClassificationConfig(model=PROVIDER_MODELS["anthropic_google"]["light"]),
        docsets=DocSetStore(ws).list_all(),
    )
    assert state.classifier is not None
    assert isinstance(state.classifier.backend, GeminiBatchBackend)


def test_soft_errors_keep_the_sync_format() -> None:
    assert soft_error(ClassificationFailed("no answer")) == "CLASSIFICATION_FAILED: no answer"
    assert soft_error(RuntimeError("boom")) == "RuntimeError: boom"
    block = classification_block(ClassificationConfig(model=DEFAULT_TEST_MODEL))
    assert block["performed"] is True and block["error"] is None


def test_a_resumed_job_reuses_the_docsets_it_created(tmp_path: Path) -> None:
    """A ``--no-wait`` job pauses after each file's wave; every resume replays
    the earlier files' replies and must re-use the DocSets they created (their
    ids are in later requests) instead of creating them again, and must not
    submit any request twice."""
    from dgml_core.auto_classification import CREATED_DOCSETS_STATE
    from dgml_core.batch.jobs import BatchJobStore, start_session
    from dgml_core.errors import BatchPending

    from .test_classification import _create_new_args

    ws = _ws(tmp_path / "ws")
    _invoices, fids = _seed_many(ws, 2)
    cfg = ClassificationConfig(model=DEFAULT_TEST_MODEL)
    names = iter(["Purchase Orders", "Packing Slips"])
    replies: dict[str, Any] = {}

    def script(request: Any) -> Any:
        # One fixed reply per distinct request: a replayed request is never
        # asked twice, and a new one gets a new DocSet name.
        # A real ModelResponse: a job stores (and later replays) only those.
        key = json.dumps(request.kwargs["messages"], sort_keys=True, default=str)
        if key not in replies:
            args = json.dumps(_create_new_args(name=next(names)))
            call = {
                "id": "call_1",
                "type": "function",
                "function": {"name": "create_new_docset", "arguments": args},
            }
            replies[key] = fake_model_response("", tool_calls=[call])
        return replies[key]

    provider = provider_of(DEFAULT_TEST_MODEL)
    backend = FakeBackend(script, provider=provider, polls_until_ended=1)
    register_backend(provider, lambda _cfg: backend)
    initial = [ds.id for ds in DocSetStore(ws).list_all()]
    job_id: str | None = None
    entries: list[dict[str, Any]] = []
    pauses = 0
    for _ in range(10):
        session = start_session(ws, command="file add", argv=["t"], job_id=job_id, wait=False)
        job_id = session.job_id
        store = DocSetStore(ws)
        docsets = [store.get(i) for i in initial]  # what the job started with
        state = prepare_bulk_classify(ws, config=cfg, docsets=docsets, poll_interval_s=0)
        entries = [{} for _ in fids]
        state.pending.extend(zip(entries, _added(ws, fids), strict=True))
        try:
            classify_bulk_batch(ws, state, config=cfg, docsets=docsets)
        except BatchPending as exc:
            pauses += 1
            session.close(exc)
            continue
        session.close(None)
        break
    assert pauses == 2  # one wave per file
    submitted = [
        json.dumps(r.kwargs, sort_keys=True, default=str) for w in backend.submitted for r in w
    ]
    assert len(submitted) == len(set(submitted)) == 2  # each request submitted once
    made = [ds.name for ds in DocSetStore(ws).list_all() if ds.id not in initial]
    assert sorted(made) == ["Packing Slips", "Purchase Orders"]  # none created twice
    assert [e["classification"]["decision"] for e in entries] == ["new", "new"]
    assert job_id is not None
    assert BatchJobStore(ws, job_id).load().status == "completed"
    assert CREATED_DOCSETS_STATE == "classify_created_docsets"


def test_a_failed_assignment_keeps_a_docset_an_earlier_run_created(tmp_path: Path) -> None:
    # A resumed job's `create` hands back the DocSet its first run made, which
    # other files may be assigned to by now: a failed add_file must not delete
    # it. One made just now is still cleaned up.
    ws = _ws(tmp_path / "ws")
    store = DocSetStore(ws)
    earlier = store.create(name="Invoices", description="d")
    decision = ClassificationDecision(
        decision=DecisionKind.NEW, new_name="Invoices", new_description="d"
    )
    hooks: list[Callable[[ClassificationDecision], tuple[DocSet, bool]]] = [
        lambda _d: (earlier, False),
        lambda _d: (store.create(name="Receipts", description="d"), True),
    ]
    for hook in hooks:
        block = classification_block(ClassificationConfig(model=DEFAULT_TEST_MODEL))
        apply_classification(ws, "missing", block, decision, None, lambda _ds: None, hook)
        assert block["error"] is not None
        assert block["docset_id"] is None
    names = [ds.name for ds in store.list_all()]
    assert names == ["Invoices"]
