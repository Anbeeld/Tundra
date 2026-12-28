"""The thinking budget's hold on a --batch engine (lane AGENT-TURN, P2b): GEN / BGEN hold=N:ID reaches the batch slots too.

The fake engine of test_parallel.py (a script speaking GEN / BGEN / T / DONE / BADM / BT / BDONE / BSTOP) is given the engine's side of the
hold, as generate.cpp has it: READY says "hold holdb"; a solo GEN ends after N emitted tokens unless token ID came first (DONE hold); a BGEN's
admission token counts toward N and its slot ends with BDONE hold at exactly N; once ID is emitted the hold is over.  What is tested is the
server: the key's count falls by what an earlier leg of the same pass already sent (the solo leg promoted to a slot), the finish "hold" ends
the pass, no key goes to an engine whose READY lacks holdb, and the tokens of a held pass are exactly the first N of the unheld reply."""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import HOLD_KEY, HOLD_TOKEN_KEY, HOLD_USE_KEY, Service, StrataEngine  # noqa: E402
from serve.test_parallel import FAKE_BATCH, FakeEngineCase  # noqa: E402


def with_hold(script: str, says_holdb: bool = True, says_holdtok: bool = False) -> str:
    """FAKE_BATCH with the engine's hold (every replaced text must be there once: a change of the fake fails loudly here)."""
    def swap(text, old, new):
        assert text.count(old) == 1, old
        return text.replace(old, new)
    caps = (" holdb" if says_holdb else "") + (" holdtok" if says_holdtok else "")
    s = swap(script, 'print("READY 4096 stop", flush=True)', 'print("READY 4096 stop hold%s", flush=True)' % caps)
    s = swap(s, '        ids = f[-1].split(",")\n',
             '        ids = f[-1].split(",")\n'
             '        hold = next(((int(x[5:].split(":")[0]), int(x[5:].split(":")[1])) for x in f if x.startswith("hold=")), None)\n'
             '        hold_id = next((x[8:] for x in f if x.startswith("hold_id=")), None)\n'
             '        hold_use = next((x[9:] for x in f if x.startswith("hold_use=")), None)\n')
    s = swap(s, 'log.write(f"{f[0]} {slot} {len(ids)} {max(len(active), 0)}" + (" sr" if "slot_read=1" in f else "") + "\\n"); log.flush()',
             'log.write(f"{f[0]} {slot} {len(ids)} {max(len(active), 0)}" + (" sr" if "slot_read=1" in f else "") + '
             '(f" hold_id={hold_id}" if hold_id else "") + (f" hold_use={hold_use}" if hold_use else "") + '
             'f" hold={hold[0] if hold else None}:{hold[1] if hold else None}\\n"); log.flush()')
    s = swap(s, '    if line.startswith("BSTOP "):\n',
             '    if line.startswith("UNHOLD "):\n'
             '        log.write(f"UNHOLD {line.split()[1]}\\n"); log.flush()\n'
             '        continue\n'
             '    if line.startswith("BSTOP "):\n')
    s = swap(s, "        out = 0\n        for t in toks[:n]:\n            if stop.is_set():\n                break\n            print(f\"T {t}\", flush=True)\n            out += 1\n            time.sleep(STEP)\n"
                "        fin = \"stop\" if out and toks[out - 1] == 257 else (\"cancel\" if stop.is_set() else \"length\")\n",
             "        out = 0\n        hold_on = hold is not None\n        for t in toks[:n]:\n            if stop.is_set():\n                break\n"
             "            if hold_on and out >= hold[0]:\n                break\n"
             "            print(f\"T {t}\", flush=True)\n            out += 1\n            if hold_on and t == hold[1]:\n                hold_on = False\n            time.sleep(STEP)\n"
             "        fin = \"stop\" if out and toks[out - 1] == 257 else (\"cancel\" if stop.is_set() else "
             "\"hold\" if hold_on and out >= hold[0] and (out < n or slot is not None) else \"length\")\n")
    s = swap(s, "                active[slot] = [toks[1:], max_new, 1]\n", "                active[slot] = [toks[1:], max_new, 1, hold, hold_on]\n")
    s = swap(s, "        left, max_new, produced = active[b]\n", "        left, max_new, produced, hold, hold_on = active[b]\n")
    s = swap(s, "        print(f\"BT {b} {t}\", flush=True)\n        if b in meta:\n            meta[b][1].append(t)\n"
                "        if t == 257 or produced >= max_new:\n"
                "            fin = 'stop' if t == 257 else 'cancel' if b in stopped else 'length'\n",
             "        print(f\"BT {b} {t}\", flush=True)\n        if b in meta:\n            meta[b][1].append(t)\n"
             "        if hold_on and t == hold[1]:\n            hold_on = False\n"
             "        if t == 257 or produced >= max_new or (hold_on and produced >= hold[0]):\n"
             "            fin = 'stop' if t == 257 else 'cancel' if b in stopped else 'length' if produced >= max_new else 'hold'\n")
    s = swap(s, "            active[b] = [left, max_new, produced]\n", "            active[b] = [left, max_new, produced, hold, hold_on]\n")
    return s


REPLY = list(b"ok, " + b"la " * 15 + b"done.") + [257]     # what the fake engine says to a prompt with LONGREPLY in it (then <|im_end|>)
NO_ID = 199                                                 # a token the reply never has: the hold stays on
COMMA = ord(",")                                            # the reply's third token: the hold ends there


class HoldBatchCase(FakeEngineCase):
    def start_hold(self, slots=2, says_holdb=True, says_holdtok=False, **kw):
        import serve.test_parallel as tp
        old = tp.FAKE_BATCH
        tp.FAKE_BATCH = with_hold(FAKE_BATCH, says_holdb, says_holdtok=says_holdtok)
        try:
            self.start(slots, **kw)
        finally:
            tp.FAKE_BATCH = old

    def run_pass(self, text, max_new, hold):
        """One engine pass through generate (the real StrataEngine.generate -> generate_batched): -> (tokens, finish)"""
        ids = list(text.encode())
        cancel = threading.Event()
        sampling = {HOLD_KEY: hold} if hold else {}
        out = [t for t in self.engine.generate(ids, max_new, sampling, cancel) if t is not None]
        return out, (self.engine.last or {}).get("finish")

    def requests(self):
        return [ln.split() for ln in self.log.read_text().splitlines()] if self.log.exists() else []


class SoloAndSlots(HoldBatchCase):
    def test_a_batch_engine_says_holdb_in_ready(self):
        self.start_hold()
        self.assertTrue(self.engine.can_hold)
        self.assertTrue(self.engine.can_hold_batch)

    def test_an_engine_without_holdb_says_so(self):
        self.start_hold(says_holdb=False)
        self.assertTrue(self.engine.can_hold)
        self.assertFalse(self.engine.can_hold_batch)

    def test_old_server_new_engine_the_tokens_are_ignored_and_no_key_means_no_hold(self):
        """Mixed versions, old server + new engine: the server before P2 reads READY with `"stop" in f[2:]` and sends no hold key.  The new
        engine's extra READY tokens change nothing it reads (can_stop, the context), and a request with no key runs as it always did,
        through the solo path and through a slot."""
        self.start_hold()
        self.assertTrue(self.engine.can_stop)
        self.assertEqual(self.engine.max_context, 4096)
        results = {}

        def first():
            results["first"] = self.run_pass("LONGREPLY first", 64, None)

        t = threading.Thread(target=first)
        t.start()
        time.sleep(0.15)
        results["second"] = self.run_pass("LONGREPLY second", 64, None)     # admitted into a slot
        t.join(30)
        self.assertEqual(results["first"][0], REPLY)
        self.assertEqual(results["second"][0], REPLY)
        self.assertEqual({results["first"][1], results["second"][1]}, {"stop"})
        self.assertTrue(any(r[0] == "BGEN" for r in self.requests()))
        self.assertTrue(all(r[-1] == "hold=None:None" for r in self.requests()))

    def test_alone_the_solo_path_ends_at_the_hold(self):
        self.start_hold()
        got, finish = self.run_pass("LONGREPLY please", 64, (12, NO_ID))
        self.assertEqual(got, REPLY[:12])
        self.assertEqual(finish, "hold")
        gen = [r for r in self.requests() if r[0] == "GEN"]
        self.assertEqual(len(gen), 1)
        self.assertEqual(gen[0][-1], "hold=12:%d" % NO_ID)

    def test_the_hold_ends_when_its_token_comes_first(self):
        self.start_hold()
        got, finish = self.run_pass("LONGREPLY please", 64, (12, COMMA))
        self.assertEqual(got, REPLY)           # </think> came at the third token: the pass runs on to its own end
        self.assertEqual(finish, "stop")

    def test_no_hold_no_key(self):
        self.start_hold()
        got, finish = self.run_pass("LONGREPLY please", 64, None)
        self.assertEqual(got, REPLY)
        self.assertTrue(all(r[-1] == "hold=None:None" for r in self.requests()))

    def test_a_request_that_goes_to_a_slot_ends_at_the_hold(self):
        """Another request holds the solo path: this one is admitted into a slot (BGEN) and its slot ends with BDONE hold at exactly N."""
        self.start_hold()
        results = {}

        def first():
            results["first"] = self.run_pass("LONGREPLY first", 64, None)

        t = threading.Thread(target=first)
        t.start()
        time.sleep(0.15)
        got, finish = self.run_pass("LONGREPLY second", 64, (20, NO_ID))
        t.join(30)
        self.assertEqual(got, REPLY[:20])
        self.assertEqual(finish, "hold")
        self.assertEqual(results["first"][0], REPLY)
        bgen = [r for r in self.requests() if r[0] == "BGEN" and r[-1].startswith("hold=20")]
        self.assertEqual(len(bgen), 1, self.requests())

    def test_a_solo_leg_promoted_to_a_slot_holds_what_is_left(self):
        """The pass starts alone (GEN, hold=N), another request arrives, the pass is stopped and goes on in a slot: its key counts the tokens
        the solo leg already sent, and the pass still ends at exactly N tokens in all."""
        self.start_hold()
        results = {}

        def first():
            results["first"] = self.run_pass("LONGREPLY first", 64, (40, NO_ID))

        t = threading.Thread(target=first)
        t.start()
        time.sleep(0.15)
        other = self.run_pass("LONGREPLY other", 64, None)
        t.join(30)
        got, finish = results["first"]
        self.assertEqual(got, REPLY[:40])
        self.assertEqual(finish, "hold")
        self.assertEqual(other[0], REPLY)
        keys = [r[-1] for r in self.requests() if r[0] in ("GEN", "BGEN") and r[-1] != "hold=None:None"]
        self.assertEqual(keys[0], "hold=40:%d" % NO_ID)
        legs = [int(k.split("=")[1].split(":")[0]) for k in keys]
        self.assertTrue(all(n <= 40 for n in legs) and legs == sorted(legs, reverse=True), keys)

    def test_the_tokens_of_a_held_pass_are_the_first_n_of_the_unheld_reply(self):
        self.start_hold()
        for n in (1, 2, 3, 10, 30, 53):
            with self.subTest(n=n):
                got, finish = self.run_pass("LONGREPLY please", 64, (n, NO_ID))
                self.assertEqual(got, REPLY[:n])
                self.assertEqual(finish, "hold")


class HoldTokenAndCleanup(HoldBatchCase):
    def test_restart_while_waiting_for_write_lock(self):
        import io
        from types import SimpleNamespace
        from serve.server import EngineDied
        eng = object.__new__(StrataEngine)
        eng.gen = 1
        eng.proc = SimpleNamespace(stdin=io.StringIO())

        class RestartAtLock:
            def __enter__(self):
                eng.gen = 2
                eng.proc = SimpleNamespace(stdin=io.StringIO())

            def __exit__(self, *args):
                pass

        eng.wlock = RestartAtLock()
        with self.assertRaises(EngineDied):
            eng._send("BGEN 0 4 hold_use=99 11,12,13", born=1)
        self.assertEqual(eng.proc.stdin.getvalue(), "")

    def test_cache_opt_out_never_registers_as_co_read_follower(self):
        from unittest.mock import patch
        self.start_hold(says_holdtok=True)
        eng = self.engine
        seen = []

        def decline(*args, **kwargs):
            seen.append(kwargs.get("prompt"))
            yield from ()
            return False

        ids = [11, 12, 13, 14]
        with patch("serve.server.COALESCE_PREFILL", 4), patch.object(eng, "_take_control", decline):
            for opts in ({}, {"cache_prompt": 0}, {"cache_prompt": False, HOLD_KEY: (3, 99)},
                         {"strata_checkpoint": False}, {HOLD_USE_KEY: eng.alloc_hold_token()}):
                list(eng.generate(ids, 16, opts, threading.Event()))
        self.assertEqual(seen, [ids, None, None, None, None])

    def test_bdone_native_counters_and_invalid_numbers(self):
        eng = object.__new__(StrataEngine)
        for tail in ("1.0 read=1 read=2", "1.0 drafts=2:1 drafts=1:1", "1.0 drafts=3:²",
                     "1.0 unknown=1", "1.0 1 2 3"):
            self.assertIsNone(eng._parse_bdone("BDONE 0 3 hold " + tail, 0))
        for bad in ("²", "1" * 5000):
            self.assertIsNone(eng._parse_bdone(f"BDONE 0 {bad} hold 1.0", 0))
        eng.split_engine = True
        self.assertEqual(eng._parse_bdone("BDONE 0 3 stop 1.0 1 2 3", 0, 3)["drafts"], (2, 1))

    def test_ready_holdtok_capability(self):
        self.start_hold(says_holdtok=True)
        self.assertTrue(self.engine.can_hold_token)

    def test_ready_without_holdtok_defaults_false(self):
        self.start_hold(says_holdtok=False)
        self.assertFalse(self.engine.can_hold_token)

    def test_early_close_at_hold_boundary_releases_slot_and_publishes_token(self):
        """Consumer closes generator right after the N-th token (before iterating to BDONE):
        finally: reads BDONE hold synchronously, frees slot_busy/slot_claims, and records slot_held + slot_hold_token."""
        self.start_hold(says_holdtok=True)
        blocker_done = {}

        def first():
            blocker_done["v"] = self.run_pass("LONGREPLY blocker", 64, None)

        th = threading.Thread(target=first)
        th.start()
        time.sleep(0.15)
        ids = list(b"LONGREPLY held_owner")
        tok = self.engine.alloc_hold_token()
        cancel = threading.Event()
        gen = self.engine.generate(ids, 64, {HOLD_KEY: (10, NO_ID), HOLD_TOKEN_KEY: tok}, cancel)
        got = []
        try:
            for t in gen:
                if t is None:
                    continue
                got.append(t)
                if len(got) >= 10:
                    break
        finally:
            gen.close()
        th.join(30)
        self.assertEqual(got, REPLY[:10])
        self.assertEqual((self.engine.last or {}).get("finish"), "hold")
        self.assertFalse(any(self.engine.slot_busy))
        self.assertEqual(self.engine.slot_claims, set())
        self.assertIn(tok, self.engine.slot_hold_token)
        b = self.engine.slot_hold_token.index(tok)
        self.assertTrue(self.engine.slot_held[b])
        # Owner with matching hold_use routes to slot b; foreign request without token sees 0 prefix and picks another slot.
        with self.engine.slot_cv:
            self.assertEqual(self.engine._slot_prefix(b, self.engine.slot_held[b] + [1, 2], {}, hold_use=0), 0)
            self.assertGreater(self.engine._slot_prefix(b, self.engine.slot_held[b] + [1, 2], {}, hold_use=tok), 0)
            self.assertEqual(self.engine._pick_slot_for(self.engine.slot_held[b] + [1, 2], hold_use=tok), b)
            self.assertNotEqual(self.engine.pick_slot(self.engine.slot_held[b] + [1, 2]), b)
        # Explicit UNHOLD clears slot_held + slot_hold_token and sends UNHOLD <tok> to engine.
        self.engine.unhold(tok)
        self.assertEqual(self.engine.slot_hold_token[b], 0)
        self.assertEqual(self.engine.slot_held[b], [])
        time.sleep(0.1)
        self.assertIn(["UNHOLD", str(tok)], self.requests())

    def test_finally_malformed_nonfinite_and_cancel_bdone_never_leak_slot_or_publish_held(self):
        """Malformed BDONE, nonfinite BDONE, and cancel BDONE in generate_batched finally: must always
        release slot_busy/slot_claims and ctl, and must never publish slot_held or slot_hold_token."""
        import queue as _q
        self.start_hold(says_holdtok=True)
        for bad_line in ("BDONE 0 5 hold not_a_float", "BDONE 0 5", "BDONE 0 5 nonfinite 1.0", "BDONE 0 5 cancel 1.0"):
            with self.subTest(bad_line=bad_line):
                eng = self.engine
                # Inject a controlled slot exchange by intercepting _bdone_after_eos on an active BGEN slot.
                orig_after = eng._bdone_after_eos
                orig_send = eng._send

                def fake_after(slot, wait_s=2.0, q=None):
                    # Drain the real BDONE so the fake engine stays clean, then return the injected bad BDONE.
                    orig_after(slot, wait_s=wait_s, q=q)
                    return bad_line

                eng._bdone_after_eos = fake_after
                try:
                    blocker = threading.Thread(target=lambda: self.run_pass("LONGREPLY block", 64, None))
                    blocker.start()
                    time.sleep(0.15)
                    tok = eng.alloc_hold_token()
                    cancel = threading.Event()
                    gen = eng.generate(list(b"LONGREPLY case"), 64, {HOLD_KEY: (6, NO_ID), HOLD_TOKEN_KEY: tok}, cancel)
                    got = []
                    try:
                        for t in gen:
                            if t is None:
                                continue
                            got.append(t)
                            if len(got) >= 6:
                                break
                    finally:
                        gen.close()
                    blocker.join(30)
                finally:
                    eng._bdone_after_eos = orig_after
                    eng._send = orig_send
                self.assertFalse(any(eng.slot_busy), f"slot_busy leaked on {bad_line}")
                self.assertEqual(eng.slot_claims, set(), f"slot_claims leaked on {bad_line}")
                self.assertTrue(eng.ctl.acquire(blocking=False), f"ctl lock leaked on {bad_line}")
                eng.ctl.release()
                self.assertNotIn(tok, eng.slot_hold_token, f"slot_hold_token published on {bad_line}")
                for b in range(eng.batch):
                    if eng.slot_held[b]:
                        self.assertNotIn(b"case", bytes(x & 255 for x in eng.slot_held[b]))

    def test_service_run_passes_hold_token_and_revokes_on_cancel_or_no_room(self):
        """Service._run mints hold_id on Pass 1, redeems hold_use on Pass 2, strips client-supplied
        internal hold keys, and guarantees UNHOLD when Pass 2 does not run (cancel / GeneratorExit / no max_new room)."""
        from serve.frontend import ChatTemplate
        from serve.test_thinking_hold import ROOT, ThinkTokenizer

        def make_svc(replies):
            tok = ThinkTokenizer()
            class TokFakeEngine:
                can_hold = True
                can_hold_batch = True
                can_hold_token = True
                max_context = 4096
                gen = 1

                def __init__(self):
                    self.calls = []
                    self.unheld = []
                    self.last = None
                    self._next = 0
                    self._replies = list(replies)

                def alloc_hold_token(self):
                    self._next += 1
                    return self._next

                def unhold(self, token, born=None):
                    self.unheld.append((token, born))

                def alive(self):
                    return True

                def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                    self.calls.append(dict(sampling or {}))
                    toks, fin = self._replies.pop(0)
                    for t in toks:
                        yield t
                    self.last = {"generated": len(toks), "prompt": len(ids), "finish": fin,
                                 "prompt_ms": 1.0, "decode_ms": 1.0, "reused": 0}
            eng = TokFakeEngine()
            svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
            return svc, eng, tok

        # 1) Normal Pass 1 (hold) -> Pass 2 (wrap-up) consumes token and strips hostile client keys; zero UNHOLD.
        svc, eng, tok = make_svc([(list(b"aaaa"), "hold"), (list(b"answer.") + [257], "stop")])
        hostile = {"temperature": 0.0, "reasoning_budget_tokens": 4, "cache_prompt": 0,
                   HOLD_KEY: (999, 1), HOLD_TOKEN_KEY: 999, HOLD_USE_KEY: 888}
        list(svc._run(list(b"prompt"), True, None, 128, hostile, threading.Event()))
        self.assertEqual(len(eng.calls), 2)
        for call in eng.calls:
            self.assertEqual(StrataEngine.sampling_keys(call).split().count("cache_prompt=0"), 1)
        self.assertEqual(eng.calls[0].get(HOLD_TOKEN_KEY), 1)
        self.assertNotIn(HOLD_USE_KEY, eng.calls[0])
        self.assertEqual(eng.calls[1].get(HOLD_USE_KEY), 1)
        self.assertNotIn(HOLD_TOKEN_KEY, eng.calls[1])
        self.assertEqual(eng.unheld, [])

        # 2) max_new exhausted right after Pass 1 hold (no room for wrap-up + answer): Pass 2 never runs -> UNHOLD(1)!
        svc2, eng2, _ = make_svc([(list(b"aaaa"), "hold")])
        list(svc2._run(list(b"prompt"), True, None, 6, {"temperature": 0.0, "reasoning_budget_tokens": 4}, threading.Event()))
        self.assertEqual(len(eng2.calls), 1)
        self.assertEqual(eng2.unheld, [(1, 1)])

        # 3) Client disconnects (GeneratorExit) mid-Pass 1 -> UNHOLD(1)!
        svc3, eng3, _ = make_svc([(list(b"aaaa"), "hold")])
        stream = svc3._run(list(b"prompt"), True, None, 128, {"temperature": 0.0, "reasoning_budget_tokens": 4}, threading.Event())
        next(stream)
        stream.close()
        self.assertEqual(eng3.unheld, [(1, 1)])

    def test_v3_strict_bdone_negative_matrix(self):
        """All 5 reviewer negative BDONE cases + can_hold_batch=False must reject invalid state,
        never leave slot_held/slot_hold_token published, and send UNHOLD on invalid hold."""
        self.start_hold(says_holdtok=True)
        eng = self.engine

        # Subtests 1-4: injected BDONE lines in finally: at N=5
        cases = [
            ("garbage_count", "BDONE {slot} garbage hold 1.0", "error", True),
            ("nan_ms", "BDONE {slot} 5 hold nan", "error", True),
            ("trailing_invalid", "BDONE {slot} 5 hold invalid", "error", True),
            ("invalid_finish", "BDONE {slot} 5 invalid 1.0", "error", True),
            ("cancel_at_n", "BDONE {slot} 5 cancel 1.0", "cancel", False),
        ]
        for label, tmpl, want_finish, expect_unhold in cases:
            with self.subTest(case=label):
                orig_after = eng._bdone_after_eos
                used_slot = {}

                def fake_after(slot, wait_s=2.0, q=None):
                    used_slot["s"] = slot
                    orig_after(slot, wait_s=wait_s, q=q)
                    return tmpl.format(slot=slot)

                eng._bdone_after_eos = fake_after
                try:
                    blocker = threading.Thread(target=lambda: self.run_pass("LONGREPLY block", 64, None))
                    blocker.start()
                    time.sleep(0.15)
                    tok = eng.alloc_hold_token()
                    cancel = threading.Event()
                    gen = eng.generate(list(b"LONGREPLY neg_" + label.encode()), 64,
                                       {HOLD_KEY: (5, NO_ID), HOLD_TOKEN_KEY: tok}, cancel)
                    got = []
                    try:
                        for t in gen:
                            if t is None:
                                continue
                            got.append(t)
                            if len(got) >= 5:
                                break
                    finally:
                        gen.close()
                    blocker.join(30)
                finally:
                    eng._bdone_after_eos = orig_after

                s = used_slot["s"]
                self.assertEqual(eng.last.get("finish"), want_finish, f"{label}: last={eng.last}")
                self.assertEqual(eng.slot_held[s], [], f"{label}: slot_held leaked")
                self.assertEqual(eng.slot_hold_token[s], 0, f"{label}: slot_hold_token leaked")
                self.assertFalse(any(eng.slot_busy))
                self.assertEqual(eng.slot_claims, set())
                if expect_unhold:
                    time.sleep(0.05)
                    self.assertIn(["UNHOLD", str(tok)], self.requests(), f"{label}: missing UNHOLD")

        # Subtest 5: closing ID at token 3, then consumer closes at N=5 (both max_new > 5 and max_new == 5 with spoofed hold)
        # LONGREPLY emits b"ok, ..." -> token 3 is ord(',') == 44.
        with self.subTest(case="closing_id_before_n_background_release"):
            blocker = threading.Thread(target=lambda: self.run_pass("LONGREPLY block", 64, None))
            blocker.start()
            time.sleep(0.15)
            tok = eng.alloc_hold_token()
            cancel = threading.Event()
            gen = eng.generate(list(b"LONGREPLY close3"), 64, {HOLD_KEY: (5, ord(",")), HOLD_TOKEN_KEY: tok}, cancel)
            got = []
            try:
                for t in gen:
                    if t is None:
                        continue
                    got.append(t)
                    if len(got) >= 5:
                        break
            finally:
                gen.close()
            blocker.join(30)
            # Wait for background _release_slot_when_done to finish freeing the slot
            deadline = time.time() + 5.0
            while any(eng.slot_busy) and time.time() < deadline:
                time.sleep(0.02)
            self.assertEqual(got[2], ord(","))
            self.assertNotIn(tok, eng.slot_hold_token)
            self.assertFalse(any(eng.slot_busy))

        with self.subTest(case="closing_id_before_n_spoofed_hold_bdone"):
            orig_after = eng._bdone_after_eos
            used_slot = {}

            def fake_after_spoof(slot, wait_s=2.0, q=None):
                used_slot["s"] = slot
                orig_after(slot, wait_s=wait_s, q=q)
                return f"BDONE {slot} 5 hold 1.0"

            eng._bdone_after_eos = fake_after_spoof
            try:
                blocker = threading.Thread(target=lambda: self.run_pass("LONGREPLY block", 64, None))
                blocker.start()
                time.sleep(0.15)
                tok = eng.alloc_hold_token()
                gen = eng.generate(list(b"LONGREPLY spoof5"), 5,
                                   {HOLD_KEY: (5, ord(",")), HOLD_TOKEN_KEY: tok}, threading.Event())
                got = []
                try:
                    for t in gen:
                        if t is None:
                            continue
                        got.append(t)
                        if len(got) >= 5:
                            break
                finally:
                    gen.close()
                blocker.join(30)
            finally:
                eng._bdone_after_eos = orig_after
            s = used_slot["s"]
            self.assertEqual(eng.last.get("finish"), "error")
            self.assertEqual(eng.slot_held[s], [])
            self.assertEqual(eng.slot_hold_token[s], 0)
            time.sleep(0.05)
            self.assertIn(["UNHOLD", str(tok)], self.requests())

        # Subtest 6: can_hold_batch=False must reject BDONE ... hold
        with self.subTest(case="can_hold_batch_false"):
            orig_after = eng._bdone_after_eos
            orig_can = eng.can_hold_batch
            used_slot = {}

            def fake_after_no_cap(slot, wait_s=2.0, q=None):
                used_slot["s"] = slot
                orig_after(slot, wait_s=wait_s, q=q)
                return f"BDONE {slot} 5 hold 1.0"

            eng._bdone_after_eos = fake_after_no_cap
            eng.can_hold_batch = False
            try:
                blocker = threading.Thread(target=lambda: self.run_pass("LONGREPLY block", 64, None))
                blocker.start()
                time.sleep(0.15)
                tok = eng.alloc_hold_token()
                gen = eng.generate(list(b"LONGREPLY nocap"), 5,
                                   {HOLD_KEY: (5, NO_ID), HOLD_TOKEN_KEY: tok}, threading.Event())
                got = []
                try:
                    for t in gen:
                        if t is None:
                            continue
                        got.append(t)
                        if len(got) >= 5:
                            break
                finally:
                    gen.close()
                blocker.join(30)
            finally:
                eng._bdone_after_eos = orig_after
                eng.can_hold_batch = orig_can
            s = used_slot["s"]
            self.assertEqual(eng.last.get("finish"), "error")
            self.assertEqual(eng.slot_held[s], [])
            self.assertEqual(eng.slot_hold_token[s], 0)
            time.sleep(0.05)
            self.assertIn(["UNHOLD", str(tok)], self.requests())

    def test_v3_service_ensure_loaded_failure_no_unbound_local_error(self):
        """ensure_loaded() raising before the pass loop must not hit UnboundLocalError on pending_hold."""
        from serve.frontend import ChatTemplate
        from serve.server import EngineDied
        from serve.test_thinking_hold import ROOT, ThinkTokenizer

        class DeadEngine:
            max_context = 4096
            can_hold = True
            can_hold_batch = True
            can_hold_token = True
            gen = 1

            def alive(self):
                return False

        tok = ThinkTokenizer()
        svc = Service(DeadEngine(), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.ensure_loaded = lambda: (_ for _ in ()).throw(EngineDied("load failed"))
        with self.assertRaises(EngineDied):
            list(svc._run(list(b"prompt"), True, None, 32, {"reasoning_budget_tokens": 4}, threading.Event()))

    def test_v3_take_control_queue_wait_expired_and_gen_change_hold_safety(self):
        """QueueWaitExpired in first _take_control must send UNHOLD; gen change during _take_control
        must drop stale hold_use and never transmit it to the new generation."""
        from serve.server import QueueWaitExpired
        from serve.server_parts.base import HOLD_GEN_KEY
        self.start_hold(says_holdtok=True)
        eng = self.engine

        # 1) QueueWaitExpired inside first _take_control -> UNHOLD sent!
        unheld = []
        orig_unhold = eng.unhold
        orig_tc = eng._take_control

        def rec_unhold(tok, born=None):
            unheld.append((tok, born))
            orig_unhold(tok, born)

        def fail_tc(*args, **kwargs):
            if False:
                yield None
            raise QueueWaitExpired("expired")

        eng.unhold = rec_unhold
        eng._take_control = fail_tc
        try:
            tok = eng.alloc_hold_token()
            with self.assertRaises(QueueWaitExpired):
                list(eng.generate(list(b"hello"), 8, {HOLD_USE_KEY: tok, HOLD_GEN_KEY: eng.gen}, threading.Event()))
        finally:
            eng.unhold = orig_unhold
            eng._take_control = orig_tc
        self.assertEqual(unheld, [(tok, eng.gen)])
        time.sleep(0.05)
        self.assertIn(["UNHOLD", str(tok)], self.requests())

        # 2) gen advances while waiting in _take_control -> stale hold_use MUST NOT be sent!
        sent_lines = []
        orig_send = eng._send
        orig_tc2 = eng._take_control
        orig_gen = eng.gen

        def bump_tc(*args, **kwargs):
            ok = yield from orig_tc2(*args, **kwargs)
            eng.gen = orig_gen + 1
            return ok

        def cap_send(line, **kwargs):
            sent_lines.append(line)
            return orig_send(line, **kwargs)

        eng._take_control = bump_tc
        eng._send = cap_send
        try:
            tok2 = eng.alloc_hold_token()
            # Keep generate_batched running cleanly on solo path after gen bump
            list(eng.generate(list(b"hello"), 4, {HOLD_USE_KEY: tok2, HOLD_GEN_KEY: orig_gen}, threading.Event()))
        finally:
            eng._take_control = orig_tc2
            eng._send = orig_send
            eng.gen = orig_gen
        gen_lines = [ln for ln in sent_lines if ln.startswith(("GEN ", "BGEN "))]
        self.assertTrue(gen_lines)
        for ln in gen_lines:
            self.assertNotIn(f"hold_use={tok2}", ln, f"stale hold_use sent after gen change: {ln}")

    def test_v3_early_bgen_refusal_retry_preserves_hold_use_and_exhaustion_unholds(self):
        """Transient ERR BGEN: retry (#1994) must preserve hold_use on the retry; exhausted retries
        (GpuBusy) must revoke hold_use via UNHOLD."""
        from serve.server import GpuBusy
        from serve.server_parts.base import HOLD_GEN_KEY
        self.start_hold(says_holdtok=True)
        eng = self.engine

        # Case A: first BGEN fails with transient ERR BGEN:, second BGEN succeeds with hold_use intact.
        bgen_sent = []
        orig_send = eng._send
        orig_ctl = eng._control
        fail_once = {"left": 1, "last_line": ""}

        def send_rec(line, **kwargs):
            if line.startswith("BGEN "):
                fail_once["last_line"] = line
                if f"hold_use={tok}" in line:
                    bgen_sent.append(line)
            return orig_send(line, **kwargs)

        def ctl_once(*args, **kwargs):
            if eng._ctl_mode == "batch" and fail_once["left"] > 0 and f"hold_use={tok}" in fail_once["last_line"]:
                fail_once["left"] -= 1
                # Drain real engine response so pipe stays synced, then raise simulated ERR BGEN
                for _ in orig_ctl(*args, **kwargs):
                    pass
                # If real fake engine admitted the slot, stop it cleanly first
                if eng._ctl_result and eng._ctl_result[1]:
                    b = int(fail_once["last_line"].split()[1])
                    orig_send(f"BSTOP {b}")
                    eng._bdone_after_eos(b, q=eng.slot_q[b])
                eng._ctl_erred = True
                raise ValueError("BGEN: slot busy (simulated)")
            return (yield from orig_ctl(*args, **kwargs))

        tok = eng.alloc_hold_token()
        orig_park_a = eng.SLOT_PARK_S
        eng.SLOT_PARK_S = 0.05
        eng._send = send_rec
        eng._control = ctl_once
        try:
            blocker = threading.Thread(target=lambda: self.run_pass("LONGREPLY block", 64, None))
            blocker.start()
            time.sleep(0.15)
            list(eng.generate(list(b"hi"), 4, {HOLD_USE_KEY: tok, HOLD_GEN_KEY: eng.gen}, threading.Event()))
            blocker.join(30)
        finally:
            eng._send = orig_send
            eng._control = orig_ctl
            eng.SLOT_PARK_S = orig_park_a
        self.assertGreaterEqual(len(bgen_sent), 2, f"expected retry BGEN: {bgen_sent}")
        self.assertIn(f"hold_use={tok}", bgen_sent[0])
        self.assertIn(f"hold_use={tok}", bgen_sent[1])

        # Case B: exhausted ERR BGEN: retries -> GpuBusy revokes hold_use via UNHOLD.
        unheld = []
        orig_unhold = eng.unhold
        orig_ctl2 = eng._control
        last_bgen2 = {"line": ""}
        tok2 = eng.alloc_hold_token()

        def send_rec2(line, **kwargs):
            if line.startswith("BGEN "):
                last_bgen2["line"] = line
            return orig_send(line, **kwargs)

        def rec_unhold(t, born=None):
            unheld.append((t, born))
            orig_unhold(t, born)

        def ctl_always_refuse(*args, **kwargs):
            if eng._ctl_mode == "batch" and f"hold_use={tok2}" in last_bgen2["line"]:
                for _ in orig_ctl2(*args, **kwargs):
                    pass
                if eng._ctl_result and eng._ctl_result[1]:
                    b = int(last_bgen2["line"].split()[1])
                    orig_send(f"BSTOP {b}")
                    eng._bdone_after_eos(b, q=eng.slot_q[b])
                eng._ctl_erred = True
                raise ValueError("BGEN: slot busy forever")
            return (yield from orig_ctl2(*args, **kwargs))

        eng._send = send_rec2
        eng.unhold = rec_unhold
        eng._control = ctl_always_refuse
        orig_max = eng.BGEN_REFUSALS_MAX
        orig_park = eng.SLOT_PARK_S
        eng.BGEN_REFUSALS_MAX = 1
        eng.SLOT_PARK_S = 0.05
        try:
            blocker = threading.Thread(target=lambda: self.run_pass("LONGREPLY block", 64, None))
            blocker.start()
            time.sleep(0.15)
            with self.assertRaises(GpuBusy):
                list(eng.generate(list(b"hi2"), 4, {HOLD_USE_KEY: tok2, HOLD_GEN_KEY: eng.gen}, threading.Event()))
            blocker.join(30)
        finally:
            eng._send = orig_send
            eng.unhold = orig_unhold
            eng._control = orig_ctl2
            eng.BGEN_REFUSALS_MAX = orig_max
            eng.SLOT_PARK_S = orig_park
        self.assertEqual(unheld, [(tok2, eng.gen)])
        time.sleep(0.05)
        self.assertIn(["UNHOLD", str(tok2)], self.requests())


if __name__ == "__main__":
    unittest.main()
