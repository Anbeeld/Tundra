"""Data-parallel replicas (serve/replicas.py): the config, the router, and the real Service over HTTP with two fake
engines (the fake of test_parallel.py) behind a ReplicaEngine."""
import collections
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.replicas import (BLOCK, ReplicaConfigError, ReplicaEngine, Router, cpu_sets, gpu_groups, remove_arena,
                            replica_cfg, shared_arena_plan, sweep_stale_arenas)
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve
from serve.test_parallel import FAKE_BATCH


class Config(unittest.TestCase):
    def test_a_number_cuts_the_gpu_list(self):
        self.assertEqual(gpu_groups({"gpu": [0, 1, 2, 3], "replicas": 2}), [[0, 1], [2, 3]])
        self.assertEqual(gpu_groups({"gpu": "0,1,2,3", "replicas": 4}), [[0], [1], [2], [3]])
        self.assertEqual(gpu_groups({"gpu": [0, 1], "replicas": 1}), [])
        self.assertEqual(gpu_groups({"gpu": [0, 1]}), [])

    def test_named_groups(self):
        self.assertEqual(gpu_groups({"replicas": [{"gpus": [0, 1]}, {"gpus": [2]}]}), [[0, 1], [2]])
        self.assertEqual(gpu_groups({"replicas": [{"gpus": [0, 1]}]}), [])

    def test_mistakes_are_said(self):
        for cfg in ({"gpu": [0, 1, 2], "replicas": 2}, {"replicas": 2}, {"replicas": "2"},
                    {"replicas": [{"gpus": [0, 1]}, {"gpus": [1, 2]}]}, {"replicas": [{"gpus": []}, {"gpus": [1]}]}):
            with self.assertRaises(ReplicaConfigError, msg=cfg):
                gpu_groups(cfg)

    def test_replica_cfg(self):
        cfg = {"gpu": [0, 1, 2, 3], "args": ["--x"], "log": "/l/strata.log", "hip_ordinal": 1, "env": {"A": "1"},
               "expert_profile_save": "/p/prof.bin",
               "replicas": [{"gpus": [0, 1], "env": {"B": 2}}, {"gpus": [2, 3], "args": ["--y"]}]}
        a, b = replica_cfg(cfg, 0, [0, 1]), replica_cfg(cfg, 1, [2, 3])
        self.assertEqual((a["gpu"], b["gpu"]), ([0, 1], [2, 3]))
        self.assertEqual((a["log"], b["log"]), ("/l/strata.r0.log", "/l/strata.r1.log"))
        self.assertEqual(a["env"], {"A": "1", "B": "2"})
        self.assertEqual(b["args"], ["--x", "--y"])
        self.assertNotIn("replicas", a)
        self.assertNotIn("hip_ordinal", a)
        self.assertEqual(a["expert_profile_save"], "/p/prof.r0.bin")
        self.assertEqual(cfg["args"], ["--x"])                       # the original is untouched
        self.assertEqual(replica_cfg({"gpu": [0, 1], "args": []}, 0, [3])["gpu"], 3)

    def test_cpu_sets_off(self):
        self.assertIsNone(cpu_sets(2, enabled=False))
        self.assertIsNone(cpu_sets(1))


class Routing(unittest.TestCase):
    def test_matched_prefix_per_replica(self):
        r = Router(3)
        a = list(range(BLOCK * 4))
        r.note(0, a)
        r.note(1, a[:BLOCK * 2])
        self.assertEqual(r.matched(a + [9] * 70), [BLOCK * 4, BLOCK * 2, 0])
        self.assertEqual(r.matched([7] * 200), [0, 0, 0])
        r.forget(0)
        self.assertEqual(r.matched(a), [0, BLOCK * 2, 0])

    def test_the_index_is_bounded(self):
        r = Router(2, cap=10)
        for i in range(50):
            r.note(i % 2, [i] * (BLOCK * 2))
        self.assertLessEqual(len(r.blocks), 10)


class FakeEngine:
    def __init__(self, n=4):
        self.batch, self.up = n, True
        self.max_context = 4096
        self.info = {}
        self.last = {}

    def alive(self):
        return self.up

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        yield 7


class RouteChoice(unittest.TestCase):
    def test_least_loaded_then_affinity(self):
        e = ReplicaEngine([FakeEngine(), FakeEngine()], load_tokens=3000)
        picks = [e.route([i] * 100) for i in range(4)]             # nothing cached: spread
        self.assertEqual(sorted(picks), [0, 0, 1, 1])
        ids = list(range(BLOCK * 8))
        e.inflight = [0, 0]
        k = e.route(ids)
        e.router.note(k, ids)
        e.inflight = [0, 0]
        self.assertEqual(e.route(ids + [5] * 10), k)                # the conversation goes back
        e.inflight = [0, 0]
        e.inflight[k] = 1                                           # 512 tokens held < 3000 per running request
        self.assertNotEqual(e.route(ids + [5] * 10), k)

    def test_a_long_prefix_outweighs_load(self):
        e = ReplicaEngine([FakeEngine(), FakeEngine()], load_tokens=3000)
        ids = list(range(BLOCK * 200))                              # 12,800 tokens held on replica 0
        e.router.note(0, ids)
        e.inflight = [2, 0]
        self.assertEqual(e.route(ids + [1]), 0)
        e.inflight = [5, 0]
        self.assertEqual(e.route(ids + [1]), 1)

    def test_a_dead_replica_is_skipped(self):
        a, b = FakeEngine(), FakeEngine()
        e = ReplicaEngine([a, b])
        e.heal = lambda: None
        ids = list(range(BLOCK * 3))
        e.router.note(0, ids)
        a.up = False
        self.assertEqual(e.route(ids), 1)
        b.up = False
        self.assertEqual(e.route(ids), -1)

    def test_nonfinite_forgets_the_replica(self):
        """#879: after DONE ... nonfinite the engine holds no conversation: the router forgets that replica."""
        from serve.server import EngineNonFinite

        class NonFinite(FakeEngine):
            def generate(self, ids, max_new, sampling, cancel):
                yield 7
                raise EngineNonFinite("the engine's logits became non-finite (#879)")

        e = ReplicaEngine([NonFinite(), NonFinite()])
        other, ids = [9] * (BLOCK * 4), list(range(BLOCK * 3))
        e.router.note(0, other)
        e.router.note(1, other)
        k = 0
        e.inflight[k] += 1                                          # as route() counts it
        with mock.patch.object(e, "route", return_value=k):
            with self.assertRaises(EngineNonFinite):
                list(e.generate(ids, 10, {}, threading.Event()))
        self.assertEqual(e.router.matched(ids)[k], 0)
        self.assertEqual(e.router.matched(other)[k], 0)             # its older conversations too
        self.assertEqual(e.router.matched(other)[1 - k], len(other))
        self.assertEqual(e.inflight[k], 0)

    def test_batch_is_the_sum(self):
        self.assertEqual(ReplicaEngine([FakeEngine(4), FakeEngine(4)]).batch, 8)
        self.assertEqual(ReplicaEngine([FakeEngine(0), FakeEngine(0)]).batch, 2)

    def test_heterogeneous_slots_are_never_overfilled(self):
        e = ReplicaEngine([FakeEngine(16), FakeEngine(32)])
        e.prefill_ewma = [20000.0, 4000.0]
        gate = threading.Barrier(48)
        picks = []
        def choose():
            gate.wait()
            picks.append(e.route([17] * 300))
        threads = [threading.Thread(target=choose) for _ in range(48)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
            self.assertFalse(t.is_alive())
        self.assertEqual((picks.count(0), picks.count(1)), (16, 32))
        self.assertEqual(e.inflight, [16, 32])
        # The fast replica immediately gets the next request as soon as a slot is free.
        e.inflight[0] -= 1
        self.assertEqual(e.route([17] * 300), 0)
        self.assertEqual(e.inflight, [16, 32])

    def test_equal_capacities_preserve_affinity_until_speed_skew_is_known(self):
        e = ReplicaEngine([FakeEngine(4), FakeEngine(4)], load_tokens=1)
        ids = list(range(BLOCK * 20))
        e.router.note(0, ids)
        e.inflight = [4, 0]
        self.assertEqual(e.route(ids), 0)
        e.inflight = [4, 0]
        e.decode_ewma = [100, 20]
        self.assertEqual(e.route(ids), 1)
        # Once every replica is saturated, retain the cost ordering rather than refusing work.
        e.inflight = [4, 4]
        self.assertEqual(e.route(ids), 0)

    def test_idle_falls_back_to_decode_speed_until_prefill_is_known(self):
        e = ReplicaEngine([FakeEngine(16), FakeEngine(32)])
        for k, rate in enumerate((70, 21)):
            e._observe_speed(k, {"prompt_read": 63, "prompt_ms": 10, "generated": 512,
                                 "decode_tok_s": rate, "finish": "length"}, 63, None)
        self.assertEqual(e.prefill_ewma, [None, None])
        self.assertEqual(e.decode_ewma, [70, 21])
        e.routed = [1000, 1]
        self.assertEqual(e.route([7] * 13700), 0)
        e.inflight = [0, 0]
        e.prefill_ewma = [10000, None]
        self.assertEqual(e.route([7] * 13700), 0)
        # A cached prefix still wins over decode-speed tie-breaking.
        ids = list(range(BLOCK * 100))
        e.router.note(1, ids)
        e.inflight = [0, 0]
        self.assertEqual(e.route(ids), 1)
        # A partial decode sample must not bias the routing.
        e.inflight = [0, 0]
        e.prefill_ewma = [None, None]
        e.decode_ewma = [70, None]
        self.assertEqual(e.route([9] * 300), 1)


    def test_speeds_override_historical_request_counts_and_long_prefill_cost(self):
        e = ReplicaEngine([FakeEngine(16), FakeEngine(32)])
        e._observe_speed(0, {"prompt_read": 13700, "prompt_ms": 685, "generated": 50, "decode_ms": 100}, 13700, None)
        e._observe_speed(1, {"prompt_read": 13700, "prompt_ms": 3425, "generated": 20, "decode_ms": 100}, 13700, None)
        self.assertEqual(e.prefill_ewma, [20000, 4000])
        self.assertEqual(e.decode_ewma, [500, 200])
        e.routed = [1000, 10]
        self.assertEqual(e.route([0] * 13700), 0)
        e.inflight = [0, 0]
        # Zero unmatched tokens: speed breaks a cost tie before historical request counts.
        self.assertEqual(e.route([]), 0)
        e.inflight = [0, 0]
        picks = [e.route([i] * 13700) for i in range(4)]
        self.assertEqual(picks, [0, 0, 0, 0])
        # A long cached prefix still wins when it removes the slower replica's prefill.
        ids = list(range(BLOCK * 200))
        e.router.note(1, ids)
        e.inflight = [0, 0]
        self.assertEqual(e.route(ids), 1)

    def test_equal_and_partial_speeds_preserve_original_order(self):
        for speeds in ([None, None], [2000, None], [2000, 2000], [2000, 2050]):
            e = ReplicaEngine([FakeEngine(), FakeEngine()])
            e.prefill_ewma = speeds
            e.routed = [5, 0]
            self.assertEqual(e.route([1] * 300), 1)

    def test_speed_observation_ignores_invalid_short_and_cancelled(self):
        e = ReplicaEngine([FakeEngine(), FakeEngine()])
        for figures in ({"prompt_read": 255, "prompt_ms": 1},
                        {"prompt_read": 512, "prompt_ms": float("nan")},
                        {"prompt_read": 513, "prompt_ms": 1},
                        {"reused": float("nan"), "prompt_ms": 1},
                        {"reused": -1, "prompt_ms": 1},
                        {"prompt_read": 512, "prompt_ms": 20, "finish": "cancel"}):
            e._observe_speed(0, figures, 512, None)
        self.assertIsNone(e.prefill_ewma[0])
        e._observe_speed(0, {"prompt_read": 512, "prompt_ms": 100}, 512, None)
        e._observe_speed(0, {"prompt_read": 512, "prompt_ms": 50}, 512, None)
        self.assertAlmostEqual(e.prefill_ewma[0], 6144)
        e._observe_speed(1, {"prompt_read": 512}, 512, 0.25)
        self.assertEqual(e.prefill_ewma[1], 2048)

    def test_generate_uses_its_own_done_figures_and_does_not_learn_from_close(self):
        class Timed(FakeEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                yield 7
                self.last = {"prompt_read": len(ids), "prompt_ms": 100, "generated": 1, "decode_ms": 10, "finish": "stop"}
        a, b = Timed(), Timed()
        e = ReplicaEngine([a, b])
        with mock.patch.object(e, "route", return_value=0):
            e.inflight[0] += 1
            self.assertEqual(list(e.generate([1] * 512, 1, {}, None)), [7])
        self.assertEqual(e.prefill_ewma[0], 5120)
        self.assertEqual(e.decode_ewma[0], 100)
        with mock.patch.object(e, "route", return_value=1):
            e.inflight[1] += 1
            gen = e.generate([2] * 512, 1, {}, None)
            self.assertEqual(next(gen), 7)
            gen.close()
        self.assertIsNone(e.prefill_ewma[1])
        self.assertEqual(e.inflight, [0, 0])


    def test_drained_frontend_stop_learns_but_client_cancel_does_not(self):
        class Drained(FakeEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                try:
                    yield 7
                finally:
                    self.last = {"prompt_read": len(ids), "prompt_ms": 100, "finish": "cancel"}
        e = ReplicaEngine([Drained(), Drained()])
        for k in (0, 1):
            cancel = threading.Event()
            with mock.patch.object(e, "route", return_value=k):
                e.inflight[k] += 1
                gen = e.generate([1] * 512, 1, {}, cancel)
                self.assertEqual(next(gen), 7)
                if k == 1:
                    cancel.set()
                gen.close()
        self.assertEqual(e.prefill_ewma, [5120, None])
        self.assertEqual(e.inflight, [0, 0])


    def test_selected_replica_is_reported_for_solo_requests_too(self):
        engine = ReplicaEngine([FakeEngine(), FakeEngine()])
        engine.inflight[0] = 1
        cancel = threading.Event()
        selected = []
        cancel._strata_replica_selected = selected.append
        self.assertEqual(list(engine.generate([1, 2], 1, {}, cancel)), [7])
        self.assertEqual(selected, [1])


class ReusedRouting(unittest.TestCase):
    """live.reused is read from the replica that serves the request, never from a finished request's stale value."""

    def test_the_request_replica_is_read(self):
        a, b = FakeEngine(), FakeEngine()
        a.reused, b.reused = 0, 1234
        e = ReplicaEngine([a, b])
        e.tl.cur = b
        self.assertEqual(e.reused, 1234)
        e.tl.cur = a
        self.assertEqual(e.reused, 0)                               # its own request holds no prefix: 0, not b's

    def test_the_status_thread_reads_the_replica_with_a_request_in_flight(self):
        a, b = FakeEngine(), FakeEngine()
        a.reused, b.reused = 1234, 500                              # a: finished earlier (stale); b: reading now
        e = ReplicaEngine([a, b])
        e.inflight = [0, 1]
        self.assertEqual(e.reused, 500)
        b.reused = 0                                                # b's request resumes nothing
        self.assertEqual(e.reused, 0)
        e.inflight = [0, 0]
        self.assertEqual(e.reused, 0)

    def test_progress_is_read_from_the_replica_in_flight(self):
        a, b = FakeEngine(), FakeEngine()
        a.progress = (12000, 12000)                                 # a: finished earlier (stale)
        b.progress = None                                           # b: reading now, no chunk yet
        e = ReplicaEngine([a, b])
        e.inflight = [0, 1]
        self.assertIsNone(e.progress)                               # strict 0 before the first confirmed chunk
        b.progress = (10, 100)
        self.assertEqual(e.progress, (10, 100))
        e.inflight = [0, 0]
        self.assertIsNone(e.progress)

    def test_prefill_rate_is_read_from_the_replica_in_flight(self):
        a, b = FakeEngine(), FakeEngine()
        a.prefill_tok_s_mean = 4000.0                               # a: finished earlier (stale)
        b.prefill_tok_s_mean = None
        e = ReplicaEngine([a, b])
        e.inflight = [0, 1]
        self.assertIsNone(e.prefill_tok_s_mean)
        b.prefill_tok_s_mean = 123.4
        self.assertEqual(e.prefill_tok_s_mean, 123.4)
        e.inflight = [0, 0]
        self.assertIsNone(e.prefill_tok_s_mean)


class LiveRatePerReplica(unittest.TestCase):
    """/metrics live: the summed writing rate while the newest request still reads, each replica's own state and rate,
    and one engine's output as it was.  Requests are put in live_reqs by hand, as Service.run registers them."""

    def service(self, engine=None):
        engine = engine or ReplicaEngine([FakeEngine(1), FakeEngine(1)])
        return Service(engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))

    @staticmethod
    def add(svc, replica=None, tok_s=None, generated=0, max_tokens=512):
        """A running request: reading (tok_s None) or writing at tok_s over the last second."""
        now = time.time()
        st = {"busy": True, "phase": "reading the prompt", "prompt_tokens": 100, "generated": generated,
              "started": now - 5, "first_token": None, "max_tokens": max_tokens}
        if replica is not None:
            st["replica"] = replica
        rate = collections.deque(maxlen=32)
        if tok_s is not None:
            st.update(first_token=now - 3, phase="generating")
            rate.extend([(now - 1.0, generated - tok_s), (now, generated)])
        svc.live_reqs[id(st)] = (st, rate)
        svc.status.update(st)
        return st

    def test_idle(self):
        live = self.service().metrics()["live"]
        self.assertIsNone(live["tok_s"])
        self.assertEqual([(r["replica"], r["state"], r["tok_s"], r["generated"], r["max_tokens"]) for r in live["replicas"]],
                         [(0, "idle", None, None, None), (1, "idle", None, None, None)])
        self.assertEqual(live["replicas"][0]["running"], 0)          # the old fields stay

    def test_the_rate_stays_while_the_newest_request_reads(self):
        svc = self.service()
        self.add(svc, replica=0, tok_s=40.0, generated=200, max_tokens=1000)
        self.add(svc, replica=1, generated=0, max_tokens=800)        # newest: still reading its prompt
        live = svc.metrics()["live"]
        self.assertEqual(live["state"], "reading")                   # state follows the newest request, as before
        self.assertAlmostEqual(live["tok_s"], 40.0, delta=0.5)
        self.assertEqual(live["tok_s_window_s"], 2.0)
        r0, r1 = live["replicas"]
        self.assertEqual((r0["state"], r0["generated"], r0["max_tokens"]), ("generating", 200, 1000))
        self.assertAlmostEqual(r0["tok_s"], 40.0, delta=0.5)
        self.assertEqual((r1["state"], r1["tok_s"], r1["generated"], r1["max_tokens"]), ("reading", None, 0, 800))

    def test_two_writing_replicas_sum_and_each_has_its_own(self):
        svc = self.service()
        self.add(svc, replica=0, tok_s=250.0, generated=3000)
        self.add(svc, replica=1, tok_s=200.0, generated=900)
        live = svc.metrics()["live"]
        self.assertAlmostEqual(live["tok_s"], 450.0, delta=1.0)
        self.assertAlmostEqual(live["replicas"][0]["tok_s"], 250.0, delta=0.5)
        self.assertAlmostEqual(live["replicas"][1]["tok_s"], 200.0, delta=0.5)
        self.assertEqual([r["generated"] for r in live["replicas"]], [3000, 900])

    def test_a_replica_with_two_requests_sums_them_and_shows_its_newest_writer(self):
        svc = self.service(ReplicaEngine([FakeEngine(4), FakeEngine(4)]))
        self.add(svc, replica=1, tok_s=100.0, generated=500, max_tokens=1000)
        self.add(svc, replica=1, tok_s=50.0, generated=60, max_tokens=2000)
        self.add(svc, replica=1, generated=0, max_tokens=3000)       # reading: not the one shown while one writes
        r0, r1 = svc.metrics()["live"]["replicas"]
        self.assertEqual(r0["state"], "idle")
        self.assertEqual((r1["state"], r1["generated"], r1["max_tokens"]), ("generating", 60, 2000))
        self.assertAlmostEqual(r1["tok_s"], 150.0, delta=1.0)

    def test_a_request_not_yet_routed_is_on_no_replica(self):
        svc = self.service()
        self.add(svc)                                                # registered, the router has not chosen yet
        live = svc.metrics()["live"]
        self.assertEqual(live["state"], "reading")
        self.assertEqual([r["state"] for r in live["replicas"]], ["idle", "idle"])

    def test_one_engine_is_unchanged(self):
        """Without replicas: no live.replicas, and tok_s only while the newest request writes (today's rule)."""
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Hello.", max_context=4096)
        engine.batch = 2
        svc = self.service(engine)
        self.add(svc, tok_s=40.0, generated=200)
        self.add(svc)                                                # newest reads
        live = svc.metrics()["live"]
        self.assertNotIn("replicas", live)
        self.assertEqual(live["state"], "reading")
        self.assertIsNone(live["tok_s"])
        self.assertIsNone(live["tok_s_window_s"])


class ReplicaService(unittest.TestCase):
    def start(self, slots=4, n=2):
        import serve.server as server
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_strata.py"
        script.write_text(FAKE_BATCH, encoding="utf-8")
        real = server.subprocess.Popen
        self.logs = [Path(self.tmp.name) / f"r{i}.log" for i in range(n)]
        engines = []
        for i in range(n):
            extra = (["--batch", str(slots)] if slots else []) + ["--log", str(self.logs[i])]
            with mock.patch.object(server.subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engines.append(StrataEngine("strata", extra))
        self.engine = ReplicaEngine(engines)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
        if getattr(self, "engine", None):
            self.engine.unload()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def post(self, messages, max_tokens=64):
        body = {"messages": messages, "max_tokens": max_tokens, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())["choices"][0]["message"]["content"]

    def chat(self, text, max_tokens=64):
        return self.post([{"role": "user", "content": text}], max_tokens)

    def test_large_prompt_records_a_real_request_prefill_rate(self):
        self.start()
        self.chat("hello " * 100, max_tokens=16)
        self.assertEqual(sum(v is not None for v in self.engine.prefill_ewma), 1)
        self.assertTrue(any(v is not None and v > 0 for v in self.engine.prefill_ewma))


    def served(self):
        return [sum(1 for l in p.read_text().splitlines() if l.split()[0] in ("GEN", "BGEN")) if p.exists() else 0
                for p in self.logs]

    def burst(self, prompts):
        out = [None] * len(prompts)

        def one(i):
            out[i] = self.chat(prompts[i])
        ts = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return out

    def test_requests_spread_over_both_and_answers_are_the_solo_answer(self):
        self.start()
        solo = self.chat("hello there")
        before = self.served()
        out = self.burst([f"request number {i} " + "x" * 300 for i in range(6)])
        got = [b - a for a, b in zip(before, self.served())]
        self.assertTrue(all(g >= 2 for g in got), got)
        self.assertEqual(set(out), {solo})

    def test_metrics_and_status_see_all_slots(self):
        self.start()
        self.assertEqual(self.svc.v1_status()["concurrency"]["serving"], 8)
        m = self.svc.metrics()
        self.assertEqual(len(m["live"]["slots"]), 8)
        self.assertEqual([r["replica"] for r in m["live"]["replicas"]], [0, 1])
        self.assertEqual(m["engine"]["replicas"], 2)

    def test_terminal_telemetry_correlates_second_replica_without_global_sample_claim(self):
        self.start()
        self.svc.replica_gpu_groups = [[0, 1], [2, 3]]
        second = self.engine.engines[1]
        request_id = "abcdef012345"
        second.slot_live[1] = {"request_id": request_id, "state": "reading", "prompt_tokens": 100,
                               "prompt_read": 12, "generated": 0, "started": time.time(), "first_token": None}
        first = self.engine.engines[0]
        first.terminal_batch_sample = {"windows": 2, "processed_rows": 8, "active_rows": 4,
                                       "elapsed_ms": 1000, "observed_monotonic": time.monotonic()}
        second.terminal_batch_sample = {"windows": 2, "processed_rows": 6, "active_rows": 4,
                                        "elapsed_ms": 1000, "observed_monotonic": time.monotonic()}
        first.terminal_stage_sample = {"elapsed_us": 1_000_000, "in_flight_us": [800_000, 600_000],
                                       "observed_monotonic": time.monotonic()}
        second.terminal_stage_sample = {"elapsed_us": 1_000_000, "in_flight_us": [700_000, 500_000],
                                        "observed_monotonic": time.monotonic()}
        self.svc.backend = "cuda"
        for child, cards in ((first, [0, 1]), (second, [2, 3])):
            child.spawn = (*child.spawn[:4], {"CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                                              "CUDA_VISIBLE_DEVICES": ",".join(map(str, cards))},
                           *child.spawn[5:])
            child.terminal_stages = [
                {"stage": 0, "layer_start": 0, "layer_end": 19, "engine_ordinal": 0},
                {"stage": 1, "layer_start": 20, "layer_end": 39, "engine_ordinal": 1}]
        with self.svc.status_lock:
            self.svc.terminal_requests[request_id] = {"id": request_id, "state": "waiting",
                                                       "queued_at": time.time(), "admitted_at": time.time(),
                                                       "prompt_tokens": 100}
        with urllib.request.urlopen(self.base + "/v1/telemetry", timeout=10) as response:
            snapshot = json.load(response)
        slot = snapshot["work"]["slots"][5]
        self.assertEqual((slot["slot"], slot["replica"], slot["group"], slot["request_id"]),
                         (5, 1, 1, request_id))
        request = snapshot["work"]["requests"][0]
        self.assertEqual((request["slot"], request["replica"], request["group"], request["state"]),
                         (5, 1, 1, "reading"))
        self.assertEqual(snapshot["work"]["groups"], 2)
        self.assertIsNone(snapshot["work"]["effective_rows_window"])
        self.assertEqual([(row["replica"], row["batch_sample_rows"], row["batch_sample_active_rows"])
                          for row in snapshot["work"]["replica_batches"]], [(0, 8, 4), (1, 6, 4)])
        self.assertEqual([(row["replica"], row["stage_in_flight_us"])
                          for row in snapshot["work"]["replica_stage_samples"]],
                         [(0, [800_000, 600_000]), (1, [700_000, 500_000])])
        self.assertNotIn("stage_in_flight_us", snapshot["work"])
        self.assertEqual(snapshot["topology"]["stages"], [])
        self.assertEqual(snapshot["topology"]["replica_stages"][1]["stages"][1]["device_index"], 3)
        self.assertEqual(snapshot["topology"]["replica_devices"],
                         [{"replica": 0, "devices": [0, 1]}, {"replica": 1, "devices": [2, 3]}])
        second.spawn = (*second.spawn[:4], {"CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                                            "CUDA_VISIBLE_DEVICES": "9,3"}, *second.spawn[5:])
        with urllib.request.urlopen(self.base + "/v1/telemetry", timeout=10) as response:
            mismatch = json.load(response)
        self.assertIsNone(mismatch["topology"]["replica_stages"][1]["stages"][0]["device_index"])
        self.assertEqual(mismatch["topology"]["replica_stages"][1]["stages"][1]["device_index"], 3)

    def test_each_history_record_names_its_replica(self):
        self.start()
        for i in range(3):
            before = self.served()
            self.chat(f"history {i} " + "y" * 200)
            got = [b - a for a, b in zip(before, self.served())]
            self.assertEqual(self.svc.metrics()["requests"][0]["replica"], got.index(1), got)
        self.assertTrue(all("replica" in r for r in self.svc.metrics()["requests"]))

    def test_engines_without_slots_run_one_each_at_once(self):
        self.start(slots=0)
        out = self.burst(["a" * 40, "b" * 40])
        self.assertEqual(self.served(), [1, 1])
        self.assertEqual(len(set(out)), 1)

    def test_a_conversation_goes_back_to_its_replica(self):
        self.start()
        first = "begin " + "lorem ipsum " * 40
        reply = self.chat(first)
        k = self.served().index(1)
        self.post([{"role": "user", "content": first}, {"role": "assistant", "content": reply},
                   {"role": "user", "content": "and then?"}], 16)
        self.assertEqual(self.served()[k], 2)

    def test_a_replica_that_died_is_skipped(self):
        self.start()
        self.engine.heal = lambda: None
        self.engine.engines[0].proc.kill()
        self.engine.engines[0].proc.wait()
        self.assertTrue(self.engine.alive())
        for i in range(3):
            self.assertIn("ok, done.", self.chat(f"after the loss {i}"))
        self.assertEqual(self.served()[1], 3)


class SharedArena(unittest.TestCase):
    """The opt-in shared expert arena of the replicas (shared_arena_plan): when it is used, when it is not, what a stale
    file means."""
    CFG = {"replica_shared_arena": True, "args": ["--pack", "/p"], "gpu": [0, 1]}

    def plan(self, cfg=None, n=2, tmp=None, **kw):
        return shared_arena_plan(cfg or self.CFG, n, shm=tmp, platform=kw.pop("platform", "linux"),
                                 environ=kw.pop("environ", {}), free_bytes=kw.pop("free_bytes", 100 << 30),
                                 use_memfd=kw.pop("use_memfd", False), **kw)

    def test_off_by_default_and_for_one_engine(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.plan({"args": []}, tmp=d), (None, ""))
            self.assertEqual(self.plan(n=1, tmp=d), (None, ""))
            self.assertEqual(self.plan({"args": []}, tmp=d, environ={"STRATA_REPLICA_SHARED_ARENA": "0"}), (None, ""))

    def test_on_by_config_or_environment(self):
        with tempfile.TemporaryDirectory() as d:
            path, note = self.plan(tmp=d)
            self.assertTrue(path and path.startswith(d) and path.endswith(".bin"), path)
            self.assertIn("once", note)
            path2, _ = self.plan({"args": []}, tmp=d, environ={"STRATA_REPLICA_SHARED_ARENA": "1"})
            self.assertTrue(path2)
            self.assertEqual(path, path2)      # (one server: one file)

    def test_windows_gets_a_named_section(self):
        with tempfile.TemporaryDirectory() as d:
            path, note = self.plan(tmp=d, platform="win32")
            self.assertTrue(path and path.startswith("win:Local") and "strata-replicas-" in path, path)
            self.assertIn("Windows section", note)
            remove_arena(path)                 # (nothing to remove: harmless)

    def test_only_where_there_is_an_arena_to_share(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(self.plan(tmp=d, platform="darwin")[0])
            for flag in ("--mmap-experts", "--resident-experts", "--resident-budget-gib", "--shared-expert-arena"):
                self.assertIsNone(self.plan({**self.CFG, "args": ["--pack", "/p", flag]}, tmp=d)[0], flag)
            self.assertIsNone(self.plan({**self.CFG, "replicas": [{"gpus": [0], "args": ["--mmap-experts"]}, {"gpus": [1]}]}, tmp=d)[0])

    def test_no_room_or_no_shm_says_so_and_falls_back(self):
        with tempfile.TemporaryDirectory() as d:
            path, note = self.plan(tmp=d, free_bytes=2 << 30)
            self.assertIsNone(path)
            self.assertIn("2.0 GiB free", note)
            path, note = self.plan(tmp=d + "/nope")
            self.assertIsNone(path)
            self.assertIn("not usable", note)

    def test_a_stale_file_goes_a_live_one_stays(self):
        with tempfile.TemporaryDirectory() as d:
            uid = __import__("os").getuid() if hasattr(__import__("os"), "getuid") else 0
            dead = Path(d) / f"strata-replicas-{uid}-2999999.bin"
            live = Path(d) / f"strata-replicas-{uid}-{__import__('os').getpid()}.bin"
            other = Path(d) / f"strata-replicas-{uid + 1}-2999999.bin"
            junk = Path(d) / "strata-replicas-x.bin"
            for f in (dead, live, other, junk):
                f.write_bytes(b"x")
            with mock.patch("serve.replicas._pid_alive", side_effect=lambda pid: pid != 2999999):
                gone = sweep_stale_arenas(d, uid)
            self.assertEqual(gone, [dead.name])
            self.assertFalse(dead.exists())
            self.assertTrue(live.exists() and other.exists() and junk.exists())

    @unittest.skipUnless(hasattr(__import__("os"), "memfd_create") and sys.platform.startswith("linux"), "Linux memfd")
    def test_a_memfd_is_not_limited_by_dev_shm_and_is_closed_at_the_end(self):
        import os
        path, note = shared_arena_plan(self.CFG, 2, platform="linux", environ={}, free_bytes=100 << 30, use_memfd=True)
        self.assertTrue(path and path.startswith(f"/proc/{os.getpid()}/fd/"), path)
        fd = int(path.rsplit("/", 1)[1])
        os.ftruncate(fd, 1 << 20)
        self.assertEqual(os.fstat(fd).st_size, 1 << 20)
        with open(path, "r+b") as other:          # (how an engine opens it)
            other.seek(100)
            other.write(b"x")
        remove_arena(path)
        with self.assertRaises(OSError):
            os.fstat(fd)
        remove_arena(path)                         # (twice: harmless)

    @unittest.skipUnless(hasattr(__import__("os"), "memfd_create") and sys.platform.startswith("linux"), "Linux memfd")
    def test_a_memfd_arena_warns_when_the_engines_will_not_all_fit(self):
        cfg = {**self.CFG, "model_name": "qwen3.8-flash-next-iq3_s"}
        path, note = shared_arena_plan(cfg, 2, platform="linux", environ={}, free_bytes=57 << 30, use_memfd=True)
        try:
            self.assertTrue(path)
            self.assertIn("WARNING", note)
            self.assertIn("may not fit", note)
        finally:
            remove_arena(path)
        path, note = shared_arena_plan(cfg, 2, platform="linux", environ={}, free_bytes=120 << 30, use_memfd=True)
        try:
            self.assertNotIn("WARNING", note)
        finally:
            remove_arena(path)

    def test_a_memfd_needs_free_ram(self):
        path, note = shared_arena_plan(self.CFG, 2, platform="linux", environ={}, free_bytes=2 << 30, use_memfd=True)
        self.assertIsNone(path)
        self.assertIn("2.0 GiB of RAM", note)

    def test_removing_twice_or_nothing_is_harmless(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.bin"
            f.write_bytes(b"x")
            remove_arena(str(f))
            remove_arena(str(f))
            remove_arena(None)
            self.assertFalse(f.exists())

    def test_the_replica_engine_unlinks_the_file_at_close(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.bin"
            f.write_bytes(b"x")

            class E:
                def close(self):
                    pass
            r = ReplicaEngine([E(), E()])
            r.__dict__["arena_file"] = str(f)
            r.close()
            self.assertFalse(f.exists())


class HoldOwnerBinding(unittest.TestCase):
    """P0 v3: one-shot hold leases bind to (child_engine, expected_gen, token) across ReplicaEngine."""

    def _make_replica_stub(self, idx: int, batch: int = 2, reply_fn=None):
        class StubReplica:
            can_hold = True
            can_hold_batch = True
            can_hold_token = True
            max_context = 4096

            def __init__(self):
                self.idx = idx
                self.batch = batch
                self.up = True
                self.gen = 1
                self.info = {"batch": str(batch), "hold": "1", "hold_batch": "1", "hold_token": "1"}
                self.last = None
                self.calls = []
                self.unheld = []
                self.restart_count = 0

            def alive(self):
                return self.up

            def restart(self):
                self.restart_count += 1
                self.gen += 1
                self.up = True

            def close(self):
                self.up = False

            def unhold(self, token, born=None):
                self.unheld.append((token, born, self.gen))

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                from serve.server_parts.base import HOLD_BIND_KEY, HOLD_TOKEN_KEY
                snap = dict(sampling or {})
                self.calls.append((list(ids), snap, self.gen))
                bind = snap.get(HOLD_BIND_KEY)
                tok = snap.get(HOLD_TOKEN_KEY)
                if isinstance(tok, int) and tok > 0 and isinstance(bind, list):
                    bind.append((self, self.gen))
                if reply_fn is not None:
                    toks, fin = reply_fn(self, ids, snap)
                else:
                    toks, fin = ([10, 11, 12, 13], "hold" if tok else "stop")
                for t in toks:
                    yield t
                self.last = {"generated": len(toks), "prompt": len(ids), "finish": fin,
                             "prompt_ms": 1.0, "decode_ms": 1.0, "reused": 0}
        return StubReplica()

    def test_alloc_hold_token_is_explicit_and_never_collides(self):
        e0, e1 = self._make_replica_stub(0), self._make_replica_stub(1)
        r = ReplicaEngine([e0, e1])
        self.assertTrue(r.can_hold_token)
        # Explicit method on ReplicaEngine, never falling through __getattr__ to engines[0]
        self.assertIn("alloc_hold_token", ReplicaEngine.__dict__)
        toks = [r.alloc_hold_token() for _ in range(32)]
        self.assertEqual(len(set(toks)), 32)
        self.assertTrue(all(isinstance(t, int) and t > 0 for t in toks))

    def test_pass2_pinned_to_owning_replica_despite_inflight_load_flip(self):
        from serve.server_parts.base import HOLD_GEN_KEY, HOLD_KEY, HOLD_TOKEN_KEY, HOLD_USE_KEY
        e0, e1 = self._make_replica_stub(0), self._make_replica_stub(1)
        r = ReplicaEngine([e0, e1])
        prompt = [42] * (BLOCK * 2)
        # Pass 1 lands on replica 0 and mints tok.
        tok = r.alloc_hold_token()
        list(r.generate(prompt, 32, {HOLD_KEY: (4, 999), HOLD_TOKEN_KEY: tok}, threading.Event()))
        self.assertEqual(len(e0.calls), 1)
        self.assertEqual(len(e1.calls), 0)
        self.assertEqual(e0.calls[0][1].get(HOLD_TOKEN_KEY), tok)

        # Flip load so normal route() would route to replica 1.
        r.inflight = [3, 0]
        self.assertEqual(r.route(prompt + [10, 11, 12, 13]), 1)

        # Pass 2 with hold_use MUST stay pinned on replica 0, never sending hold_use to replica 1.
        list(r.generate(prompt + [10, 11, 12, 13], 32,
                        {HOLD_USE_KEY: tok, HOLD_GEN_KEY: e0.gen}, threading.Event()))
        self.assertEqual(len(e0.calls), 2)
        self.assertEqual(len(e1.calls), 0)
        self.assertEqual(e0.calls[1][1].get(HOLD_USE_KEY), tok)

        # Replay of the consumed token must NOT send hold_use to any replica (cold fallback).
        list(r.generate(prompt + [10, 11, 12, 13], 32,
                        {HOLD_USE_KEY: tok, HOLD_GEN_KEY: e0.gen}, threading.Event()))
        self.assertEqual(len(e1.calls), 1)
        self.assertNotIn(HOLD_USE_KEY, e1.calls[0][1])

    def test_two_parallel_identical_prefixes_simultaneous_holds(self):
        from serve.server_parts.base import HOLD_BIND_KEY, HOLD_ENGINE_KEY, HOLD_GEN_KEY, HOLD_KEY, HOLD_TOKEN_KEY, HOLD_USE_KEY
        barrier = threading.Barrier(2, timeout=5.0)

        def reply_fn(eng, ids, snap):
            if snap.get(HOLD_TOKEN_KEY):
                barrier.wait()
                return ([20 + eng.idx, 30 + eng.idx], "hold")
            return ([99, 257], "stop")

        e0 = self._make_replica_stub(0, batch=2, reply_fn=reply_fn)
        e1 = self._make_replica_stub(1, batch=2, reply_fn=reply_fn)
        r = ReplicaEngine([e0, e1])
        shared_prompt = [7] * (BLOCK * 3)
        results = {}

        def worker(tag):
            tok = r.alloc_hold_token()
            bind = []
            out1 = list(r.generate(shared_prompt, 32,
                                   {HOLD_KEY: (2, 999), HOLD_TOKEN_KEY: tok, HOLD_BIND_KEY: bind},
                                   threading.Event()))
            results[tag] = (tok, bind[-1], out1)

        t0 = threading.Thread(target=worker, args=("a",))
        t1 = threading.Thread(target=worker, args=("b",))
        t0.start()
        t1.start()
        t0.join(5.0)
        t1.join(5.0)
        tok_a, (eng_a, gen_a), out_a = results["a"]
        tok_b, (eng_b, gen_b), out_b = results["b"]
        self.assertNotEqual(tok_a, tok_b)
        self.assertIsNot(eng_a, eng_b)

        # Flip inflight against eng_a, run Pass 2 for a -> must still go to eng_a with tok_a.
        r.inflight[eng_a.idx] = 4
        r.inflight[eng_b.idx] = 0
        list(r.generate(shared_prompt + out_a, 32,
                        {HOLD_USE_KEY: tok_a, HOLD_GEN_KEY: gen_a, HOLD_ENGINE_KEY: eng_a},
                        threading.Event()))
        # Flip inflight against eng_b, run Pass 2 for b -> must still go to eng_b with tok_b.
        r.inflight[eng_a.idx] = 0
        r.inflight[eng_b.idx] = 4
        list(r.generate(shared_prompt + out_b, 32,
                        {HOLD_USE_KEY: tok_b, HOLD_GEN_KEY: gen_b, HOLD_ENGINE_KEY: eng_b},
                        threading.Event()))
        self.assertEqual(len(eng_a.calls), 2)
        self.assertEqual(len(eng_b.calls), 2)
        self.assertEqual(eng_a.calls[1][1].get(HOLD_USE_KEY), tok_a)
        self.assertEqual(eng_b.calls[1][1].get(HOLD_USE_KEY), tok_b)

    def test_unhold_routes_strictly_to_owning_replica(self):
        from serve.server_parts.base import HOLD_KEY, HOLD_TOKEN_KEY
        e0, e1 = self._make_replica_stub(0), self._make_replica_stub(1)
        r = ReplicaEngine([e0, e1])
        r.inflight = [2, 0]    # force Pass 1 onto replica 1
        tok = r.alloc_hold_token()
        list(r.generate([5] * 64, 32, {HOLD_KEY: (4, 999), HOLD_TOKEN_KEY: tok}, threading.Event()))
        self.assertEqual(len(e1.calls), 1)
        self.assertEqual(len(e0.calls), 0)

        r.unhold(tok, e1.gen)
        self.assertEqual(e0.unheld, [])
        self.assertEqual(e1.unheld, [(tok, 1, 1)])
        # Second unhold is a clean no-op (already popped from _hold_owners)
        r.unhold(tok, e1.gen)
        self.assertEqual(len(e1.unheld), 1)

    def test_dead_or_restarted_owner_falls_back_cold_without_stale_hold_use(self):
        from serve.server_parts.base import HOLD_ENGINE_KEY, HOLD_GEN_KEY, HOLD_KEY, HOLD_TOKEN_KEY, HOLD_USE_KEY
        # Case 1: owner restarts (gen advances 1 -> 2) before Pass 2
        e0, e1 = self._make_replica_stub(0), self._make_replica_stub(1)
        r = ReplicaEngine([e0, e1])
        r.inflight = [2, 0]
        tok1 = r.alloc_hold_token()
        list(r.generate([9] * 64, 32, {HOLD_KEY: (4, 999), HOLD_TOKEN_KEY: tok1}, threading.Event()))
        self.assertEqual(len(e1.calls), 1)
        r.inflight = [0, 0]
        e1.gen = 2    # silent restart changed gen
        list(r.generate([9] * 68, 32,
                        {HOLD_USE_KEY: tok1, HOLD_GEN_KEY: 1, HOLD_ENGINE_KEY: e1},
                        threading.Event()))
        all_pass2 = e0.calls + e1.calls[1:]
        self.assertEqual(len(all_pass2), 1)
        self.assertNotIn(HOLD_USE_KEY, all_pass2[0][1])

        # Case 2: owner dies (alive=False) before Pass 2 -> cold on surviving replica 0, no hold_use
        e0, e1 = self._make_replica_stub(0), self._make_replica_stub(1)
        r = ReplicaEngine([e0, e1])
        r.inflight = [2, 0]
        tok2 = r.alloc_hold_token()
        list(r.generate([11] * 64, 32, {HOLD_KEY: (4, 999), HOLD_TOKEN_KEY: tok2}, threading.Event()))
        r.inflight = [0, 0]
        e1.up = False
        list(r.generate([11] * 68, 32,
                        {HOLD_USE_KEY: tok2, HOLD_GEN_KEY: 1, HOLD_ENGINE_KEY: e1},
                        threading.Event()))
        self.assertEqual(len(e0.calls), 1)
        self.assertNotIn(HOLD_USE_KEY, e0.calls[0][1])

        # Case 3: caller passes mismatched expected gen while old owner is still alive -> revokes old token, cold Pass 2
        e0, e1 = self._make_replica_stub(0), self._make_replica_stub(1)
        r = ReplicaEngine([e0, e1])
        r.inflight = [2, 0]
        tok3 = r.alloc_hold_token()
        list(r.generate([13] * 64, 32, {HOLD_KEY: (4, 999), HOLD_TOKEN_KEY: tok3}, threading.Event()))
        r.inflight = [0, 0]
        list(r.generate([13] * 68, 32,
                        {HOLD_USE_KEY: tok3, HOLD_GEN_KEY: 99, HOLD_ENGINE_KEY: e1},
                        threading.Event()))
        self.assertEqual(e1.unheld, [(tok3, 1, 1)])
        all_p2 = e0.calls + e1.calls[1:]
        self.assertEqual(len(all_p2), 1)
        self.assertNotIn(HOLD_USE_KEY, all_p2[0][1])

    def test_service_two_pass_budget_over_replicas_with_load_flip_and_restart(self):
        from serve.server_parts.base import HOLD_TOKEN_KEY, HOLD_USE_KEY
        from serve.test_thinking_hold import ROOT, ThinkTokenizer
        tok = ThinkTokenizer()
        tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")

        # Subtest A: load flips between Pass 1 and Pass 2 -> Pass 2 stays pinned to Pass 1 owner
        flip_done = {"done": False}
        def reply_flip(eng, ids, snap):
            if snap.get(HOLD_TOKEN_KEY):
                if not flip_done["done"]:
                    flip_done["done"] = True
                    r.inflight[eng.idx] = 5
                    r.inflight[1 - eng.idx] = 0
                return (list(b"aaaa"), "hold")
            return (list(b"answer.") + [257], "stop")

        e0 = self._make_replica_stub(0, batch=2, reply_fn=reply_flip)
        e1 = self._make_replica_stub(1, batch=2, reply_fn=reply_flip)
        r = ReplicaEngine([e0, e1])
        r.inflight = [2, 0]   # force Pass 1 onto replica 1
        svc = Service(r, tok, tpl)
        list(svc._run(list(b"prompt"), True, None, 128,
                      {"temperature": 0.0, "reasoning_budget_tokens": 4}, threading.Event()))
        self.assertEqual(len(e1.calls), 2)
        self.assertEqual(len(e0.calls), 0)
        minted = e1.calls[0][1].get(HOLD_TOKEN_KEY)
        self.assertIsInstance(minted, int)
        self.assertEqual(e1.calls[1][1].get(HOLD_USE_KEY), minted)
        self.assertEqual(e0.unheld, [])
        self.assertEqual(e1.unheld, [])

        # Subtest B: owner restarts right after Pass 1 -> Service falls back to honest cold Pass 2 without hold_use
        def reply_restart(eng, ids, snap):
            if snap.get(HOLD_TOKEN_KEY):
                return (list(b"aaaa"), "hold")
            return (list(b"cold.") + [257], "stop")

        e0b = self._make_replica_stub(0, batch=2, reply_fn=reply_restart)
        e1b = self._make_replica_stub(1, batch=2, reply_fn=reply_restart)
        rb = ReplicaEngine([e0b, e1b])
        rb.inflight = [2, 0]
        svcb = Service(rb, tok, tpl)
        orig_encode = svcb.tok.encode
        bumped = {"done": False}
        def bump_on_wrap(text, *args, **kwargs):
            if not bumped["done"] and len(e1b.calls) >= 1 and "</think>" in text:
                bumped["done"] = True
                e1b.gen += 1
                rb.inflight = [0, 0]
            return orig_encode(text, *args, **kwargs)
        svcb.tok.encode = bump_on_wrap
        list(svcb._run(list(b"prompt"), True, None, 128,
                       {"temperature": 0.0, "reasoning_budget_tokens": 4}, threading.Event()))
        p2_calls = e0b.calls + e1b.calls[1:]
        self.assertEqual(len(p2_calls), 1)
        self.assertNotIn(HOLD_USE_KEY, p2_calls[0][1])
        self.assertEqual(rb._hold_owners, {})
        self.assertEqual(e1b.unheld, [])


if __name__ == "__main__":
    unittest.main()
