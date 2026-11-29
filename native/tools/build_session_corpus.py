#!/usr/bin/env python3
"""Encode an Elixir coding-session corpus (turns of ids) for model_qwen38_corpus.

Seed = ~/elixir_llm_benchmarking_reqs.md (the KV-store-with-TTL spec), then 36
realistic follow-up turns: adversarial reviews, implement requests, benchmark
numbers, bug reports, refactor asks. Output is a pure-int32 file: [len][ids]
blocks — the doc first, then every user turn; the engine generates the
assistant side live (greedy, stops on EOS=248044 or a token budget), so the
assistant half is genuine model output and the user half is session-shaped.
"""
import struct
import sys

from tokenizers import Tokenizer

DOC = open("/home/tisaak/elixir_llm_benchmarking_reqs.md").read()

TURNS = [
    "Walk me through section 4's ETS advice concretely: sketch the GenServer state struct, the init/1, and the handle_call clauses for put/3 and get/2 as you would write them today, with typespecs. Keep commentary short — code first.",
    "Now adversarially review your own sketch. I want the failure modes: what breaks under concurrent puts at the same key, what happens if the eviction timer fires during a heavy handle_call, why is the stats map in the process heap a throughput trap, and what you got wrong about binary key handling. Be blunt and specific, line by line.",
    "Accepted on all four. Revise the implementation with an :ets.whereis owner-checked design, a :write_concurrency table for values, and stats moved to :atomics counters. Show the full module.",
    "Add the TTL engine: default_ttl from child specs, per-put override, and lazy expiry on read plus the periodic sweep. I want to see exactly how you avoid O(n) full scans on a 10M-key table when most puts refresh the same keys.",
    "Benchmark the revised store. Give me a Benchee script that measures put/get/delete at 100k, 1M and 10M keys with a mixed hit/miss workload, plus the run command. Then predict where the current design falls off the O(1) claim.",
    "Here are the actual Benchee numbers on my box (16 cores, OTP 27.2, 1M keys, 32 clients):\nput: 2.1M ops/s\nget hit: 9.6M ops/s\nget miss: 8.9M ops/s\ndelete: 2.4M ops/s\nsweep pass (1M keys): 41ms, during which p99 get jumped from 180us to 4.2ms\nFix the sweep latency problem without dropping the periodic guarantee.",
    "Good — implement the sharded-scheduler version properly with a work/0 time budget, and write the ExUnit suite for it: cover the clock-injection seams from the doc, the override-vs-default TTL precedence, double-put refresh semantics, and a test that a crash of a non-owner reader cannot corrupt the table.",
    "Add StreamData property tests for the expiry invariants: never serve an expired key, never evict a live one, and stats counters converge within epsilon after quiescence. Show the generators and the tricky shrinking cases you expect.",
    "One test is flaking: 'sweeps expired entries' fails ~5% of CI runs with an empty-table assertion after what looks like a successful sweep:\n  1) test sweeps expired entries (KVStoreTest)\n     match (=) left: 0 right: 3\n     code: assert KVStore.stats(store).keys == 0\n     test/kv_store_test.exs:88\nDiagnose it properly — do not tell me to retry. What is the race and what is the honest fix?",
    "The diagnosis tracks. Land the deterministic-clock fix across the suite and add the wall-clock smoke test as a separate :slow tag. Show me both diffs.",
    "Now the supervision question from the doc: restart persistence. Implement the store as a DynamicSupervisor child with a restart strategy that survives a kill -9 of the BEAM via a durable layer you design — file-backed :ets duplicate_bag journal, replay on init. Full implementation.",
    "Adversarially review that journal implementation. I want the corruption scenarios: torn writes mid-append after crash, journal growth vs compaction, replay ordering vs the sweep, and the memory cost of duplicate_bag under 10M keys. Rank them by likelihood.",
    "Fix items 1 and 3 from your ranking (torn tail truncation with a checksum frame, and replay-window ordering), and cap compaction with a snapshot+truncate cycle. Show the revised module and a crash-recovery test that truncates the journal mid-write.",
    "Add memory estimation as the doc's stats section requires — the :erlang.ternary vs :recon_allocated decision, per-key byte accounting including the TTL tuples, and the stats/1 shape the doc prescribes. Then unit-test it with a known payload.",
    "Write the Phoenix LiveView admin dashboard: a live table of keys (paged, filterable), the stats card (hits, misses, memory, eviction count as a sparkline over 5s buckets), and a manual 'sweep now' button wired to the GenServer. Give me the router entry, the LiveView module, and the core components — no CSS framework beyond what Phoenix ships.",
    "The dashboard's key table freezes the socket when the store holds 10M keys. Show the actual fix: why a naive KVStore.keys() ++ paginate blew up, and the streaming approach with a bounded :ets.select continuation. Patch the LiveView.",
    "Telemetry next: instrument put/get/delete/evict with :telemetry spans, wire it to PromEx, and define the four alerting thresholds you would actually defend in an SRE review (latency p99, eviction rate, memory growth slope, hit-ratio cliff). Show the metrics module and the panel definitions.",
    "Load test against the instrumented build:\n32 clients, 1M keys, 80/20 read/write, 60s:\np50 get 41us, p99 380us, p99.9 2.1ms\nevict rate: 4.1k/s sustained\nRSS growth: 610MB then flat\nhit ratio 0.78 vs expected 0.80\nInterpret it. Where is the p99.9 coming from and is it worth chasing?",
    "Chase it. I suspect the sweep still overlaps read bursts and the :atomics counter reads on the hot get path contend the cache line. Give me a flamegraph-guided plan, then implement the top fix.",
    "Document the public API per the doc's testability section: moduledocs with examples, typespecs that dialyzer actually passes, and the @spec + doctest set for the whole surface. Then walk through what Dialyxir would warn about in the durable layer and fix those specs.",
    "Make the store multi-instance exactly like the doc requires: named processes via Registry, a start_link/2 option table, isolation guarantees between instances, and stats aggregation across instances for the dashboard. Include the supervision tree changes.",
    "Add a distributed-mode boundary test: two nodes, store running on both, and prove (with tests) that we never claimed cross-node consistency — the doc's 'not required' must not silently become 'accidentally broken'. Show the test.",
    "Simulate the doc's 'thousands of clients' claim honestly: a process-churn harness, 50k short-lived clients hammering a shared instance, and the admission-control answer when we cannot sustain that. Code the harness, then the verdict.",
    "CI hardening: a GitHub workflow with the Elixir/OTP matrix (1.15-1.18 x OTP 26/27), dialyzer cache, test tagging, and a race-detector job using :dbg on the sweep path. Show the yaml and the mix aliases.",
    "Retrospective. Which of these were scope creep against the original doc and which were required: journal durability, the LiveView admin, the metrics, the multi-node test, the churn harness? Be honest about what I asked for that was NOT in the doc, and what we shipped that the doc DID require but we skipped.",
    "You missed two doc requirements — the O(1) complexity table and the graceful-degradation behavior when the sweep GenServer dies mid-pass. Implement both: the complexity doc-block and a degradation mode that serves reads while eviction is degraded, with telemetry to prove it.",
    "Final adversarial pass on the whole codebase as it stands: name the three worst bugs you believe are still in it, with a repro for each, ranked by blast radius.",
    "Fix bug number two from your list, add the regression test, and bump the version with a CHANGELOG entry following keep-a-changelog.",
    "Package it for hexdocs: mix.exs package config, the license header sweep, the CHANGELOG, and a README whose first screen is the doc's use case, not our feature list. Show README.md in full.",
    "One more realistic failure from staging: after a BEAM hot code upgrade, the old sweep timer kept firing against the new module and double-evicted. Walk through why start_timer state survives the upgrade badly here, and implement the upgrade-safe timer handoff in code_change/3.",
    "Add the reliability fallback the doc asks for: when the store process is down, reads should degrade to a stale-while-revalidate cache layer, not crash callers. Implement that wrapper, with tests that kill the store under load and assert caller-visible behavior.",
    "Review your own stale-while-revalidate wrapper adversarially: thundering herd on refresh, stale clock skew, and the memory duplication between layers. Patch what is real.",
    "We are about to cut v1.0. Write the release checklist a staff engineer would actually sign off: correctness gates, load numbers we must reproduce, dashboards that must exist, the on-call doc for the eviction alerts, and the rollback plan for the durable journal format.",
    "Extract the two ideas from this whole session that should have been in the original requirements doc but were not, and draft the revised doc sections that would have saved us the crash-recovery and sweep-latency work.",
    "Last one: write the postmortem template for this store's most likely production incident — journal disk-full during compaction — with the detection signals, the mitigation ladder, and the permanent fix.",
]

def main() -> None:
    tk = Tokenizer.from_file("/tmp/daisy-tokenizer.json")
    blocks = []
    seed = ("Below are the requirements and guidance for the KV store with TTL. "
            "Read them, then produce the initial project: the mix.exs with the app and supervision tree, "
            "and the KVStore module skeleton with @moduledoc, typespecs and the handle_call shapes only."
            "\n\n" + DOC)
    blocks.append(tk.encode(seed, add_special_tokens=False).ids)
    for t in TURNS:
        blocks.append(tk.encode(t, add_special_tokens=False).ids)
    with open("/tmp/turns-elixir.bin", "wb") as f:
        for b in blocks:
            f.write(struct.pack("<I", len(b)))
            f.write(struct.pack("<%di" % len(b), *b))
    total = sum(len(b) for b in blocks)
    eos = [i for b in blocks for i in b if i == 248044]
    print("blocks=%d user_ids=%d first_ids=%s eos_in_user_turns=%d" % (len(blocks), total, blocks[0][:6], len(eos)))

if __name__ == "__main__":
    sys.exit(main())
