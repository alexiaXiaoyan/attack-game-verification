#!/usr/bin/env python3
"""Exhaustive small-instance checker for the attack-enforced violation game.

The implementation follows the attack-observer/game definitions in the
accompanying manuscript.  It compares:
  (1) the least-attractor algorithm; and
  (2) exhaustive enumeration of all positional attacker policies, checking
      universal reachability directly in each policy-induced graph.

The exhaustive policy check is independent of the attractor construction.
For finite turn-based reachability games, positional strategies suffice; thus
this also checks the winning region for arbitrary history-dependent causal
policies, via positional determinacy.

No third-party packages are required.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Mapping, Sequence, Set, Tuple

StateSet = FrozenSet[int]
NFA = Dict[Tuple[int, str], StateSet]
# Arena state = (phase, number_of_queries_used, current_state_estimate)
ArenaState = Tuple[str, int, str, StateSet]


@dataclass
class Arena:
    states: List[ArenaState]
    succ: Dict[ArenaState, Dict[str, ArenaState]]
    initial: ArenaState
    targets: Set[ArenaState]
    attacker: List[ArenaState]
    query_result: Set[ArenaState]
    plant: Set[ArenaState]


def image(nfa: NFA, estimate: StateSet, event: str) -> StateSet:
    out: Set[int] = set()
    for q in estimate:
        out.update(nfa.get((q, event), frozenset()))
    return frozenset(out)


def build_arena(
    n: int,
    events: Sequence[str],
    nfa: NFA,
    initial_set: StateSet,
    attacked: StateSet,
    budget: int,
    secret: StateSet | None = None,
    objective: str = "anonymity",
) -> Arena:
    """Build the full reachable attack-observer using the manuscript's turns."""
    if not initial_set:
        raise ValueError("The initial-state set must be nonempty.")
    if objective not in {"anonymity", "opacity"}:
        raise ValueError("objective must be 'anonymity' or 'opacity'")
    if objective == "opacity" and secret is None:
        raise ValueError("secret must be supplied for opacity")

    initial: ArenaState = ("A", 0, "", initial_set)
    seen: Set[ArenaState] = {initial}
    queue = deque([initial])
    succ: Dict[ArenaState, Dict[str, ArenaState]] = {}
    targets: Set[ArenaState] = set()
    attacker: List[ArenaState] = []
    query_result: Set[ArenaState] = set()
    plant: Set[ArenaState] = set()

    while queue:
        state = queue.popleft()
        phase, used, tag, estimate = state
        edges: Dict[str, ArenaState] = {}

        if phase == "A":
            attacker.append(state)
            # N: no query; proceed directly to the plant turn.
            edges["N"] = ("S", used, "N", estimate)
            # Y: query is available only while the budget remains.
            if used < budget:
                edges["Y"] = ("AY", used, "", estimate)

        elif phase == "AY":
            query_result.add(state)
            # The attack automaton increments the used budget after the
            # result is received. Empty result branches are undefined.
            zero = frozenset(estimate - attacked)
            one = frozenset(estimate & attacked)
            if zero:
                edges["0"] = ("S", used + 1, "Q", zero)
            if one:
                edges["1"] = ("S", used + 1, "Q", one)

        elif phase == "S":
            plant.add(state)
            is_target = (
                len(estimate) == 1
                if objective == "anonymity"
                else estimate.issubset(secret)  # type: ignore[arg-type]
            )
            if is_target:
                targets.add(state)
            # The full reachable attack-observer is constructed even beyond
            # target states. Plays in the reachability game stop at their first
            # target, so the policy checker (not arena construction) truncates
            # target nodes when analyzing plays.
            for event in events:
                nxt_estimate = image(nfa, estimate, event)
                if nxt_estimate:
                    edges[event] = ("A", used, "", nxt_estimate)
        else:
            raise AssertionError(f"unknown phase {phase}")

        succ[state] = edges
        for nxt in edges.values():
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)

    states = list(seen)
    # Preserve a deterministic ordering for reproducible output.
    states.sort(key=lambda z: (z[0], z[1], z[2], tuple(sorted(z[3]))))
    attacker.sort(key=lambda z: (z[1], z[2], tuple(sorted(z[3]))))
    return Arena(states, succ, initial, targets, attacker, query_result, plant)


def least_attractor(arena: Arena) -> Tuple[Set[ArenaState], Dict[ArenaState, int]]:
    """Compute W* and its least-fixed-point rank, directly from Q_A/Q_AY/Q_S."""
    winning: Set[ArenaState] = set(arena.targets)
    rank: Dict[ArenaState, int] = {x: 0 for x in arena.targets}
    layer = set(arena.targets)
    k = 0
    while layer:
        new_layer: Set[ArenaState] = set()
        for x in arena.attacker:
            if x not in winning and any(y in winning for y in arena.succ[x].values()):
                # The existential condition is evaluated against the full arena.
                if any(y in layer for y in arena.succ[x].values()):
                    new_layer.add(x)
        for x in arena.query_result:
            ys = set(arena.succ[x].values())
            if x not in winning and ys and ys.issubset(winning) and ys.issubset(winning | layer):
                # Since winning already contains all previous layers, this
                # condition is equivalent to all successors lying in W_k.
                new_layer.add(x)
        for x in arena.plant:
            if x in arena.targets or x in winning:
                continue
            ys = set(arena.succ[x].values())
            if ys and ys.issubset(winning | layer):
                new_layer.add(x)
        # Remove any state that was already present (defensive; layers are disjoint).
        new_layer.difference_update(winning)
        if not new_layer:
            break
        k += 1
        for x in new_layer:
            rank[x] = k
        winning.update(new_layer)
        layer = new_layer
    return winning, rank


def fixed_policy_winning_states(
    arena: Arena, policy: Mapping[ArenaState, str]
) -> Set[ArenaState]:
    """Directly check universal reachability for one positional policy.

    Stop expanding targets. In the induced graph, a non-target state is losing
    iff it can reach either a non-target deadlock or a directed cycle. Every
    other state has only finite maximal paths ending in a target.
    """
    nodes = [x for x in arena.states if x not in arena.targets]
    graph: Dict[ArenaState, List[ArenaState]] = {}
    reverse: Dict[ArenaState, List[ArenaState]] = {x: [] for x in nodes}
    actual_successors: Dict[ArenaState, List[ArenaState]] = {}

    for x in nodes:
        phase = x[0]
        if phase == "A":
            label = policy[x]
            ys = [arena.succ[x][label]]
        else:
            ys = list(arena.succ[x].values())
        actual_successors[x] = ys
        # A target successor is a successful terminal branch; do not expand it.
        graph[x] = [y for y in ys if y not in arena.targets]
        for y in graph[x]:
            reverse[y].append(x)

    # A non-target state is a deadlock only when it has no actual successor.
    # Having only target successors is successful, not a deadlock.
    bad: Set[ArenaState] = {x for x in nodes if not actual_successors[x]}

    # Tarjan SCCs: every nontrivial SCC, and every self-loop, is a bad cycle.
    index = 0
    stack: List[ArenaState] = []
    on_stack: Set[ArenaState] = set()
    indices: Dict[ArenaState, int] = {}
    low: Dict[ArenaState, int] = {}

    def strongconnect(v: ArenaState) -> None:
        nonlocal index
        indices[v] = index
        low[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in graph[v]:
            if w not in indices:
                strongconnect(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], indices[w])
        if low[v] == indices[v]:
            component: List[ArenaState] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                component.append(w)
                if w == v:
                    break
            if len(component) > 1 or (len(component) == 1 and component[0] in graph[component[0]]):
                bad.update(component)

    for v in nodes:
        if v not in indices:
            strongconnect(v)

    # Any predecessor of a bad state is also bad (the adversary can choose it).
    queue = deque(bad)
    while queue:
        y = queue.popleft()
        for x in reverse[y]:
            if x not in bad:
                bad.add(x)
                queue.append(x)

    return set(arena.states) - bad


def exhaustive_positional_winning_region(
    arena: Arena, max_policies: int = 1_000_000
) -> Tuple[Set[ArenaState], int]:
    """Enumerate every positional action assignment on reachable A-states."""
    choices = [tuple(arena.succ[x].keys()) for x in arena.attacker]
    count = 1
    for c in choices:
        count *= len(c)
    if count > max_policies:
        raise RuntimeError(
            f"policy space {count} exceeds max_policies={max_policies}; "
            "use smaller instances or increase the cap"
        )

    union_winning: Set[ArenaState] = set()
    for selected in itertools.product(*choices):
        policy = dict(zip(arena.attacker, selected))
        union_winning.update(fixed_policy_winning_states(arena, policy))
    return union_winning, count


def all_transition_relations(n: int, events: Sequence[str]) -> Iterable[NFA]:
    """Enumerate all partial nondeterministic transition relations on n states."""
    subsets = [frozenset(s) for r in range(n + 1) for s in itertools.combinations(range(n), r)]
    keys = [(q, e) for q in range(n) for e in events]
    for choices in itertools.product(subsets, repeat=len(keys)):
        yield dict(zip(keys, choices))


def nonempty_subsets(n: int) -> Iterable[StateSet]:
    for mask in range(1, 1 << n):
        yield frozenset(q for q in range(n) if mask & (1 << q))


def subsets(n: int) -> Iterable[StateSet]:
    for mask in range(1 << n):
        yield frozenset(q for q in range(n) if mask & (1 << q))


def exhaustive_sweep(
    n: int,
    events: Sequence[str],
    budgets: Sequence[int],
    objectives: Sequence[str],
    max_policies: int,
) -> dict:
    """Exhaust all NFAs, nonempty initial sets, attack sets and secret sets."""
    total_instances = 0
    total_arena_states = 0
    total_policy_assignments = 0
    total_state_comparisons = 0
    mismatches = []
    max_arena = 0
    max_policy_space = 0
    start = time.perf_counter()

    for nfa in all_transition_relations(n, events):
        for initial in nonempty_subsets(n):
            for attacked in subsets(n):
                for objective in objectives:
                    secrets: Iterable[StateSet] = subsets(n) if objective == "opacity" else [frozenset()]
                    for secret in secrets:
                        for budget in budgets:
                            arena = build_arena(n, events, nfa, initial, attacked,
                                                budget, secret, objective)
                            attractor, ranks = least_attractor(arena)
                            brute, policy_count = exhaustive_positional_winning_region(
                                arena, max_policies=max_policies
                            )
                            total_instances += 1
                            total_arena_states += len(arena.states)
                            total_policy_assignments += policy_count
                            total_state_comparisons += len(arena.states)
                            max_arena = max(max_arena, len(arena.states))
                            max_policy_space = max(max_policy_space, policy_count)
                            if attractor != brute:
                                only_attr = attractor - brute
                                only_brute = brute - attractor
                                mismatches.append({
                                    "nfa": {f"{q},{e}": sorted(v) for (q, e), v in nfa.items()},
                                    "initial": sorted(initial),
                                    "attacked": sorted(attacked),
                                    "secret": sorted(secret),
                                    "budget": budget,
                                    "objective": objective,
                                    "attractor_only": [repr(x) for x in only_attr],
                                    "bruteforce_only": [repr(x) for x in only_brute],
                                })
                                if len(mismatches) >= 5:
                                    elapsed = time.perf_counter() - start
                                    return {
                                        "n": n, "events": list(events), "budgets": list(budgets),
                                        "objectives": list(objectives), "instances": total_instances,
                                        "mismatches": mismatches, "elapsed_seconds": elapsed,
                                    }

    elapsed = time.perf_counter() - start
    return {
        "n": n,
        "events": list(events),
        "budgets": list(budgets),
        "objectives": list(objectives),
        "instances": total_instances,
        "arena_states_total": total_arena_states,
        "state_level_comparisons": total_state_comparisons,
        "positional_policy_assignments_enumerated": total_policy_assignments,
        "maximum_arena_states": max_arena,
        "maximum_policy_space_per_instance": max_policy_space,
        "mismatches": mismatches,
        "elapsed_seconds": elapsed,
    }


def agv_example() -> dict:
    """Reproduce the manuscript's five-state AGV example for D=0,1,2."""
    n = 5
    events = ("b", "c")
    nfa: NFA = {
        (0, "b"): frozenset({1}),
        (1, "b"): frozenset({3}),
        (2, "b"): frozenset({1}),
        (3, "c"): frozenset({4}),
        (4, "c"): frozenset({3}),
    }
    initial = frozenset(range(n))
    attacked = frozenset({3})  # manuscript state 4 (0-based here)
    out = {}
    for budget in (0, 1, 2):
        arena = build_arena(n, events, nfa, initial, attacked, budget)
        winning, rank = least_attractor(arena)
        out[str(budget)] = {
            "arena_states": len(arena.states),
            "arena_edges": sum(len(v) for v in arena.succ.values()),
            "attractor_states": len(winning),
            "initial_winning": arena.initial in winning,
            "initial_rank": rank.get(arena.initial),
            "rank_layer_sizes": {
                str(k): sum(1 for r in rank.values() if r == k)
                for k in sorted(set(rank.values()))
            },
        }
    return out


def random_nfa(rng: random.Random, n: int, events: Sequence[str]) -> NFA:
    nfa: NFA = {}
    for q in range(n):
        for e in events:
            if rng.random() < 0.6:
                targets = {rng.randrange(n)}
                if rng.random() < 0.2:
                    targets.add(rng.randrange(n))
                nfa[(q, e)] = frozenset(targets)
            else:
                nfa[(q, e)] = frozenset()
    return nfa


def random_smoke_test(seed: int = 20261215, samples: int = 200) -> dict:
    """Random cross-checks beyond the fully exhaustive tiny sweep."""
    rng = random.Random(seed)
    mismatches = []
    total = 0
    total_policies = 0
    for _ in range(samples):
        n = rng.choice((2, 3))
        events = ("a", "b")
        nfa = random_nfa(rng, n, events)
        initial = frozenset(rng.sample(range(n), rng.randint(1, n)))
        attacked = frozenset(q for q in range(n) if rng.random() < 0.5)
        secret = frozenset(q for q in range(n) if rng.random() < 0.5)
        budget = rng.choice((0, 1))
        objective = rng.choice(("anonymity", "opacity"))
        arena = build_arena(n, events, nfa, initial, attacked, budget, secret, objective)
        attr, _ = least_attractor(arena)
        brute, count = exhaustive_positional_winning_region(arena, max_policies=1_000_000)
        total += 1
        total_policies += count
        if attr != brute:
            mismatches.append({"sample": total, "objective": objective,
                               "budget": budget, "attractor_size": len(attr),
                               "brute_size": len(brute)})
            if len(mismatches) >= 5:
                break
    return {"seed": seed, "samples": total,
            "positional_policy_assignments_enumerated": total_policies,
            "mismatches": mismatches}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("agv", "exhaustive", "random", "all"), default="all")
    parser.add_argument("--max-policies", type=int, default=1_000_000)
    parser.add_argument("--random-samples", type=int, default=200)
    args = parser.parse_args()

    report = {"checker": "attack-enforced-anonymity-opacity-game",
              "method": "least-attractor versus exhaustive positional-policy enumeration"}
    if args.mode in ("agv", "all"):
        report["agv_example"] = agv_example()
    if args.mode in ("exhaustive", "all"):
        # Complete sweep for n=1,2 with one and two event labels.
        # This covers every partial NFA transition relation, every nonempty
        # initial set, every attacked set, and every secret set.
        sweeps = []
        for n, events, budgets in (
            (1, ("a",), (0, 1, 2)),
            (2, ("a",), (0, 1, 2)),
            (2, ("a", "b"), (0, 1)),
        ):
            sweeps.append(exhaustive_sweep(
                n, events, budgets, ("anonymity", "opacity"), args.max_policies
            ))
        report["exhaustive_sweeps"] = sweeps
    if args.mode in ("random", "all"):
        report["random_crosscheck"] = random_smoke_test(samples=args.random_samples)
    print(json.dumps(report, indent=2))
    if any(s.get("mismatches") for s in report.get("exhaustive_sweeps", [])):
        raise SystemExit(1)
    if report.get("random_crosscheck", {}).get("mismatches"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
