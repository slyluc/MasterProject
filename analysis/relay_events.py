"""Frozen-to-frozen events for the one-species-start measure experiment.

Local lattice IDs are 1..S in Gamma order. Blocked sites are -1. A trace
entry is (attempt, source site, destination site). A negative source means
an introduction, -1 from rest or -2 while an invasion is possible.
"""
from functools import lru_cache

from numba import njit
import numpy as np

import sim_modules as MS
from analysis.switch_features import patch_labels

EPISODE_DTYPE = [("arm", "U16")] + [(k, "i8") for k in
    ("step", "S", "P", "arrivals", "changes", "dS", "dI", "first_attempt", "last_attempt",
     "sweeps", "new_ground", "joined")]
CENSOR_DTYPE = [("arm", "U16"), ("step", "i8"), ("S", "i8"), ("P", "i8")]


@lru_cache(maxsize=4)
def neighbours(shape):
    grid = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    return np.column_stack([np.roll(grid, d, axis=i).ravel() for i in (0, 1) for d in (1, -1)])


def local_state(state):
    ids = np.asarray(state["current_species"])
    order = np.argsort(ids)
    lattice = np.asarray(state["lattice"])
    if (lattice == 0).any() or not np.array_equal(np.unique(lattice[lattice > 0]), ids[order]):
        raise ValueError("Expected occupied usable sites and matching species IDs")
    grid = np.where(lattice > 0, np.searchsorted(ids[order], lattice) + 1, -1)
    return grid.astype(np.int32), np.ascontiguousarray(state["Gamma"][np.ix_(order, order)])


@njit(cache=True)
def _update_edge(code, flat, G, nn, bag, position, size):
    site, side = code >> 2, code & 3
    a, b = flat[site], flat[nn[site, side]]
    live = a > 0 and b > 0 and a != b and G[a-1, b-1] != 0
    pos = position[code]
    if live and pos == -1:
        bag[size] = code
        position[code] = size
        size += 1
    elif not live and pos >= 0:
        size -= 1
        bag[pos] = bag[size]
        position[bag[pos]] = pos
        position[code] = -1
    return size


@njit(cache=True)
def _relax(flat, G, nn, rng, trace, start, cap):
    """Sample the next successful directed edge uniformly, skipping null attempts."""
    bag = np.empty(4 * flat.size, np.int32)
    pos = np.full(4 * flat.size, -1, np.int32)
    size = 0
    for code in range(len(bag)):
        size = _update_edge(code, flat, G, nn, bag, pos, size)
    count = 0
    while size:
        if count == cap:
            return -1
        code = bag[rng.integers(0, size)]
        u = code >> 2
        v = nn[u, code & 3]
        flat[v] = flat[u]
        trace[start+count, 0] = count
        trace[start+count, 1] = u
        trace[start+count, 2] = v
        count += 1
        for d in range(4):
            size = _update_edge(4*v+d, flat, G, nn, bag, pos, size)
            size = _update_edge(4*nn[v, d]+(d ^ 1), flat, G, nn, bag, pos, size)
    return count


def _compact(grid, G):
    live = np.bincount(grid[grid > 0], minlength=len(G)+1)[1:] > 0
    if live.all():
        return grid, G
    mapping = np.cumsum(live, dtype=np.int32)
    ok = grid > 0
    grid[ok] = mapping[grid[ok]-1]
    return grid, G[np.ix_(live, live)]


def settle(grid, G, rng, buffer, cap):
    """Relax an active archived start once, without scoring the unobserved prefix."""
    relaxed = grid.copy()
    steps = _relax(relaxed.ravel(), G, neighbours(grid.shape), rng, buffer, 0, cap)
    return None if steps < 0 else _compact(relaxed, G)


def burst(grid, G, gamma, rng, arrivals, buffer, cap, attempts):
    """Place at distinct sites without intervening invasions. Draw the first arrival
    identically in a paired single-introduction control using the same RNG seed.
    """
    next_grid = grid.copy()
    flat = next_grid.ravel()
    sites = np.flatnonzero(flat > 0)
    if not 1 <= arrivals <= len(sites):
        raise ValueError("A burst requires one distinct usable site per newcomer")
    counts = np.bincount(flat[sites], minlength=len(G)+1)
    chosen = set()
    for i in range(arrivals):
        site = int(sites[rng.integers(len(sites))])
        while site in chosen:
            site = int(sites[rng.integers(len(sites))])
        chosen.add(site)
        prey = int(flat[site])
        # If a singleton dies on placement, exclude it from the next draw.
        living = np.flatnonzero(counts[1:]) + 1
        matrix, _, new = MS.update_Gamma(
            G[np.ix_(living-1, living-1)], gamma, living.tolist(), len(G),
            invaded_species=prey, rng=rng, max_forbidden_cycle_length=6,
            max_cycle_rejection_attempts=attempts)
        expanded = np.zeros((new, new), np.uint8)
        expanded[:-1, :-1] = G
        expanded[new-1, living-1] = matrix[-1, :-1]
        expanded[living-1, new-1] = matrix[:-1, -1]
        G = expanded
        flat[site] = new
        counts[prey] -= 1
        counts = np.append(counts, 1)
        buffer[i] = (-1, -1 if i == 0 else -2, site)

    n = _relax(flat, G, neighbours(grid.shape), rng, buffer, arrivals, cap)
    if n < 0:
        return None
    return _compact(next_grid, G), buffer[:arrivals+n]


# Columns of the integer sweep table. Sweep and parent indices are local to an episode.
FIELDS = ("actor", "prey", "parent", "depth", "children", "hits", "patches", "reached",
          "cleared", "extinct", "pieces", "erased", "exposed", "third", "contested")
ACTOR, PREY, PARENT, DEPTH, CHILDREN, HITS, PATCHES, REACHED, CLEARED, EXTINCT, PIECES, ERASED, EXPOSED, THIRD, CONTESTED = range(len(FIELDS))


@njit(cache=True)
def _index(start, events, ns, arrivals):
    """First takeover of each directed pair opens one sweep. Its parent is the
    sweep that most recently changed either endpoint of the triggering bond.
    """
    grid = start.copy()
    counts = np.bincount(grid[grid > 0], minlength=ns+arrivals+1)
    pair = np.full((len(counts), len(counts)), -1, np.int32)
    width = min(events.shape[0], pair.size)
    table = np.zeros((width, 15), np.int64)
    first = np.empty(width, np.int64)
    ids = np.empty(events.shape[0], np.int32)
    changed = np.full(len(grid), -1, np.int64)
    current = 0
    for t in range(events.shape[0]):
        u, v = events[t, 1], events[t, 2]
        if u < 0:
            ns += 1
            a = ns
        else:
            a = grid[u]
        b = grid[v]
        if a <= 0 or b <= 0 or a == b:
            raise ValueError("Invalid replacement in event log")
        k = pair[a, b]
        if k == -1:
            k = current
            current += 1
            pair[a, b] = k
            first[k] = t
            table[k, ACTOR], table[k, PREY], table[k, PARENT] = a, b, -1
            if u >= 0:
                cause = max(changed[u], changed[v])
                if cause < 0:
                    raise ValueError("A scored cascade must start at rest")
                parent = ids[cause]
                table[k, PARENT] = parent
                table[k, DEPTH] = table[parent, DEPTH] + 1
                table[parent, CHILDREN] += 1
        table[k, HITS] += 1
        counts[b] -= 1
        counts[a] += 1
        if counts[b] == 0:
            table[k, EXTINCT] = 1
        grid[v] = a
        changed[v] = t
        ids[t] = k
    return table[:current].copy(), first[:current], ids, grid


@njit(cache=True)
def _surviving_cuts(start, prey, labels, events, ids, begin, nn, table, final_labels, covered):
    """Attribute persistent fragmentation once per prey, even with multiple predators.

    Keep only original sites continuously held from the prey's first attack.
    Reverse their first removals. When restoring a site reconnects two pieces
    with surviving descendants, the corresponding forward attack separated them.
    """
    n = len(start)
    parent = np.full(n, -1, np.int32)
    mass = np.zeros(n, np.int32)
    loss = np.full(n, -1, np.int64)
    remaining = np.zeros(n, np.int32)
    for i in range(n):
        if start[i] == prey:
            remaining[labels[i]] += 1
    for t in range(begin, len(events)):
        site = events[t, 2]
        if start[site] == prey and loss[site] < 0:
            loss[site] = t
            remaining[labels[site]] -= 1
            if remaining[labels[site]] == 0:
                table[ids[t], ERASED] += 1
    for i in range(n):
        if start[i] == prey and loss[i] < 0:
            parent[i] = i
            mass[i] = 1
            for v in nn[i]:
                if parent[v] >= 0:
                    MS._merge_patch_sites(parent, mass, i, v)
    # Each surviving core belongs to one final patch. Two cores in the same
    # final patch have reconnected by growing through newly occupied sites.
    joins = 0
    for i in range(n):
        if parent[i] == i:
            label = final_labels[i]
            if covered[label]:
                joins += 1
            covered[label] = True
    for t in range(len(events)-1, begin-1, -1):
        site = events[t, 2]
        if loss[site] != t:
            continue
        parent[site] = site
        for v in nn[site]:
            if parent[v] < 0:
                continue
            left = MS._patch_root(parent, site)
            right = MS._patch_root(parent, v)
            if left != right:
                if mass[left] > 0 and mass[right] > 0:
                    table[ids[t], PIECES] += 1
                MS._merge_patch_sites(parent, mass, left, right)
    return joins


@njit(cache=True)
def _measure(before, events, ns, arrivals, nn):
    grid = before.ravel().copy()
    table, first, ids, after = _index(grid, events, ns, arrivals)
    predators = np.bincount(table[:, PREY], minlength=ns+arrivals+1)
    done = np.zeros(len(predators), np.bool_)
    covered = np.zeros(len(grid), np.bool_)
    final_labels = patch_labels(after.reshape(before.shape)).ravel()
    initial_labels = patch_labels(before).ravel()
    initial_count = np.zeros(len(predators), np.int64)
    final_count = np.zeros(len(predators), np.int64)
    for i in range(len(grid)):
        if initial_labels[i] == i:
            initial_count[grid[i]] += 1
        if final_labels[i] == i:
            final_count[after[i]] += 1
    initial_count[ns+1:] = 1
    joins = 0
    cursor = 0
    for k in range(len(table)):
        while cursor < first[k]:
            grid[events[cursor, 2]] = table[ids[cursor], ACTOR]
            cursor += 1
        a, b = table[k, ACTOR], table[k, PREY]
        labels = initial_labels if not cursor else patch_labels(grid.reshape(before.shape)).ravel()
        table[k, CONTESTED] = predators[b] > 1
        # Freeze the list of patch opportunities immediately before this
        # pair's first success. Retaken sites are never new opportunities.
        focal = labels[events[cursor, 2]]
        exposed = np.zeros(len(grid), np.bool_)
        reached = np.zeros(len(grid), np.bool_)
        changed = np.zeros(len(grid), np.bool_)
        left = np.zeros(len(grid), np.int32)
        for i in range(len(grid)):
            if grid[i] == b:
                label = labels[i]
                if left[label] == 0:
                    table[k, PATCHES] += 1
                left[label] += 1
        if not done[b]:
            # Before its first attack a species can only expand or merge.
            joins += initial_count[b] - table[k, PATCHES]
            joins += _surviving_cuts(grid, b, labels, events, ids, cursor, nn, table,
                                     final_labels, covered)
            done[b] = True
        for t in range(cursor, len(events)):
            v = events[t, 2]
            if ids[t] == k:
                if not changed[v] and not reached[labels[v]]:
                    reached[labels[v]] = True
                    table[k, REACHED] += 1
                for other in nn[v]:
                    label = labels[other]
                    if (label >= 0 and label != focal and grid[other] != a
                            and not changed[other] and not exposed[label]):
                        exposed[label] = True
                        table[k, EXPOSED] += 1
                        if grid[other] != b:
                            table[k, THIRD] += 1
            if not changed[v] and grid[v] == b:
                left[labels[v]] -= 1
                if left[labels[v]] == 0 and ids[t] == k:
                    table[k, CLEARED] += 1
            changed[v] = True
    new_ground = 0
    for i in range(len(grid)):
        if final_labels[i] == i and done[after[i]] and not covered[i]:
            new_ground += 1
    for species in range(1, len(predators)):
        if not done[species]:
            joins += initial_count[species] - final_count[species]
    return table, after.reshape(before.shape), new_ground, joins


def score(before, events):
    """Count sweeps and check that all branches and deaths balance."""
    ns = int(before.max())
    arrivals = int(np.sum(events[:, 1] < 0))
    result = _measure(before, events, ns, arrivals, neighbours(before.shape))
    table, after, new_ground, joins = result
    final = np.unique(after[after > 0]).size
    if (table[:, CHILDREN].sum() != len(table)-arrivals
            or table[:, EXTINCT].sum() != ns+arrivals-final):
        raise RuntimeError("Cascade accounting failed")
    if joins < 0:
        raise RuntimeError("A species gained disconnected ground before its first attack")
    return result


@njit(cache=True)
def _apply(flat, newest, events):
    for i in range(len(events)):
        u, v = events[i, 1], events[i, 2]
        if u < 0:
            newest += 1
            flat[v] = newest
        else:
            flat[v] = flat[u]
    return newest


def archive_replay(state, steps, buffer):
    """Restore the saved RNG and use the production kernel, with no changed draws.

    Only fully observed episodes beginning and ending at rest enter the fit.
    Return the final state for comparison with the recorded endpoint.
    """
    end = MS.simulation_from_state(state, state["gamma"], state["alpha"], steps,
                                   track_every=steps, event_log=buffer)
    events = buffer[1:buffer[0, 0]+1]
    starts = np.flatnonzero(events[:, 1] == -1)
    active = MS.count_boundaries(end["lattice"], end["Gamma"], end["current_species"])[1]
    raw = np.ascontiguousarray(state["lattice"], dtype=np.int64).copy()
    newest = state["newest_species"]
    left = starts[0] if len(starts) else len(events)
    newest = _apply(raw.ravel(), newest, events[:left])
    stats = {"prefix_changes": int(left), "open_end": int(active > 0),
             "arrivals": int(np.sum(events[:, 1] < 0)), "changes": len(events)}
    complete = []
    for i, index in enumerate(starts):
        last = i+1 == len(starts)
        part = events[index:len(events) if last else starts[i+1]]
        if not (last and active):
            species = np.unique(raw[raw > 0])
            before = np.where(raw > 0, np.searchsorted(species, raw)+1, -1).astype(np.int32)
            complete.append((before, part))
        newest = _apply(raw.ravel(), newest, part)
    if newest != end["newest_species"] or not np.array_equal(raw, end["lattice"]):
        raise RuntimeError("The replacement trace failed to reconstruct the final lattice")
    return end, complete, stats

