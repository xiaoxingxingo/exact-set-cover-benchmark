import os
import sys


def solve_one(universe, subsets):
    # Hardness of an element: total size of the subsets covering it.
    sum_size = [0] * universe
    for elems in subsets:
        size = len(elems)
        if size == universe:
            return 1
        for elem in elems:
            sum_size[elem] += size
    if 0 in sum_size:
        return -1

    # Relabel so the hardest elements get the lowest bits; searches then
    # branch on the lowest set bit of the uncovered mask.
    order = sorted(range(universe), key=sum_size.__getitem__)
    new_bit = [0] * universe
    position_of = [0] * universe
    weight = [0.0] * universe
    for pos, elem in enumerate(order):
        new_bit[elem] = 1 << pos
        position_of[elem] = pos
        weight[pos] = 1.0 / sum_size[elem]

    scored = []
    seen = set()
    for elems in subsets:
        if not elems:
            continue
        mask = 0
        score = 0.0
        positions = []
        for elem in elems:
            mask |= new_bit[elem]
            pos = position_of[elem]
            positions.append(pos)
            score += weight[pos]
        if mask not in seen:
            seen.add(mask)
            scored.append((score, mask, positions))
    # Subsets covering hard elements first; cover lists inherit this order.
    scored.sort(reverse=True)
    masks = [mask for _, mask, _ in scored]
    full = (1 << universe) - 1
    # pref[r] = most elements any r subsets can cover (by size alone).
    sizes = sorted((mask.bit_count() for mask in masks), reverse=True)
    pref = [0]
    for size in sizes:
        pref.append(pref[-1] + size)
    lower = 1
    while pref[lower] < universe:
        lower += 1

    # Greedy upper bound, then drop redundant picks.
    chosen = []
    uncovered = full
    while uncovered:
        best = 0
        best_gain = -1
        for mask in masks:
            gain = (mask & uncovered).bit_count()
            if gain > best_gain:
                best_gain = gain
                best = mask
        chosen.append(best)
        uncovered &= ~best
    index = 0
    while index < len(chosen):
        rest_union = 0
        for j, mask in enumerate(chosen):
            if j != index:
                rest_union |= mask
        if rest_union == full:
            chosen.pop(index)
        else:
            index += 1
    upper = len(chosen)
    if upper == lower:
        return upper

    cover = [[] for _ in range(universe)]
    conflict = [0] * universe
    for _, mask, positions in scored:
        for pos in positions:
            cover[pos].append(mask)
            conflict[pos] |= mask
    clear = [full ^ mask for mask in conflict]
    # Packing bound: greedily pick elements no two of which share a
    # subset; each such element needs its own subset in any cover.
    blocked = 0
    packing = 0
    for elem in range(universe):
        if not (blocked >> elem) & 1:
            packing += 1
            blocked |= conflict[elem]
    if packing > lower:
        lower = packing
        if upper == lower:
            return upper

    # Beam search for a better cover: keep the states with the fewest
    # uncovered elements after each pick, branching on subsets that
    # cover the hardest uncovered element.
    gap = upper - lower
    width = 64 if gap <= 2 else 32 if gap == 3 else 16
    states = [full]
    for depth in range(upper - 1):
        max_uncovered = pref[upper - depth - 2]
        next_states = set()
        found = False
        for remaining in states:
            elem = (remaining & -remaining).bit_length() - 1
            for mask in cover[elem]:
                new_remaining = remaining & ~mask
                if not new_remaining:
                    upper = depth + 1
                    found = True
                    break
                if new_remaining.bit_count() <= max_uncovered:
                    next_states.add(new_remaining)
            if found:
                break
        if found or upper == lower or not next_states:
            break
        states = list(next_states)
        if len(states) > width:
            states.sort(key=int.bit_count)
            del states[width:]
    if upper == lower:
        return upper

    failed = {}

    def search(remaining, picks, count,
               cover=cover, pref=pref, clear=clear, failed=failed):
        if not remaining:
            return True
        if picks == 1:
            elem = (remaining & -remaining).bit_length() - 1
            for mask in cover[elem]:
                if mask & remaining == remaining:
                    return True
            return False
        if count > pref[picks]:
            return False
        if failed.get(remaining, -1) >= picks:
            return False
        elem = (remaining & -remaining).bit_length() - 1
        # Dynamic packing bound on the uncovered elements.
        packing = 1
        rest = remaining & clear[elem]
        while rest:
            other = (rest & -rest).bit_length() - 1
            packing += 1
            if packing > picks:
                failed[remaining] = picks
                return False
            rest &= clear[other]
        need = count - pref[picks - 1]
        candidates = []
        if picks > 4:
            for mask in cover[elem]:
                gain_mask = mask & remaining
                gain = gain_mask.bit_count()
                if gain >= need:
                    if gain == count:
                        return True
                    candidates.append((gain, mask, gain_mask))
        else:
            for mask in cover[elem]:
                gain = (mask & remaining).bit_count()
                if gain >= need:
                    if gain == count:
                        return True
                    candidates.append((gain, mask, 0))
        if picks >= 4:
            candidates.sort(reverse=True)
        if picks > 4:
            # Drop candidates whose gain is contained in another's.
            kept = []
            for gain, mask, gain_mask in candidates:
                dominated = False
                for _, _, kept_gain in kept:
                    if gain_mask & kept_gain == gain_mask:
                        dominated = True
                        break
                if not dominated:
                    kept.append((gain, mask, gain_mask))
            candidates = kept
        if picks == 2:
            for _, mask, _ in candidates:
                rest = remaining & ~mask
                elem2 = (rest & -rest).bit_length() - 1
                for mask2 in cover[elem2]:
                    if mask2 & rest == rest:
                        return True
            failed[remaining] = picks
            return False
        for gain, mask, _ in candidates:
            if search(remaining & ~mask, picks - 1, count - gain):
                return True
        if failed.get(remaining, -1) < picks:
            failed[remaining] = picks
        return False

    # Prove from the upper bound down: usually one infeasibility proof
    # at upper-1 settles it, instead of proving every smaller bound.
    picks = upper - 1
    while picks >= lower:
        if search(full, picks, universe):
            upper = picks
            picks -= 1
        else:
            break
    return upper


def solve(data):
    numbers = list(map(int, data.split()))
    if not numbers:
        return ""
    pos = 1
    answers = []
    for _ in range(numbers[0]):
        universe = numbers[pos]
        count = numbers[pos + 1]
        pos += 2
        subsets = []
        for _ in range(count):
            size = numbers[pos]
            subsets.append(numbers[pos + 1:pos + 1 + size])
            pos += 1 + size
        answers.append(str(solve_one(universe, subsets)))
    return "\n".join(answers) + "\n"


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    try:
        for entry in os.listdir(input_dir):
            if entry.endswith(".in"):
                name = entry
                break
    except OSError:
        name = None
    if name is None:
        sys.stdout.write(solve(sys.stdin.buffer.read()))
        return
    with open(os.path.join(input_dir, name), "rb") as handle:
        data = handle.read()
    result = solve(data)
    with open(os.path.join(output_dir, name[:-3] + ".out"), "w") as handle:
        handle.write(result)


if __name__ == "__main__":
    main()
