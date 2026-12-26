import os
import sys

# Minimum vertex cover (N <= 40): branch and bound.
# Pick a max-degree vertex v in the remaining mask. Branch:
#   include v: pay 1, drop v.
#   exclude v: all neighbours of v must be taken, pay deg(v), drop v+neighbours.
# Greedy maximal matching gives a lower bound; a greedy pass seeds `best`.
# Connected components are solved independently.


def _solve_one(tokens, i, N, M):
    adj = [0] * N
    for _ in range(M):
        u = int(tokens[i]); v = int(tokens[i + 1])
        i += 2
        if u != v and 0 <= u < N and 0 <= v < N:
            adj[u] |= 1 << v
            adj[v] |= 1 << u
    if N == 0:
        return "0", i
    full = (1 << N) - 1

    def greedy_best(mask):
        # Take max-degree vertex repeatedly; a valid (not necessarily
        # optimal) cover upper bound.
        cnt = 0
        m = mask
        while m:
            # max-degree vertex in m
            bv = -1; bd = 0
            mm = m
            while mm:
                lb = mm & -mm
                v = lb.bit_length() - 1
                mm ^= lb
                d = (adj[v] & m).bit_count()
                if d > bd:
                    bd = d; bv = v
            if bd == 0:
                break
            cnt += 1
            m &= ~(1 << bv)
        return cnt

    def matching_lb(mask, limit=1 << 30):
        m = mask
        cnt = 0
        while m:
            lb = m & -m
            u = lb.bit_length() - 1
            nb = adj[u] & m
            m ^= lb
            if nb:
                cnt += 1
                if cnt >= limit:
                    return cnt
                m ^= nb & -nb
        return cnt

    def dfs(mask, cur, best, adj=adj):
        if mask == 0:
            return min(best, cur)
        if cur + matching_lb(mask, best - cur) >= best:
            return best
        # max-degree vertex in mask
        bv = -1; bn = 0; bd = 0
        mm = mask
        while mm:
            lb = mm & -mm
            v = lb.bit_length() - 1
            mm ^= lb
            nb = adj[v] & mask
            d = nb.bit_count()
            if d > bd:
                bd = d; bn = nb; bv = v
        if bd == 0:
            return min(best, cur)
        if bd == 1:
            # Leaf edge: taking either endpoint costs 1 and removes it.
            return dfs(mask & ~(1 << bv), cur + 1, best)
        # include bv
        best = dfs(mask & ~(1 << bv), cur + 1, best)
        # exclude bv: all neighbours taken
        rest = mask & ~bn & ~(1 << bv)
        if cur + bd < best:
            best = dfs(rest, cur + bd, best)
        return best

    total = 0
    remaining = full
    while remaining:
        lb = remaining & -remaining
        comp = lb
        frontier = lb
        while frontier:
            nxt = 0
            fm = frontier
            while fm:
                b = fm & -fm
                v = b.bit_length() - 1
                fm ^= b
                nxt |= adj[v]
            nxt &= remaining & ~comp
            comp |= nxt
            frontier = nxt
        remaining &= ~comp
        total += dfs(comp, 0, greedy_best(comp))
    return str(total), i


def _solve_bytes(data):
    tokens = data.split()
    answers = []
    i = 0
    ntok = len(tokens)
    while i < ntok:
        t = int(tokens[i])
        i += 1
        for _ in range(t):
            if i + 1 >= ntok:
                break
            N = int(tokens[i]); M = int(tokens[i + 1])
            i += 2
            ans, i = _solve_one(tokens, i, N, M)
            answers.append(ans)
    return answers


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isdir(in_dir):
        names = sorted(x for x in os.listdir(in_dir) if x.endswith(".in"))
        if names:
            for name in names:
                with open(os.path.join(in_dir, name), "rb") as fh:
                    data = fh.read()
                answers = _solve_bytes(data)
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, name[:-3] + ".out"),
                          "w", encoding="utf-8") as fh:
                    fh.write("\n".join(answers) + "\n")
            return
    data = sys.stdin.buffer.read()
    sys.stdout.write("\n".join(_solve_bytes(data)) + "\n")


if __name__ == "__main__":
    main()
