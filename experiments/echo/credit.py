"""Generate a separating suffix from a failed terminal decision, then discard it."""

from .routing import Unsupported


def predict(program, word):
    state = program.start()
    for a in word:
        state = program.step(state, a)
    return state


def access(program, reset, state):
    """Construct a word that regenerates this *predicted* state from scratch."""
    live, lanes = state
    replay = []
    for j, row in enumerate(lanes):
        writer, _, inputs, _, _ = program.probes[j]
        left = program.rules[j][writer][2]
        values = reversed(row) if left else row
        for k in values:
            replay.extend((inputs[k], writer))
    replay.append(reset[live])
    word = tuple(replay)
    if predict(program, word) != state:
        raise Unsupported("failed to construct an access word")
    return word


def locate(program, reset, word, trial):
    """The caller has an observed failure at cut zero. No monotonicity needed."""
    action, _ = predict(program, word)
    lo, hi = 0, len(word)
    cost = 0

    def splice(index):
        nonlocal cost
        cost += 1
        prefix = access(program, reset, predict(program, word[:index]))
        return trial(prefix+word[index:], action)

    if not word or not splice(hi):
        raise Unsupported("canonical endpoint did not succeed")
    while hi-lo > 1:
        middle = (lo+hi)//2
        if splice(middle):
            hi = middle
        else:
            lo = middle
    # If lo is zero the left representative was the actual empty word.
    # Both representatives now have the same predicted post-command state.
    return dict(token=word[lo], cut=lo, length=len(word),
                trials=cost, suffix=len(word)-hi)
