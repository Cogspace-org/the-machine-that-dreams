"""verify.py: every number the film says about its own measurements, recomputed from the published data.
    python verify.py        # standard library only; exits with 1 if a number does not hold"""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__))
def load(*p):
    with open(os.path.join(H, *p), encoding="utf-8") as f: return json.load(f)
c0, c4, c5, c6 = (load("data", "ch%s.json" % n) for n in ("00", "04", "05", "06"))
bad = 0
def say(chapter, claim, value, ok):
    global bad; bad += not ok
    print("%-4s %-5s %-62s %s" % ("ok" if ok else "FAIL", chapter, claim, value))
def near(x, y, tol): return abs(x - y) <= tol

L = c0["loop"]
first = L["with"]["steps"]; b = first[0]["button"]
errs = [max(abs(p - o) for p, o in zip(s["predicted"], s["observed"])) for s in first if s["button"] == b][:3]
say("I.3", "first three presses: wrong by 1, 1/2, 1/4 pixel", errs, errs == [1.0, 0.5, 0.25])
say("I.3", "three targets in 36 steps, best route 34", (L["with"]["total"], L["shortestTotal"]), (L["with"]["total"], L["shortestTotal"]) == (36, 34))
R = {(c["kind"], c["size"]): c["ratio"] for c in c6["surprise"]["conditions"]}
for size, said in ((1.0, 14), (3.0, 108), (8.0, 347)):
    say("I.4", "teleport of %g px: about %d times the normal error" % (size, said), R["jump", size], near(R["jump", size], said, 0.5))
say("I.4", "12 px does not surprise more than 8", R["jump", 12.0], R["jump", 12.0] < R["jump", 8.0])
W = {p["id"]: p["surprise"] for p in c6["wall"]["places"]}
x = max(W["wall"]["advance"]) / max(W["wall"]["stop"]); say("II.3", "at the wall, walking in: about 10 times more than stopping", round(x, 1), near(x, 10, 0.6))
x = max(W["door"]["stop"]) / max(W["door"]["advance"]); say("II.3", "in the doorway, stopping: about 18 times more than crossing", round(x, 1), near(x, 18, 0.6))
P = c6["probes"]["scores"]
say("II.4", "576 pixels, and they win every linear probe", c6["probes"]["pixels"], c6["probes"]["pixels"] == 576 and all(P["pixels"][k] > P["trained"][k] for k in ("x", "y", "room", "door", "tint")))
say("II.4", "straight line: y roughly right, x badly wrong (R2)", (P["trained"]["y"], P["trained"]["x"]), P["trained"]["y"] > 0.6 > 0.25 > P["trained"]["x"])
say("II.4", "ten nearest neighbours: almost exact (R2)", P["trained"]["posNeighbours"], P["trained"]["posNeighbours"] > 0.999)
say("II.5", "untrained network, neighbours: already there (R2)", P["untrained"]["posNeighbours"], P["untrained"]["posNeighbours"] > 0.99)
G = c6["geometry"]
def strangers(name): i = next(i for i, v in enumerate(G["curves"][name]) if v >= G["threshold"]); return G["bins"][i], G["bins"][i + 1]
say("II.5", "strangers in raw pixels (bin, px)", strangers("pixels"), True)
say("II.5", "strangers in the trained space (bin, px)", strangers("trained"), strangers("trained") == (5.0, 6.0))
V = c6["controls"]["variances"]; x = (V["trained"] / V["noSigreg"]) ** 0.5
say("II.6", "collapsed: varies nearly 400 times less (standard deviation)", round(x), 360 < x < 400)
say("II.6", "collapsed, neighbours: a third as well (R2)", P["noSigreg"]["posNeighbours"], near(P["noSigreg"]["posNeighbours"], 1 / 3, 0.02))
M = c5["cem"]
say("III.2", "10,000 imagined steps, 1,000 plans, under a second", (M["imaginedSteps"], M["plansSorted"], M["secondsStored"]), M["imaginedSteps"] == 10000 and M["plansSorted"] == 1000 and M["secondsStored"] < 1)
say("III.2", "stops four tenths of a pixel from the target", round(M["distanceToGoal"], 2), near(M["distanceToGoal"], 0.4, 0.05))
E = c5["episodes"]; S = {p["id"]: p["success"] for p in E["planners"]}
for k, said in (("random", 7), ("model", 31), ("worldLatent", 33), ("worldStraight", 87), ("worldPath", 100)):
    say("III.3", "%s: %d of 100" % (k, said), sum(S[k]), sum(S[k]) == said)
for (lo, hi), said in zip(E["bins"], ((11, 11), (17, 24), (3, 65))):
    i = [j for j, d in enumerate(E["d0"]) if lo <= d < hi]; got = (sum(S["model"][j] for j in i), len(i))
    say("III.3", "learned model, target %g to %g px: %d of %d" % (lo, hi, *said), got, got == said)
far = [j for j, d in enumerate(E["d0"]) if d >= 12]
say("III.3", "real world as simulator, 12 px or more: 3 of 65", sum(S["worldLatent"][j] for j in far), sum(S["worldLatent"][j] for j in far) == 3)
p = c4["rollout"]["pixel"]; say("III.3", "drift over 15 imagined steps: 0.2 to almost 1 px", (round(p[0], 2), round(p[-1], 2)), len(p) == 15 and near(p[0], 0.2, 0.05) and 0.8 < p[-1] < 1)
X = c0["pixels"]; say("IV.2", "moved square three times closer than a new background", X["ratioABoverAC"], near(X["ratioABoverAC"], 3, 0.25))
a = X["avgSameBackground"]; say("IV.2", "pixel distance stops growing after 3 px", (a[3], a[10]), near(a[3], a[10], 0.001) and a[2] < 0.7 * a[3])
D = os.path.join(H, "..", "video_models", "cosmos", "results")
def out(prefix): return [load(D, f)["result"]["observed"]["comesOut"] for f in sorted(os.listdir(D)) if f.startswith(prefix) and f.endswith(".json")]
r = out("ball_approach__ball__"); say("Open", "the ball comes out, four runs of four", r, r == [True] * 4)
r = out("ball_approach__ball_told__"); say("IV.5", "told the answer, it never comes out, two runs of two", r, r == [False] * 2)
print("\n%s" % ("every number holds" if not bad else "%d numbers do not hold" % bad)); sys.exit(bool(bad))
