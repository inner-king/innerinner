"""[post-hoc] One row per failed episode: the unfinished cuts of cut_bins_*.json beside the particle clusters of teammate's piece_clusters_posthoc_r1_5cells.txt."""
import json, re, csv, collections
from pathlib import Path
O = Path(__file__).resolve().parent; V = Path("<LOGS>/final_veg/policy_design/allveg/piece_clusters_posthoc_r1_5cells.txt").read_text(); T = []
for name, veg, ck in (("potato_dp", "potato_gap2", "fa14"), ("garlic_dp", "garlic", "fa14"), ("garlic_smolvla", "garlic", "398c")):
    ep = collections.defaultdict(list)
    for r in json.load(open(O / f"cut_bins_{name}.json")): ep[r["seed"]].append(r)
    cnt = collections.Counter()
    for s, R in sorted(ep.items()):
        m = re.search(rf"^{veg} {ck} {s} cuts .*? rec (\d+) .*?: ([\d/]+),", V, re.M); cl = int(m[2].split("/")[1])
        if R[0]["basic"]: continue
        U = [r for r in R if not r["rec_complete"]]
        ok = all(r["model_complete"] == r["rec_complete"] and (r["ligament_rec_mm"] is None or abs(r["ligament_rec_mm"] - r["ligament_model_mm"]) < 0.1) for r in R)
        if len(R) != 2 or cl != 3: why = "strokes: not two cuts, or not three clusters"
        elif not U: why = "both cuts complete, recorded pieces short"
        elif not ok: why = "undecided: the rebuilt front is not the recorded one"
        elif all(r["open_bins_food_at_plane"] == 0 for r in U): why = "empty columns only"
        else: why = "food left under the front"
        cnt[why] += 1
        T.append(dict(run=name, seed=s, cuts=len(R), recorded_pieces=int(m[1]), clusters=m[2], why=why, unfinished_cuts=" ; ".join(f"cut{r['cut']}" for r in U), edge_lowest_mm=" ; ".join(str(r["edge_low_mm"]) for r in U), food_lowest_at_plane_mm=" ; ".join(str(r["food_bottom_mm"][0]) if r["food_bottom_mm"] else "-" for r in U),
                      blade_short_of_food_bottom_mm=" ; ".join(str(r["blade_not_reached_mm"]) for r in U), food_left_under_crack_mm=" ; ".join(str(r["crack_left_mm"]) for r in U), open_columns_empty=" ; ".join(str(r["open_bins_no_food_at_plane"]) for r in U), open_columns_with_food=" ; ".join(str(r["open_bins_food_at_plane"]) for r in U), ligament_rebuilt_mm=R[0]["ligament_model_mm"], ligament_recorded_mm=R[0]["ligament_rec_mm"]))
    print(name, "failed", sum(cnt.values()), dict(cnt))
with open(O / "episodes_r1.csv", "w", newline="") as f: w = csv.DictWriter(f, T[0].keys()); w.writeheader(); w.writerows(T)
for t in T: print(t["run"], t["seed"], t["cuts"], t["recorded_pieces"], t["clusters"], "|", t["why"], "|", t["unfinished_cuts"], "|", t["edge_lowest_mm"], "|", t["food_left_under_crack_mm"])
# every cut whose edge stayed over 3 mm, or under: complete?
for name in ("potato_dp", "garlic_dp", "garlic_smolvla"):
    R = json.load(open(O / f"cut_bins_{name}.json")); g = lambda lo, hi: collections.Counter(r["rec_complete"] for r in R if lo <= r["edge_low_mm"] < hi)
    print(name, "edge < 2.5 mm", dict(g(-99, 2.5)), "2.5-3.5", dict(g(2.5, 3.5)), ">= 3.5", dict(g(3.5, 99)))
