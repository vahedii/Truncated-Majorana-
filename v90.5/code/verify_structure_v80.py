#!/usr/bin/env python3
"""Check preservation of v71 labels and theorem-like environments in the current release."""
from pathlib import Path
import re
ROOT = Path(__file__).resolve().parents[1]
baseline = (ROOT / "baseline_v71" / "truncated_majorana_v71.tex").read_text()
main = (ROOT / "v80_main.tex").read_text()
supp = (ROOT / "v80_supplement.tex").read_text()
combined = main + "\n" + supp

def labels(text):
    return set(re.findall(r"\\label\{([^}]+)\}", text))

old_labels, new_labels = labels(baseline), labels(combined)
obsolete_labels = {"fig:return-fcs-slope"}
missing = sorted((old_labels - new_labels) - obsolete_labels)
retired = sorted((old_labels - new_labels) & obsolete_labels)
envs = ("theorem", "proposition", "lemma", "corollary", "definition", "conjecture")
counts = {env: (len(re.findall(r"\\begin\{" + env + r"\}", baseline)),
                len(re.findall(r"\\begin\{" + env + r"\}", combined))) for env in envs}
print(f"v71 labels: {len(old_labels)}")
print(f"v80 labels: {len(new_labels)}")
print(f"v71 labels missing from the current release (excluding retired obsolete figure labels): {len(missing)}")
print(f"intentionally retired obsolete figure labels: {retired}")
for env, (old, new) in counts.items():
    print(f"{env}: v71={old}, current={new}")
expected_extra = {"theorem": 2, "corollary": 1}
if missing or any(new < old or new != old + expected_extra.get(env, 0) for env, (old, new) in counts.items()):
    print("Missing labels:", missing)
    raise SystemExit("STRUCTURE CHECK FAILED")
if counts["theorem"][1] != counts["theorem"][0] + 2 or counts["corollary"][1] != counts["corollary"][0] + 1:
    raise SystemExit("Unexpected theorem-like count change")
print("STRUCTURE CHECK PASSED")
